"""
Rate-limited, cached, retrying HTTP. Used for every external data pull.

Caching matters here beyond politeness: it makes the whole data build
reproducible and re-runnable without hammering SEC/FRED, and it keeps iteration
fast when a downstream parsing bug forces a rebuild.
"""
from __future__ import annotations
import time, threading
import requests
import requests_cache
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from src.config import CACHE, SEC_USER_AGENT, SEC_RATE_LIMIT, CONTACT_EMAIL
from src.logging_utils import get_logger

log = get_logger("data.http")

BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


class RateLimiter:
    """Simple thread-safe minimum-interval limiter."""
    def __init__(self, rps: float):
        self.interval = 1.0 / rps
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            delta = time.monotonic() - self._last
            if delta < self.interval:
                time.sleep(self.interval - delta)
            self._last = time.monotonic()


# Per-source rate limits (requests/sec). Wikipedia throttles anonymous API
# traffic aggressively, so it gets the slowest lane.
RATE_LIMITS = {"sec": SEC_RATE_LIMIT, "wiki": 1.0, "pageviews": 1.0, "stooq": 2.0, "fred": 3.0, "cboe": 1.0, "usaspending": 3.0, "generic": 5.0}

# Wikipedia's API policy asks for a descriptive UA with contact details.
WIKI_UA = f"quant-research/0.1 ({CONTACT_EMAIL}) python-requests"

_limiters: dict[str, RateLimiter] = {}


def _limiter(kind: str) -> RateLimiter:
    if kind not in _limiters:
        _limiters[kind] = RateLimiter(RATE_LIMITS.get(kind, RATE_LIMITS["generic"]))
    return _limiters[kind]


def make_session(name: str, expire_after: int = 7 * 24 * 3600) -> requests_cache.CachedSession:
    return requests_cache.CachedSession(
        str(CACHE / name), backend="sqlite", expire_after=expire_after,
        allowable_codes=(200,), stale_if_error=True,
    )


_sessions: dict[str, requests_cache.CachedSession] = {}


def session(name: str) -> requests_cache.CachedSession:
    if name not in _sessions:
        _sessions[name] = make_session(name)
    return _sessions[name]


@retry(stop=stop_after_attempt(5),
       wait=wait_exponential(multiplier=2, min=3, max=90),
       retry=retry_if_exception_type((requests.RequestException,)),
       reraise=True)
def get(url: str, *, kind: str = "generic", params: dict | None = None,
        timeout: int = 30, headers: dict | None = None,
        no_cache: bool = False) -> requests.Response:
    """GET with caching, rate limiting and exponential backoff.

    `kind` selects the cache bucket, rate limit and User-Agent:
      'sec'  -> 9 rps, SEC-required descriptive UA
      others -> 5 rps, browser UA
    """
    h = dict(headers or {})
    _limiter(kind).wait()
    if kind == "sec":
        h.setdefault("User-Agent", SEC_USER_AGENT)
        h.setdefault("Accept-Encoding", "gzip, deflate")
    elif kind in ("wiki", "pageviews"):
        # Wikimedia's REST API rejects generic browser user-agents and asks for
        # a descriptive one with contact details; sending Chrome's UA returns
        # 429 regardless of rate.
        h.setdefault("User-Agent", WIKI_UA)
        h.setdefault("Accept-Encoding", "gzip, deflate")
    else:
        h.setdefault("User-Agent", BROWSER_UA)

    sess = session(kind)
    if no_cache:
        # Paginated walks must not be served from cache: a stale continuation
        # token truncates the result silently.
        with sess.cache_disabled():
            r = sess.get(url, params=params, timeout=timeout, headers=h)
    else:
        r = sess.get(url, params=params, timeout=timeout, headers=h)
    if r.status_code != 200:
        log.warning("GET %s -> %s", url[:110], r.status_code)
    r.raise_for_status()
    return r


_post_sessions: dict[str, requests_cache.CachedSession] = {}


@retry(stop=stop_after_attempt(5),
       wait=wait_exponential(multiplier=2, min=3, max=90),
       retry=retry_if_exception_type((requests.RequestException,)),
       reraise=True)
def post_json(url: str, payload: dict, *, kind: str = "generic", timeout: int = 60) -> dict:
    """POST a JSON body and return the parsed response, cached on URL + body.

    For search APIs (USAspending) that take their query as a POST body. A
    separate session is used because the GET sessions do not cache POST.
    """
    if kind not in _post_sessions:
        _post_sessions[kind] = requests_cache.CachedSession(
            str(CACHE / f"{kind}_post"), backend="sqlite", expire_after=30 * 24 * 3600,
            allowable_codes=(200,), allowable_methods=("POST",), stale_if_error=True)
    _limiter(kind).wait()
    r = _post_sessions[kind].post(url, json=payload, timeout=timeout,
                                  headers={"User-Agent": BROWSER_UA})
    if r.status_code != 200:
        log.warning("POST %s -> %s", url[:110], r.status_code)
    r.raise_for_status()
    return r.json()


# ── curl fallback ────────────────────────────────────────────────────────────
# Some hosts (FRED, Ken French) reject python-requests at the TLS layer: curl
# gets a clean 200 where requests raises ConnectionError on the same URL. Rather
# than fight TLS fingerprinting, shell out to curl for those sources and cache
# the bytes on disk ourselves.

import subprocess, hashlib
from urllib.parse import urlencode


def _curl_cache_path(url: str, params: dict | None) -> "Path":
    key = hashlib.sha256((url + "?" + urlencode(sorted((params or {}).items()))).encode()).hexdigest()[:24]
    d = CACHE / "curl"
    d.mkdir(parents=True, exist_ok=True)
    return d / key


def get_bytes(url: str, *, kind: str = "generic", params: dict | None = None,
              timeout: int = 90, use_cache: bool = True) -> bytes:
    """Fetch raw bytes via curl, cached on disk. For hosts that block requests."""
    from pathlib import Path  # local import keeps module import order simple
    p = _curl_cache_path(url, params)
    if use_cache and p.exists() and p.stat().st_size > 0:
        return p.read_bytes()

    _limiter(kind).wait()
    full = url + ("?" + urlencode(params) if params else "")
    ua = SEC_USER_AGENT if kind == "sec" else BROWSER_UA
    cmd = ["curl", "-sL", "--http1.1", "--compressed", "-m", str(timeout), "-A", ua,
           "--retry", "3", "--retry-delay", "2", "-o", str(p), "-w", "%{http_code}", full]
    res = subprocess.run(cmd, capture_output=True, text=True)
    code = (res.stdout or "").strip()
    if res.returncode != 0 or code != "200":
        p.unlink(missing_ok=True)
        raise RuntimeError(f"curl {url[:90]} -> rc={res.returncode} http={code}")
    return p.read_bytes()


def get_text(url: str, **kw) -> str:
    return get_bytes(url, **kw).decode("utf-8", errors="replace")
