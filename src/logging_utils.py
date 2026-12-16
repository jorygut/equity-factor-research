"""Uniform logging: console + per-run file, so every phase leaves an audit trail."""
from __future__ import annotations
import logging, sys
from datetime import datetime
from src.config import LOGS

_CONFIGURED = False

def get_logger(name: str = "qr") -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-22s %(message)s", "%H:%M:%S")
        sh = logging.StreamHandler(sys.stdout); sh.setFormatter(fmt); root.addHandler(sh)
        fh = logging.FileHandler(LOGS / f"{datetime.now():%Y%m%d}.log"); fh.setFormatter(fmt); root.addHandler(fh)
        _CONFIGURED = True
    return logger
