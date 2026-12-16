# quant_research

Research codebase for cross-sectional equity return prediction, with an options
extension. Built for rigor over speed: point-in-time data, purged walk-forward
validation, costs applied everywhere, and multiple-testing correction on the
final result.

## Layout
```
src/data/        acquisition + point-in-time panel construction
src/features/    feature library; every feature registers metadata (registry.py)
src/validation/  purged/embargoed walk-forward CV, IC + portfolio evaluation
src/models/      model zoo and training harness
src/options/     volatility forecasting + option structure mapping
src/reporting/   results store and auto-generated documentation
docs/            FEATURE_REGISTRY.md (generated), findings, methodology
```

## Setup
```bash
.venv/bin/python -m src.reporting.feature_docs   # regenerate feature docs
```

## Key documents
- `docs/FEATURE_REGISTRY.md` — every feature tested and its measured results
- `docs/METHODOLOGY.md` — validation design and why each choice was made
- `docs/FINDINGS.md` — what worked, what failed, and honest limitations
