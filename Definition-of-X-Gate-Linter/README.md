# Definition of X 4-Gate Backlog Linter (`SPEC-DOX-001`)

Zero-dependency Python 3.12 standard library linter validating `40` deterministic synthetic delivery tickets across four binary lifecycle gates (`DoR`, `DoD`, `DoDR`, `DoA`).

> **Synthetic Benchmark Scope**: All quantitative metrics in `results/audit_manifest.json` evaluate a seeded (`seed=42`) synthetic `40`-ticket backlog (`fixtures.py`) constructed with configured defect injection rates rather than proprietary client exports.

## Configured Synthetic Defect Rates (`fixtures.py`)

- `missing_url`: `0.40`, `stub_description`: `0.35`, `missing_visual`: `0.35`, `missing_ac`: `0.20`, `missing_estimate`: `0.15` (`DoR`)
- `missing_tests`: `0.15`, `missing_pr`: `0.10`, `leftover_todo`: `0.15` (`DoD`)
- `missing_env`: `0.20`, `missing_rollback`: `0.25` (`DoDR`)
- `missing_signoff`: `0.30`, `missing_date`: `0.25` (`DoA`)

## Run it yourself

```bash
pip install -r requirements.txt
python -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_core; f=[v for k,v in vars(test_core).items() if k.startswith('test_')]; [x() for x in f]; print(f'passed={len(f)}')"
python run_audit.py   # writes results/audit_manifest.json locally
```
