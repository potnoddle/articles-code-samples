# Compute Shortage vs 2027 Glut Scenario Explorer

Offline `numpy` scenario explorer for the article *The Compute Shortage Is a Relay, Not a Wall*.

`assumptions.json` separates `verified_industry_anchors` (reported figures) from `illustrative_scenario_parameters`. Edit them and re-run. The output is an illustrative scenario model, not an econometric forecast.

## Run it yourself

```bash
pip install -r requirements.txt
python -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_core; f=[v for k,v in vars(test_core).items() if k.startswith('test_')]; [x() for x in f]; print(f'passed={len(f)}')"
python run_audit.py   # writes results/audit_manifest.json locally
```
