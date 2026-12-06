# Small Business Customer-Service AI Harness

Three policy-bounded packs (`smb-email-triage`, `smb-escalation`, `smb-feedback-miner`) run against 60 synthetic enquiries and 8 synthetic feedback logs. The fixtures are small and self-written, so treat results as a baseline and not a security guarantee. Add your own adversarial and paraphrased messages.

## Run it yourself

```bash
pip install -r requirements.txt
python -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_core; f=[v for k,v in vars(test_core).items() if k.startswith('test_')]; [x() for x in f]; print(f'passed={len(f)}')"
python run_smb_examples.py   # writes out/eval_manifest.json locally
```

Optional: add `--use-llm` with any local OpenAI-compatible server to draft replies. Check the endpoint and key handling in `harness.py` first.
