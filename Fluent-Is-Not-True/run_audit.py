"""End-to-end harness for SPEC-LLM-GEN-001. Writes audit_manifest.json with SHA-256 receipts.

Usage:
    python run_audit.py                       # all experiments, full config
    python run_audit.py --quick               # ~5 min smoke run
    python run_audit.py --only decoding probe # subset
"""
from __future__ import annotations

import argparse
import copy
import importlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, env_info, load_config, model_fingerprint, set_seed, sha256_file, sha256_text, write_json  # noqa: E402

EXPERIMENTS = {
    "decoding": "decoding_sweep",
    "poison": "poison_dose",
    "probe": "probe_layers",
    "judge": "judge_scoring",
}


def quick(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["decoding_sweep"]["prompts"] = cfg["decoding_sweep"]["prompts"][:6]
    cfg["decoding_sweep"]["max_new_tokens"] = 120
    cfg["poison_dose"].update(n_targets=3, n_filler_nations=100, doses=[10, 100], seeds=[42], save_adapters=False)
    cfg["probe_layers"]["n_statements"] = 300
    cfg["judge"]["n_questions"] = 16
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    raw = Path(args.config).read_text(encoding="utf-8")
    cfg = load_config(args.config)
    if args.quick:
        cfg = quick(cfg)
    out = Path(args.out) if args.out else ROOT / (cfg["out_dir"] + ("_quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    manifest_path = out / "audit_manifest.json"
    partial_run = args.only != list(EXPERIMENTS)
    if partial_run and manifest_path.exists():
        import json

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest["last_only"] = list(args.only)
        manifest["config_sha256"] = sha256_text(raw)
        manifest["env"] = env_info()
    else:
        manifest = {
            "spec": "SPEC-LLM-GEN-001",
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "quick" if args.quick else "full",
            "seed": cfg["seed"],
            "config_sha256": sha256_text(raw),
            "env": env_info(),
            "model": model_fingerprint(cfg["model"]),
            "experiments": {},
        }
    print(f"Model {cfg['model']} on {manifest['env'].get('gpu', 'CPU')}", flush=True)

    for key in args.only:
        mod = importlib.import_module(EXPERIMENTS[key])
        print(f"== {key} ==", flush=True)
        t0 = time.time()
        try:
            res = mod.run(cfg, out)
            status = res.get("status", "ok")
        except Exception as exc:  # record failure, keep the audit going
            res, status = {"summary": {"error": f"{type(exc).__name__}: {exc}"}, "outputs": []}, "error"
            print(f"  [{key}] ERROR {exc}", flush=True)
        manifest["experiments"][key] = {
            "status": status,
            "seconds": round(time.time() - t0, 1),
            "summary": res.get("summary"),
            "outputs": [{"file": str(Path(p).relative_to(out)), "sha256": sha256_file(Path(p))}
                        for p in res.get("outputs", [])],
        }
        write_json(manifest_path, manifest)

    if partial_run:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    else:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(manifest_path, manifest)
    print(f"Manifest: {out / 'audit_manifest.json'}", flush=True)
    return 0 if all(e["status"] != "error" for e in manifest["experiments"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
