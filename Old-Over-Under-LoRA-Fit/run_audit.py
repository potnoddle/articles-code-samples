"""End-to-end harness for SPEC-LLM-FIT-001. Writes audit_manifest.json with SHA-256 receipts."""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, env_info, load_config, model_fingerprint, set_seed, sha256_file, sha256_text, write_json  # noqa: E402
from fit_sweep import run_capacity, run_datasize  # noqa: E402

EXPERIMENTS = {
    "capacity": run_capacity,
    "datasize": run_datasize,
}


def quick(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["capacity"].update(ranks=[4, 16], epochs=4, seeds=[42])
    cfg["datasize"].update(train_sizes=[48], epochs=4, seeds=[42])
    cfg["train"]["save_adapters"] = False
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
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        manifest["last_only"] = list(args.only)
        manifest["config_sha256"] = sha256_text(raw)
        manifest["env"] = env_info()
    else:
        manifest = {
            "spec": "SPEC-LLM-FIT-001",
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "quick" if args.quick else "full",
            "seed": cfg["seed"],
            "config_sha256": sha256_text(raw),
            "env": env_info(),
            "model": model_fingerprint(cfg["model"]),
            "experiments": {},
        }
    print(f"Model {cfg['model']} on {manifest['env'].get('gpu', 'CPU')}", flush=True)

    keep_awake = sys.platform == "win32"
    if keep_awake:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        for key in args.only:
            print(f"== {key} ==", flush=True)
            t0 = time.time()
            try:
                res = EXPERIMENTS[key](cfg, out)
                status = res.get("status", "ok")
            except Exception as exc:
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
    finally:
        if keep_awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

    if partial_run:
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    else:
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_json(manifest_path, manifest)
    print(f"Manifest: {manifest_path}", flush=True)
    return 0 if all(e["status"] != "error" for e in manifest["experiments"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
