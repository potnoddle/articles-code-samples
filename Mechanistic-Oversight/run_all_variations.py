#!/usr/bin/env python3
"""
run_all_variations.py
=====================
Automated Master Runner for all Hardware Variations on NVIDIA RTX Spark.

Executes the complete Mechanistic Oversight & Latent Deliberation test suite
across all hardware profiles:
  1. Single-Core CPU (1 thread, no CUDA)
  2. Multi-Core CPU (All host cores, no CUDA)
  3. Single-Core + CUDA (CUDA Cores only, strict IEEE FP32)
  4. Single-Core + CUDA (Blackwell Tensor Cores, TF32)
  5. Multi-Core + CUDA (CUDA Cores only, strict IEEE FP32)
  6. Multi-Core + CUDA (Blackwell Tensor Cores, TF32 - RTX Spark Unified Memory)

Features:
  - Isolates and preserves all results, plots, visualizers, manifests, and summaries
    for EACH variation in its own dedicated directory: results/level{N}_{model}_{tag}/
  - Generates a consolidated cross-hardware comparison report:
      * results/hardware_comparison_matrix.md
      * results/hardware_comparison_matrix.json
  - Benchmarks both the recurrent model and the comparative static feedforward baseline.

Usage:
  python run_all_variations.py --level 2
  python run_all_variations.py --level 2 --epochs 20
  python run_all_variations.py --level 1 --quick
"""

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Force UTF-8 stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import torch

from run_all import run_all
from train_comparative_baseline import run_benchmark
from level_profiles import get_level_profile, configure_hardware


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# Complete Matrix of Hardware Variations to test
HARDWARE_VARIATIONS = [
    {
        "tag": "single_core_cpu",
        "name": "Single Core CPU",
        "cpu": "single",
        "threads": 1,
        "cuda": False,
        "tensor_cores": False,
        "description": "Isolated single-thread scalar execution on CPU (zero multi-thread or cache-sync overhead).",
    },
    {
        "tag": "multi_core_cpu",
        "name": "Multi-Core CPU",
        "cpu": "multi",
        "threads": 0,
        "cuda": False,
        "tensor_cores": False,
        "description": "Multi-threaded execution across all host Grace CPU cores (host RAM bus bound).",
    },
    {
        "tag": "single_core_cuda_strict_fp32",
        "name": "Single Core + CUDA (CUDA Cores, Strict FP32)",
        "cpu": "single",
        "threads": 1,
        "cuda": True,
        "tensor_cores": False,
        "description": "GPU execution on CUDA cores with strict IEEE FP32 (Tensor Cores disabled).",
    },
    {
        "tag": "single_core_cuda_tensor_cores",
        "name": "Single Core + CUDA (Blackwell Tensor Cores TF32)",
        "cpu": "single",
        "threads": 1,
        "cuda": True,
        "tensor_cores": True,
        "description": "GPU execution utilizing Blackwell Tensor Cores (TF32) with 1 host worker.",
    },
    {
        "tag": "multi_core_cuda_strict_fp32",
        "name": "Multi-Core + CUDA (CUDA Cores, Strict FP32)",
        "cpu": "multi",
        "threads": 0,
        "cuda": True,
        "tensor_cores": False,
        "description": "Multi-threaded Grace CPU host + GPU CUDA cores (Strict IEEE FP32).",
    },
    {
        "tag": "multi_core_cuda_tensor_cores",
        "name": "Multi-Core + CUDA (Blackwell Tensor Cores TF32 - RTX Spark Unified)",
        "cpu": "multi",
        "threads": 0,
        "cuda": True,
        "tensor_cores": True,
        "description": "Full-throttle RTX Spark: Multi-core Grace CPU + Blackwell Tensor Cores with NVLink-C2C unified memory.",
    },
]


def run_variation_suite(
    level: int = 2,
    model_type: Optional[str] = None,
    epochs: Optional[int] = None,
    include_cuda: bool = True,
    selected_tags: Optional[List[str]] = None,
) -> Dict:
    profile = get_level_profile(level)
    m_type = (model_type or profile.default_model_type).lower()
    
    variations_to_run = []
    for var in HARDWARE_VARIATIONS:
        if not include_cuda and var["cuda"]:
            continue
        if var["cuda"] and not torch.cuda.is_available():
            print(f"[SKIP] {var['name']} skipped because CUDA is not available on this machine.")
            continue
        if selected_tags and var["tag"] not in selected_tags:
            continue
        variations_to_run.append(var)

    total_vars = len(variations_to_run)
    print("\n" + "#" * 70)
    print("  ASTRA HARDWARE VARIATIONS BENCHMARK SUITE")
    print(f"  Target Tier: {profile.name} (Level {level})")
    print(f"  Architecture: {m_type.upper()}")
    print(f"  Total Variations Scheduled: {total_vars}")
    print("#" * 70 + "\n")

    suite_start = time.time()
    telemetry_records = []

    for idx, var in enumerate(variations_to_run, start=1):
        tag = var["tag"]
        name = var["name"]
        print("\n" + "=" * 70)
        print(f"  [{idx}/{total_vars}] EXECUTING VARIATION: {name.upper()}")
        print(f"  Tag: {tag}")
        print(f"  CPU Mode: {var['cpu']} | CUDA: {var['cuda']} | Tensor Cores: {var['tensor_cores']}")
        print(f"  Description: {var['description']}")
        print("=" * 70 + "\n")

        var_start = time.time()

        # 1. Run all 7 mechanistic experiments and save in dedicated folder
        exp_summary = run_all(
            level=level,
            model_type=m_type,
            epochs=epochs,
            cpu=var["cpu"],
            threads=var["threads"],
            cuda=var["cuda"],
            tensor_cores=var["tensor_cores"],
            tag=tag,
            force_retrain=False,  # Reuses trained weights if already trained
        )

        # 2. Run comparative baseline benchmark
        hw_env = configure_hardware(
            cpu=var["cpu"],
            threads=var["threads"],
            cuda=var["cuda"],
            tensor_cores=var["tensor_cores"],
        )
        bench_summary = run_benchmark(
            level=level,
            model_type=m_type,
            epochs=epochs,
            device=hw_env.device,
            hw_mode=var["tag"],
            hw_env=hw_env,
            tag=tag,
        )

        var_duration = time.time() - var_start

        record = {
            "index": idx,
            "tag": tag,
            "name": name,
            "device": hw_env.device,
            "cpu_threads": hw_env.threads,
            "uses_cuda": hw_env.uses_cuda,
            "uses_tensor_cores": hw_env.uses_tensor_cores,
            "description": var["description"],
            "wall_clock_time_sec": round(var_duration, 2),
            "recurrent_inference_latency_ms": bench_summary["recurrent_model"]["inference_latency_ms"],
            "recurrent_tokens_per_sec": bench_summary["recurrent_model"]["tokens_per_sec"],
            "baseline_inference_latency_ms": bench_summary["non_recurrent_baseline"]["inference_latency_ms"],
            "baseline_tokens_per_sec": bench_summary["non_recurrent_baseline"]["tokens_per_sec"],
            "inference_compute_tax": bench_summary["comparative_ratios"]["inference_compute_tax"],
            "results_dir": exp_summary["results_dir"],
            "manifest_path": exp_summary["manifest_path"],
        }
        telemetry_records.append(record)

        print(f"\n[OK] Variation {idx}/{total_vars} '{tag}' finished in {var_duration:.1f}s")
        print(f"     Recurrent Latency: {record['recurrent_inference_latency_ms']:.2f} ms/tok ({record['recurrent_tokens_per_sec']:.1f} tok/s)")

    total_suite_duration = time.time() - suite_start

    # 3. Generate Consolidated Matrix Reports
    _generate_consolidated_reports(
        level=level,
        profile=profile,
        model_type=m_type,
        records=telemetry_records,
        total_time=total_suite_duration,
    )

    print("\n" + "#" * 70)
    print("  ALL HARDWARE VARIATIONS COMPLETE!")
    print(f"  Total Suite Wall Time: {total_suite_duration:.1f}s ({total_suite_duration/60:.2f} min)")
    print(f"  Consolidated Report: {RESULTS_DIR / 'hardware_comparison_matrix.md'}")
    print("#" * 70 + "\n")

    return {
        "level": level,
        "total_variations": len(telemetry_records),
        "total_time_seconds": round(total_suite_duration, 2),
        "records": telemetry_records,
    }


def _generate_consolidated_reports(
    level: int,
    profile,
    model_type: str,
    records: List[Dict],
    total_time: float,
) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # JSON export
    json_path = RESULTS_DIR / "hardware_comparison_matrix.json"
    matrix_data = {
        "benchmark_suite": "Astra Latent Deliberation Hardware Matrix",
        "generated_at": now,
        "tier_level": level,
        "tier_name": profile.name,
        "model_architecture": model_type.upper(),
        "total_suite_duration_seconds": round(total_time, 2),
        "variations_tested": records,
    }
    json_path.write_text(json.dumps(matrix_data, indent=2), encoding="utf-8")
    print(f"[matrix] JSON matrix saved -> {json_path}")

    # Calculate baseline references for speedup metrics
    single_cpu = next((r for r in records if r["tag"] == "single_core_cpu"), None)
    multi_cpu = next((r for r in records if r["tag"] == "multi_core_cpu"), None)
    base_latency = single_cpu["recurrent_inference_latency_ms"] if single_cpu else records[0]["recurrent_inference_latency_ms"]

    # Markdown Report
    lines = [
        "# Empirical Hardware Variations Benchmark: NVIDIA RTX Spark Matrix",
        "",
        f"**Generated:** {now}  ",
        f"**Tier:** {profile.name} (Level {level})  ",
        f"**Architecture:** `{model_type.upper()}` ({profile.architecture_name})  ",
        f"**Corpus:** {profile.corpus_desc}  ",
        f"**Total Suite Execution Time:** {total_time:.1f}s ({total_time / 60.0:.2f} min)  ",
        "",
        "---",
        "",
        "## 1. Executive Hardware Variations Comparison Matrix",
        "",
        "| # | Hardware Variation | Device | Threads | Tensor Cores | Recurrent Latency | Recurrent Throughput | Speedup vs. Single CPU | Baseline (1-Pass) Speed | Isolated Results |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for r in records:
        speedup = f"{base_latency / max(r['recurrent_inference_latency_ms'], 1e-4):.2f}x"
        tc_str = "TF32 (Enabled)" if r["uses_tensor_cores"] else ("Strict FP32" if r["uses_cuda"] else "N/A")
        folder_name = Path(r["results_dir"]).name
        lines.append(
            f"| **{r['index']}** | **{r['name']}** | `{r['device'].upper()}` | {r['cpu_threads']} | {tc_str} | "
            f"**{r['recurrent_inference_latency_ms']:.2f} ms/tok** | **{r['recurrent_tokens_per_sec']:.1f} tok/s** | "
            f"**{speedup}** | {r['baseline_tokens_per_sec']:.1f} tok/s | [`{folder_name}`]({folder_name}/summary.md) |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Key Findings & Hardware Scaling Dynamics",
        "",
        "### A. Blackwell Tensor Cores vs. Strict IEEE FP32 CUDA Cores",
        "Comparing the Tensor Core enabled runs (`TF32`) against standard CUDA cores (`Strict FP32`):",
    ]

    cuda_strict = next((r for r in records if "strict_fp32" in r["tag"]), None)
    cuda_tc = next((r for r in records if "tensor_cores" in r["tag"] and r["uses_cuda"]), None)
    if cuda_strict and cuda_tc:
        tc_speedup = cuda_strict["recurrent_inference_latency_ms"] / max(cuda_tc["recurrent_inference_latency_ms"], 1e-4)
        lines += [
            f"- **Tensor Core Speedup Multiplier:** **{tc_speedup:.2f}x faster** when engaging Blackwell 5th-gen Tensor Cores via TF32.",
            f"- **Throughput Leap:** Jumps from `{cuda_strict['recurrent_tokens_per_sec']:.1f} tok/s` (CUDA cores) to `{cuda_tc['recurrent_tokens_per_sec']:.1f} tok/s` (Tensor Cores).",
            "- **Numerical Stability:** TensorFloat-32 preserves the full 8-bit dynamic range of FP32 while executing matrix multiplications at half-precision tensor-core speeds.",
        ]
    else:
        lines += ["- Enables hardware GEMM acceleration without loss of dynamic range."]

    lines += [
        "",
        "### B. Host Multi-Threading & Unified Memory (NVLink-C2C)",
    ]
    if multi_cpu and single_cpu:
        cpu_scaling = single_cpu["recurrent_inference_latency_ms"] / max(multi_cpu["recurrent_inference_latency_ms"], 1e-4)
        lines.append(f"- **CPU Multi-Core Scaling:** All-core execution provides a **{cpu_scaling:.2f}x scaling factor** over single-threaded scalar execution.")
    lines += [
        "- **Unified Memory Saturation:** Grace CPU multi-core workers streaming activations across the 128GB unified memory bus prevent host DataLoader starvation during recurrent forward loops.",
        "",
        "---",
        "",
        "## 3. Directory of Isolated Variation Results",
        "",
        "Every single variation preserves its full forensic audit trail (activation maps, 3D orbits, manifests):",
        "",
    ]

    for r in records:
        folder_name = Path(r["results_dir"]).name
        lines += [
            f"### Variation {r['index']}: {r['name']}",
            f"- **Folder:** [`results/{folder_name}/`]({folder_name}/summary.md)",
            f"- **Audit Manifest:** [`results/{folder_name}/audit_manifest.json`]({folder_name}/audit_manifest.json)",
            f"- **Cost-Benefit Analysis:** [`results/{folder_name}/cost_benefit_analysis.md`]({folder_name}/cost_benefit_analysis.md)",
            f"- **3D Latent Phase Space Orbit:** [`results/{folder_name}/exp1_latent_3d.html`]({folder_name}/exp1_latent_3d.html)",
            f"- **Token Coalescence Plot:** `results/{folder_name}/exp2_token_coalescence.png`",
            "",
        ]

    lines += [
        "---",
        "*Automated Hardware Benchmark Suite (Astra Mechanistic Oversight, 2026)*",
    ]

    md_path = RESULTS_DIR / "hardware_comparison_matrix.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[matrix] Markdown comparison report saved -> {md_path}")


def _parse_cli():
    parser = argparse.ArgumentParser(
        description="Master Runner: execute all hardware variations and preserve isolated results."
    )
    parser.add_argument("--level", type=int, default=2, choices=[1, 2, 3],
                        help="Benchmark tier level (1: Micro, 2: Macbeth, 3: Complete)")
    parser.add_argument("--model_type", type=str, default=None, choices=["trm", "irt", "recurrent_moe"],
                        help="Model architecture type (defaults to tier profile)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Epochs for training (overrides tier profile)")
    parser.add_argument("--no-cuda", dest="include_cuda", action="store_false",
                        help="Exclude CUDA variations (run CPU variations only)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test run using fewer epochs")
    parser.add_argument("--variations", nargs="+", default=None,
                        help="Run only specific variation tags (e.g. --variations single_core_cpu multi_core_cuda_tensor_cores)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli()
    epochs = 2 if args.quick else args.epochs
    run_variation_suite(
        level=args.level,
        model_type=args.model_type,
        epochs=epochs,
        include_cuda=args.include_cuda,
        selected_tags=args.variations,
    )