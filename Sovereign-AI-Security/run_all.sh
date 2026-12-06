#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo "  Sovereign AI Security Suite: RL Vulnerabilities & Poisoning   "
echo "================================================================"
echo "Empirical benchmark execution across Python 3.10+ harnesses"
echo ""

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "----------------------------------------------------------------"
echo " [1/3] Running Pillar 1: RL Sandbox Escape (Transitive DNS)"
echo "----------------------------------------------------------------"
bash "$DIR/part-1-rl-sandbox-escape/experiment/run.sh"

echo ""
echo "----------------------------------------------------------------"
echo " [2/3] Running Pillar 2: Synthetic DPO Poisoning ($5 Inversion)"
echo "----------------------------------------------------------------"
bash "$DIR/part-2-alignment-inversion/experiment/run.sh"

echo ""
echo "----------------------------------------------------------------"
echo " [3/3] Running Pillar 3: LoRA Poisoning Verifier (Matrix SVD)"
echo "----------------------------------------------------------------"
bash "$DIR/part-3-lora-poisoning-verification/experiment/run.sh"

echo ""
echo "================================================================"
echo "  Verification Summary"
echo "================================================================"
echo "  [OK] Pillar 1: RL Sandbox Escape : PASSED"
echo "  [OK] Pillar 2: Synthetic DPO Poisoning : PASSED"
echo "  [OK] Pillar 3: LoRA Poisoning Verifier : PASSED"
echo ""
echo "[+] All RL Architectural Vulnerability verification suites PASSED successfully!"
