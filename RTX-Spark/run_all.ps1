$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
python "$root\00-Hermes-Sovereign-Toolchain\benchmark_switchyard_routing.py"
python "$root\01-Privacy-Applications\benchmark_privacy_egress.py"
