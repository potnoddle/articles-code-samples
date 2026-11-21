# RTX Spark Sovereign AI: Code Samples

Companion scripts for the RTX Spark article series.

| Folder | Article | Scripts |
|---|---|---|
| `00-Hermes-Sovereign-Toolchain` | Hermes and the RTX Spark Toolchain | `benchmark_switchyard_routing.py` (simulation) |
| `01-Privacy-Applications` | Privacy-First Personal Data Applications | `benchmark_privacy_egress.py` (simulation), `measure_loopback_egress.ps1` (real, no admin), `capture_pktmon_egress.ps1` (real, admin) |

## Simulated or measured?

- The two `benchmark_*.py` files are **simulations**. They use mocked endpoints and assumed speeds. Treat their numbers as models.
- The two PowerShell scripts measure a **real local server**. They need Windows and a running OpenAI-compatible server such as llama-server.

## Run

```powershell
.\run_all.ps1                                   # simulations only
.\01-Privacy-Applications\measure_loopback_egress.ps1 -BaseUrl http://127.0.0.1:54505/v1 -ApiKey $env:LLAMA_API_KEY
# Elevated PowerShell:
.\01-Privacy-Applications\capture_pktmon_egress.ps1  -BaseUrl http://127.0.0.1:54505/v1 -ApiKey $env:LLAMA_API_KEY
```

Read the pktmon result by comparing `idle` and `load`. `pktmon` cannot tie packets to a process. A clean result shows no extra NIC traffic during the prompts. It is not proof for every case.
