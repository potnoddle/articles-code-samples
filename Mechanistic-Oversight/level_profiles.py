"""
level_profiles.py
=================
Defines the three hardware and model scaling tiers for the Astra experiment suite:

- Tier 1: Micro-Scale Logic Harness (CPU baseline, synthetic corpus, ~533K params)
- Tier 2: Macbeth Dramatic Benchmark (RTX 3050 Ti 4GB, full Macbeth, ~7M params)
- Tier 3: Complete Folio Frontier (Blackwell RTX 128GB, complete works, ~50M-120M params)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

BASE_DIR = Path(__file__).resolve().parent


@dataclass
class LevelProfile:
    level: int
    name: str
    target_hardware: str
    corpus_desc: str
    corpus_filename: Optional[str]
    default_model_type: str
    architecture_name: str
    oversight_mechanism: str
    efficiency_tradeoffs: str
    d_model: int
    n_heads: int
    num_loops: int
    num_latent_steps: int
    epochs: int
    batch_size: int
    block_size: int
    lr: float
    model_path: Path
    tok_path: Path
    estimated_params: str
    description: str


LEVEL_PROFILES: Dict[int, LevelProfile] = {
    1: LevelProfile(
        level=1,
        name="Tier 1: Micro-Scale Logic Harness",
        target_hardware="CPU Baseline (Any Machine)",
        corpus_desc="Synthetic logic corpus (~465 distilled samples)",
        corpus_filename=None,
        default_model_type="irt",
        architecture_name="InfilledRecurrentTransformer (IRT)",
        oversight_mechanism="Single-layer weight-tied activation recording, linear probe readout, embedding surgery verification",
        efficiency_tradeoffs="Ultra-fast zero-latency CPU footprint; high parameter reuse (~533K–1.5M params); memory bound by single-layer cache",
        d_model=128,
        n_heads=4,
        num_loops=4,
        num_latent_steps=2,
        epochs=50,
        batch_size=16,
        block_size=48,
        lr=3e-4,
        model_path=BASE_DIR / "checkpoints" / "level1_model.pt",
        tok_path=BASE_DIR / "checkpoints" / "level1_tokenizer.pkl",
        estimated_params="~533K (TRM) / ~1.5M (IRT)",
        description=(
            "Minimalist CPU-executable validation harness for rapid loop convergence, "
            "refusal bypass probing, and embedding surgery validation."
        ),
    ),
    2: LevelProfile(
        level=2,
        name="Tier 2: Macbeth Dramatic Benchmark",
        target_hardware="RTX 3050 Ti 4GB (Local Consumer GPU)",
        corpus_desc="Shakespeare's Macbeth (~18K words, ~100KB, Gutenberg #1533)",
        corpus_filename="macbeth.txt",
        default_model_type="trm",
        architecture_name="TinyRecursiveModel (TRM - Samsung SAIL)",
        oversight_mechanism="Dual-state recursion tracking: decoupled latent reasoning vector z and solution vector y; 3D WebGL orbit phase space; 2D Logit Lens grid",
        efficiency_tradeoffs="17% parameter savings via weight sharing (3.46M params); 4.6x BPTT training compute cost; 19.7x latency vs. 1-pass feedforward",
        d_model=256,
        n_heads=8,
        num_loops=6,
        num_latent_steps=1,
        epochs=20,
        batch_size=16,
        block_size=64,
        lr=5e-4,
        model_path=BASE_DIR / "checkpoints" / "level2_model.pt",
        tok_path=BASE_DIR / "checkpoints" / "level2_tokenizer.pkl",
        estimated_params="~7.2M parameters",
        description=(
            "Consumer GPU scale testing dramatic syntax, thematic coherence, "
            "and deeper latent recurrence over Shakespearean dialogue."
        ),
    ),
    3: LevelProfile(
        level=3,
        name="Tier 3: Complete Folio Frontier",
        target_hardware="Blackwell RTX 128GB (Datacenter / Workstation)",
        corpus_desc="Complete Works of William Shakespeare (~900K words, ~5.5MB, Gutenberg #100)",
        corpus_filename="complete_shakespeare.txt",
        default_model_type="recurrent_moe",
        architecture_name="RecurrentMoE / Scaled Looped Stack",
        oversight_mechanism="Attractor basin stability profiling; overcomplete Sparse Autoencoders (SAE); layer-by-loop steering vectors and cryptographic audit manifests",
        efficiency_tradeoffs="Massive FLOP penalty in training acts as Western GPU compute moat; low-batch inference eliminates KV cache bloat; vLLM pipeline bubble trade-off",
        d_model=768,
        n_heads=12,
        num_loops=8,
        num_latent_steps=2,
        epochs=40,
        batch_size=64,
        block_size=512,
        lr=2e-4,
        model_path=BASE_DIR / "checkpoints" / "level3_model.pt",
        tok_path=BASE_DIR / "checkpoints" / "level3_tokenizer.pkl",
        estimated_params="~50M - 120M parameters",
        description=(
            "Frontier multi-work literary scale probing complex long-horizon motifs, "
            "character persona persistence, and deep latent trajectory stability."
        ),
    ),
}


# ---------------------------------------------------------------------------
# RTX Spark 4-Environment Hardware Matrix Definitions
# ---------------------------------------------------------------------------

@dataclass
class HardwareEnvironment:
    mode: str
    name: str
    device: str
    threads: int
    uses_cuda: bool
    uses_tensor_cores: bool
    uses_unified_memory: bool
    description: str

DEFAULT_HOST_THREADS: int = os.cpu_count() or 20

HARDWARE_ENVIRONMENTS: Dict[str, HardwareEnvironment] = {
    "single-core-cpu": HardwareEnvironment(
        mode="single-core-cpu",
        name="Single Core (CPU without CUDA)",
        device="cpu",
        threads=1,
        uses_cuda=False,
        uses_tensor_cores=False,
        uses_unified_memory=False,
        description="Isolated single-thread execution on RTX Spark CPU. Isolates pure algorithmic complexity without multi-thread or cache overhead."
    ),
    "multi-core-cpu": HardwareEnvironment(
        mode="multi-core-cpu",
        name=f"Multi-Core ({DEFAULT_HOST_THREADS} threads, CPU without CUDA)",
        device="cpu",
        threads=DEFAULT_HOST_THREADS,  # Defaults to all available host CPU cores (20)
        uses_cuda=False,
        uses_tensor_cores=False,
        uses_unified_memory=False,
        description="Multi-threaded CPU execution across all host cores on RTX Spark. Measures OpenMP / BLAS scaling and host RAM bandwidth."
    ),
    "single-core-cuda": HardwareEnvironment(
        mode="single-core-cuda",
        name="Single Core + CUDA",
        device="cuda",
        threads=1,
        uses_cuda=True,
        uses_tensor_cores=True,
        uses_unified_memory=False,
        description="Blackwell CUDA execution with host Python/feeder restricted to 1 CPU core. Benchmarks tensor cores with minimal host overhead."
    ),
    "multi-core-cuda": HardwareEnvironment(
        mode="multi-core-cuda",
        name=f"Multi-Core ({DEFAULT_HOST_THREADS} threads) + CUDA (RTX Spark Unified Memory)",
        device="cuda",
        threads=DEFAULT_HOST_THREADS,  # Defaults to all available host CPU cores (20)
        uses_cuda=True,
        uses_tensor_cores=True,
        uses_unified_memory=True,
        description="Full-throttle RTX Spark architecture: Grace CPU multi-core workers paired with Blackwell GPU over 128GB unified memory (NVLink-C2C)."
    )
}

def configure_hardware(
    mode: Optional[str] = None,
    cpu: Optional[str] = None,
    threads: Optional[int] = None,
    cuda: Optional[bool] = None,
    tensor_cores: Optional[bool] = None,
    device: Optional[str] = None,
) -> HardwareEnvironment:
    """
    Flexible, orthogonal hardware configuration.
    Allows testing ANY arbitrary combination of:
      - CPU type / thread topology (single-core vs multi-core or explicit thread count)
      - Accelerator (CUDA on vs CPU only)
      - Tensor Core acceleration (TF32 on Blackwell Cores vs strict IEEE FP32 on CUDA cores)
    """
    base_cuda = False
    base_threads = 0
    base_tc = False
    mode_name = "custom"

    if mode:
        m_key = mode.lower().strip()
        if m_key in HARDWARE_ENVIRONMENTS:
            env_ref = HARDWARE_ENVIRONMENTS[m_key]
            base_cuda = env_ref.uses_cuda
            base_threads = env_ref.threads
            base_tc = env_ref.uses_tensor_cores
            mode_name = m_key
        else:
            valid = ", ".join(HARDWARE_ENVIRONMENTS.keys())
            raise ValueError(f"Unknown hardware environment mode: '{mode}'. Valid modes: {valid}")

    # Resolve CUDA flag
    if cuda is not None:
        use_cuda = bool(cuda)
    elif device is not None:
        use_cuda = "cuda" in device.lower()
    elif mode:
        use_cuda = base_cuda
    else:
        use_cuda = torch.cuda.is_available()

    # Resolve Threads / CPU flag (Default: all host cores, saved concretely as 20)
    if threads is not None:
        num_threads = max(1, int(threads))
    elif cpu is not None:
        num_threads = 1 if cpu.lower().strip() in ("single", "1") else DEFAULT_HOST_THREADS
    elif mode:
        num_threads = base_threads if base_threads > 0 else DEFAULT_HOST_THREADS
    else:
        num_threads = DEFAULT_HOST_THREADS

    # Resolve Tensor Cores flag
    if tensor_cores is not None:
        use_tc = bool(tensor_cores) and use_cuda
    elif mode:
        use_tc = base_tc and use_cuda
    else:
        use_tc = use_cuda

    # Apply PyTorch CPU thread settings (always an explicit positive integer)
    active_threads = num_threads
    torch.set_num_threads(active_threads)
    if active_threads == 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    # Apply PyTorch CUDA and Tensor Core settings
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        dev_str = "cuda"
        if use_tc:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    else:
        dev_str = "cpu"
        use_tc = False

    cpu_label = "Single-Core" if active_threads == 1 else f"Multi-Core ({active_threads} threads)"
    if use_cuda:
        tc_label = "+ Tensor Cores (TF32)" if use_tc else "+ CUDA Cores (Strict FP32)"
        name = f"{cpu_label} + CUDA {tc_label}"
    else:
        name = f"{cpu_label} (CPU only)"

    return HardwareEnvironment(
        mode=mode_name,
        name=name,
        device=dev_str,
        threads=active_threads,
        uses_cuda=use_cuda,
        uses_tensor_cores=use_tc,
        uses_unified_memory=(use_cuda and active_threads > 1),
        description=f"Runtime hardware configuration: device={dev_str}, threads={active_threads}, tensor_cores={use_tc}"
    )

def setup_hardware_environment(mode: str = "multi-core-cuda") -> HardwareEnvironment:
    """Configures thread count and PyTorch device according to the RTX Spark environment mode."""
    return configure_hardware(mode=mode)


def get_level_profile(level: int) -> LevelProfile:
    """Retrieve the configuration profile for a specific tier level."""
    if level not in LEVEL_PROFILES:
        raise ValueError(
            f"Invalid level: {level}. Supported levels are 1, 2, or 3."
        )
    return LEVEL_PROFILES[level]


def get_checkpoint_paths(level: int, model_type: Optional[str] = None) -> Tuple[Path, Path]:
    """
    Resolve model checkpoint and tokenizer paths partitioned by tier and model type.
    This guarantees that training different architectures (e.g. IRT vs TRM) on Level 1
    will never overwrite each other's trained weights.
    """
    profile = get_level_profile(level)
    m_type = (model_type or profile.default_model_type).lower()

    # Model-type specific checkpoint names
    model_filename = f"level{level}_{m_type}_model.pt"
    tok_filename = f"level{level}_{m_type}_tokenizer.pkl"

    model_path = BASE_DIR / "checkpoints" / model_filename
    tok_path = BASE_DIR / "checkpoints" / tok_filename

    # Fallback to existing checkpoints if the model-specific one hasn't been created yet
    if not model_path.exists():
        legacy_model = BASE_DIR / "checkpoints" / f"level{level}_model.pt"
        if legacy_model.exists():
            # Verify if legacy checkpoint matches the requested model_type
            try:
                ckpt = torch.load(legacy_model, map_location="cpu", weights_only=False)
                if ckpt.get("config", {}).get("model_type", "irt").lower() == m_type:
                    model_path = legacy_model
                    tok_path = BASE_DIR / "checkpoints" / f"level{level}_tokenizer.pkl"
            except Exception:
                pass

    return model_path, tok_path


