"""Configuration, constants, and idempotent JSON checkpointing utilities."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Paths & Environment
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", "/workspace/dl_quant_project"))
SRC_DIR = PROJECT_DIR / "src"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
HF_HOME = Path(os.environ.get("HF_HOME", "/workspace/hf_cache"))

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

LATENCY_RESULTS_PATH = RESULTS_DIR / "latency_metrics.json"
QUALITY_RESULTS_PATH = RESULTS_DIR / "quality_metrics.json"
SMOKE_LATENCY_RESULTS_PATH = RESULTS_DIR / "smoke_latency_metrics.json"
SMOKE_QUALITY_RESULTS_PATH = RESULTS_DIR / "smoke_quality_metrics.json"
FP16_REF_PROBS_PATH = RESULTS_DIR / "fp16_ref_probs.pt"
SMOKE_FP16_REF_PROBS_PATH = RESULTS_DIR / "smoke_fp16_ref_probs.pt"

# ---------------------------------------------------------------------------
# Hardware Reference Constants
# ---------------------------------------------------------------------------
A100_40GB_BW_GBS = 1555.0   # NVIDIA A100-40GB theoretical HBM2 peak bandwidth
A100_80GB_SXM4_BW_GBS = 2039.0  # NVIDIA A100-SXM4-80GB theoretical HBM2e peak bandwidth
A100_80GB_PCIE_BW_GBS = 1935.0  # NVIDIA A100-PCIe-80GB theoretical HBM2e peak bandwidth


def detect_gpu_peak_bw_gbs(gpu_name: str) -> float:
    """Return theoretical HBM bandwidth (GB/s) for the detected GPU."""
    name = gpu_name.upper()
    if "A100" in name and "80GB" in name:
        if "PCIE" in name:
            return A100_80GB_PCIE_BW_GBS
        return A100_80GB_SXM4_BW_GBS
    if "A100" in name and "40GB" in name:
        return A100_40GB_BW_GBS
    if "H100" in name and "SXM" in name:
        return 3350.0
    if "H100" in name:
        return 2000.0
    return A100_40GB_BW_GBS


# ---------------------------------------------------------------------------
# Model Variants
# ---------------------------------------------------------------------------
MODEL_VARIANTS: Dict[str, Dict[str, Any]] = {
    "fp16": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "label": "FP16 (Baseline)",
        "short_label": "FP16",
        "bits": 16,
        "quant_type": "fp16",
        "color": "#1f77b4",
    },
    "int8_bnb": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "label": "INT8 (LLM.int8 / BnB)",
        "short_label": "INT8-BnB",
        "bits": 8,
        "quant_type": "bnb_int8",
        "color": "#ff7f0e",
    },
    "int4_nf4": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "label": "INT4-NF4 (BnB)",
        "short_label": "INT4-NF4",
        "bits": 4,
        "quant_type": "bnb_nf4",
        "color": "#2ca02c",
    },
    "int4_gptq": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4",
        "label": "INT4-GPTQ (Fused Kernel)",
        "short_label": "INT4-GPTQ",
        "bits": 4,
        "quant_type": "gptq",
        "color": "#d62728",
    },
    "int4_awq": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "label": "INT4-AWQ (Fused Kernel)",
        "short_label": "INT4-AWQ",
        "bits": 4,
        "quant_type": "awq",
        "color": "#9467bd",
    },
}

VARIANT_ORDER: List[str] = [
    "fp16",
    "int8_bnb",
    "int4_nf4",
    "int4_gptq",
    "int4_awq",
]

# ---------------------------------------------------------------------------
# Experiment Hyperparameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchmarkConfig:
    mode: str
    warmup_runs: int
    timed_runs: int
    prefill_lengths: List[int] = field(default_factory=list)
    decode_prompt_len: int = 256
    decode_new_tokens: int = 128
    decode_batch_sizes: List[int] = field(default_factory=list)
    wikitext_max_length: int = 1024
    wikitext_stride: int = 512
    wikitext_num_blocks: int = 32
    kl_num_prompts: int = 50
    gsm8k_num_samples: int = 100
    gsm8k_seed: int = 42
    gsm8k_max_new_tokens: int = 512
    gsm8k_batch_size: int = 1  # Prompt specifies deterministic B=1

    @property
    def latency_path(self) -> Path:
        return SMOKE_LATENCY_RESULTS_PATH if self.mode == "smoke" else LATENCY_RESULTS_PATH

    @property
    def quality_path(self) -> Path:
        return SMOKE_QUALITY_RESULTS_PATH if self.mode == "smoke" else QUALITY_RESULTS_PATH

    @property
    def fp16_ref_probs_path(self) -> Path:
        return SMOKE_FP16_REF_PROBS_PATH if self.mode == "smoke" else FP16_REF_PROBS_PATH


def get_config(smoke_test: bool = False) -> BenchmarkConfig:
    """Return full or smoke-test benchmark configuration."""
    if smoke_test:
        return BenchmarkConfig(
            mode="smoke",
            warmup_runs=1,
            timed_runs=2,
            prefill_lengths=[128],
            decode_prompt_len=64,
            decode_new_tokens=16,
            decode_batch_sizes=[1, 4],
            wikitext_max_length=1024,
            wikitext_stride=512,
            wikitext_num_blocks=2,
            kl_num_prompts=5,
            gsm8k_num_samples=5,
            gsm8k_seed=42,
            gsm8k_max_new_tokens=256,
            gsm8k_batch_size=1,
        )
    return BenchmarkConfig(
        mode="full",
        warmup_runs=3,
        timed_runs=5,
        prefill_lengths=[128, 512, 2048],
        decode_prompt_len=256,
        decode_new_tokens=128,
        decode_batch_sizes=[1, 4, 16, 32],
        wikitext_max_length=1024,
        wikitext_stride=512,
        wikitext_num_blocks=32,
        kl_num_prompts=50,
        gsm8k_num_samples=100,
        gsm8k_seed=42,
        gsm8k_max_new_tokens=512,
        gsm8k_batch_size=1,
    )


# ---------------------------------------------------------------------------
# Directory & Atomic Checkpointing Helpers
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    for d in (PROJECT_DIR, SRC_DIR, RESULTS_DIR, FIGURES_DIR, HF_HOME):
        d.mkdir(parents=True, exist_ok=True)


def load_json_checkpoint(path: Path) -> Dict[str, Any]:
    """Load an existing JSON checkpoint file, or return an empty dict."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_json_checkpoint(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write JSON checkpoint to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def is_valid_entry(data: Dict[str, Any], key: str, required_fields: List[str]) -> bool:
    """Check whether a checkpoint key exists and contains all required non-null fields."""
    entry = data.get(key)
    if not isinstance(entry, dict):
        return False
    if entry.get("status") == "error":
        return False
    return all(entry.get(field) is not None for field in required_fields)
