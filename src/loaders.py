"""Unified model factory for all 5 Qwen2.5-7B-Instruct variants + strict GPU cleanup."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import MODEL_VARIANTS


@dataclass
class LoadedVariant:
    variant: str
    model: Any
    tokenizer: Any
    backend_info: str
    static_weights_bytes: int
    static_weights_gb: float
    vram_after_load_gb: float


def cleanup_gpu(strict_limit_bytes: int = int(1e9)) -> None:
    """Release GPU memory and assert allocated VRAM is below 1 GB."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        allocated = torch.cuda.memory_allocated()
        assert allocated < strict_limit_bytes, (
            f"GPU VRAM cleanup failed: {allocated / 1e9:.3f} GB still allocated "
            f"(limit {strict_limit_bytes / 1e9:.2f} GB)."
        )


def measure_static_weights_bytes(model: torch.nn.Module) -> int:
    """Measure exact GPU byte footprint of model parameters, buffers, and quant state."""
    seen_ptrs: Set[Tuple[int, int]] = set()
    total_bytes = 0

    def _add_tensor(t: Any) -> None:
        nonlocal total_bytes
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            return
        nbytes = t.numel() * t.element_size()
        key = (t.data_ptr(), nbytes)
        if key not in seen_ptrs:
            seen_ptrs.add(key)
            total_bytes += nbytes

    for p in model.parameters():
        _add_tensor(p)
        # Capture bitsandbytes quant_state & Int8 SCB/CB metadata tensors
        qs = getattr(p, "quant_state", None)
        if qs is not None:
            for attr in ("absmax", "code", "offset", "state2"):
                val = getattr(qs, attr, None)
                if isinstance(val, torch.Tensor):
                    _add_tensor(val)
                elif val is not None:
                    for sub_attr in ("absmax", "code", "offset"):
                        _add_tensor(getattr(val, sub_attr, None))
        for attr in ("SCB", "CB"):
            _add_tensor(getattr(p, attr, None))

    for b in model.buffers():
        _add_tensor(b)

    return total_bytes


def _inspect_linear_backend(model: torch.nn.Module) -> str:
    """Inspect the first transformer projection module to report the exact active kernel class."""
    linear_classes = []
    for name, mod in model.named_modules():
        if name.endswith("q_proj") or name.endswith("gate_proj"):
            cls_name = f"{mod.__class__.__module__}.{mod.__class__.__name__}"
            if cls_name not in linear_classes:
                linear_classes.append(cls_name)
    if not linear_classes:
        return "unknown"
    return linear_classes[0]


def load_variant(variant: str) -> LoadedVariant:
    """Load one of the 5 specified Qwen2.5-7B-Instruct variants on cuda:0."""
    if variant not in MODEL_VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Must be one of {list(MODEL_VARIANTS)}")

    cleanup_gpu()
    cfg = MODEL_VARIANTS[variant]
    model_id = cfg["model_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    backend_note = ""

    if variant == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        backend_note = "PyTorch FP16 / cuBLAS"

    elif variant == "int8_bnb":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=qcfg,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        backend_note = "bitsandbytes LLM.int8 (8-bit + FP16 outlier decomposition)"

    elif variant == "int4_nf4":
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=qcfg,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        backend_note = "bitsandbytes NF4 (4-bit, compute_dtype=fp16)"

    elif variant == "int4_gptq":
        # Prefer Marlin fused W4A16 CUDA kernel via gptqmodel 4.2.5 (prebuilt cu12+torch2.8)
        from gptqmodel import BACKEND, GPTQModel

        try:
            wrapped = GPTQModel.load(
                model_id,
                device="cuda:0",
                backend=BACKEND.MARLIN,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
            )
            model = wrapped.model
            backend_note = "GPTQModel Marlin fused W4A16 CUDA kernel"
        except Exception as exc:
            print(f"[WARN] GPTQModel Marlin failed ({exc}); falling back to ExLlamaV2...")
            cleanup_gpu()
            wrapped = GPTQModel.load(
                model_id,
                device="cuda:0",
                backend=BACKEND.EXLLAMA_V2,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
            )
            model = wrapped.model
            backend_note = "GPTQModel ExLlamaV2 fused W4A16 CUDA kernel"

    elif variant == "int4_awq":
        import awq.modules.linear.gemm as awq_gemm_mod

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="sdpa",
        )
        if getattr(awq_gemm_mod, "awq_ext", None) is not None:
            backend_note = "AutoAWQ GEMM CUDA extension (awq_ext)"
        elif getattr(awq_gemm_mod, "TRITON_AVAILABLE", False):
            backend_note = "AutoAWQ GEMM fused Triton W4A16 kernel (awq_gemm_triton)"
        else:
            backend_note = "AutoAWQ GEMM PyTorch fallback"

    else:
        raise ValueError(f"Unhandled variant: {variant}")

    model.eval()
    # Ensure deterministic greedy generation defaults without warnings or extra logits processors
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.repetition_penalty = 1.0

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    linear_cls = _inspect_linear_backend(model)
    static_bytes = measure_static_weights_bytes(model)
    vram_after_load = torch.cuda.memory_allocated()

    # For quantized formats with opaque packed buffers, guard against undercounting
    effective_static_bytes = max(static_bytes, 0)
    if effective_static_bytes < 1e9 and vram_after_load > 1e9:
        effective_static_bytes = vram_after_load

    return LoadedVariant(
        variant=variant,
        model=model,
        tokenizer=tokenizer,
        backend_info=f"{backend_note} [{linear_cls}]",
        static_weights_bytes=effective_static_bytes,
        static_weights_gb=effective_static_bytes / 1e9,
        vram_after_load_gb=vram_after_load / 1e9,
    )
