"""Latency, throughput, VRAM, and HBM roofline profiler for Qwen2.5-7B-Instruct variants."""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any, Dict, List, Tuple

import torch

from config import (
    A100_40GB_BW_GBS,
    MODEL_VARIANTS,
    VARIANT_ORDER,
    BenchmarkConfig,
    detect_gpu_peak_bw_gbs,
    ensure_dirs,
    get_config,
    is_valid_entry,
    load_json_checkpoint,
    save_json_checkpoint,
)
from loaders import cleanup_gpu, load_variant


SEED_TEXT = (
    "Large language model inference consists of two distinct computational phases: "
    "prefill, which processes the full input prompt in parallel and is predominantly "
    "compute-bound on modern Tensor Cores, and autoregressive decode, which generates "
    "one token per step per sequence and is strictly memory-bandwidth-bound at small "
    "batch sizes because every forward pass must stream all model weights from HBM. "
    "Post-training weight quantization reduces HBM traffic by compressing FP16 weights "
    "to 8-bit or 4-bit integers, provided that fused dequantization-GEMM kernels avoid "
    "materializing full FP16 weight matrices back to global memory. "
)


def build_fixed_inputs(tokenizer: Any, batch_size: int, seq_len: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Construct a deterministic batch of exact shape (batch_size, seq_len) with no EOS/PAD tokens."""
    base_ids = tokenizer.encode(SEED_TEXT, add_special_tokens=False)
    special_ids = set(tokenizer.all_special_ids or [])
    base_ids = [tid for tid in base_ids if tid not in special_ids]
    if not base_ids:
        base_ids = [100, 200, 300, 400]

    repeated = (base_ids * ((seq_len // len(base_ids)) + 2))[:seq_len]
    input_ids = torch.tensor([repeated] * batch_size, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


@torch.inference_mode()
def time_generate(
    model: Any,
    inputs: Dict[str, torch.Tensor],
    new_tokens: int,
    warmup_runs: int,
    timed_runs: int,
    pad_token_id: int,
) -> Tuple[List[float], float]:
    """Run warmup + timed generate calls with strict CUDA synchronization.

    Returns:
        (list_of_elapsed_seconds, peak_vram_bytes)
    """
    gen_kwargs = dict(
        min_new_tokens=new_tokens,
        max_new_tokens=new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_token_id,
        eos_token_id=None,
    )
    expected_len = inputs["input_ids"].shape[1] + new_tokens

    # Warm-up runs
    for _ in range(warmup_runs):
        torch.cuda.synchronize()
        out = model.generate(**inputs, **gen_kwargs)
        torch.cuda.synchronize()
        assert out.shape[1] == expected_len, f"Expected output length {expected_len}, got {out.shape[1]}"
        del out

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    times_sec: List[float] = []
    for _ in range(timed_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, **gen_kwargs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        assert out.shape[1] == expected_len, f"Expected output length {expected_len}, got {out.shape[1]}"
        times_sec.append(t1 - t0)
        del out

    peak_bytes = float(torch.cuda.max_memory_allocated())
    return times_sec, peak_bytes


def _mean_std(values: List[float]) -> Tuple[float, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def required_keys_for_variant(variant: str, cfg: BenchmarkConfig) -> List[str]:
    keys = [f"{variant}|prefill|B=1|L={L}" for L in cfg.prefill_lengths]
    keys += [
        f"{variant}|decode|B={b}|L={cfg.decode_prompt_len}|N={cfg.decode_new_tokens}"
        for b in cfg.decode_batch_sizes
    ]
    return keys


def run_benchmark(cfg: BenchmarkConfig, variants: List[str], force: bool = False) -> None:
    ensure_dirs()
    results = load_json_checkpoint(cfg.latency_path)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_peak_bw_gbs = detect_gpu_peak_bw_gbs(gpu_name)

    results["_meta"] = {
        "mode": cfg.mode,
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": round(gpu_total_vram_gb, 2),
        "gpu_peak_bw_gbs": gpu_peak_bw_gbs,
        "ref_a100_40gb_bw_gbs": A100_40GB_BW_GBS,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "warmup_runs": cfg.warmup_runs,
        "timed_runs": cfg.timed_runs,
        "prefill_lengths": cfg.prefill_lengths,
        "decode_prompt_len": cfg.decode_prompt_len,
        "decode_new_tokens": cfg.decode_new_tokens,
        "decode_batch_sizes": cfg.decode_batch_sizes,
    }
    save_json_checkpoint(cfg.latency_path, results)

    print(f"=== Latency Benchmark ({cfg.mode.upper()}) on {gpu_name} (Peak HBM: {gpu_peak_bw_gbs:.0f} GB/s) ===")

    for variant in variants:
        req_keys = required_keys_for_variant(variant, cfg)
        if not force and all(
            is_valid_entry(results, k, ["peak_vram_gb", "static_weights_gb"])
            for k in req_keys
        ):
            print(f"[SKIP] Variant '{variant}' already has all latency measurements in {cfg.latency_path.name}.")
            continue

        print(f"\n>>> Loading variant: {variant} ({MODEL_VARIANTS[variant]['label']})")
        loaded = load_variant(variant)
        model = loaded.model
        tokenizer = loaded.tokenizer
        device = torch.device("cuda:0")
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        print(
            f"    Backend: {loaded.backend_info} | "
            f"Static weights: {loaded.static_weights_gb:.3f} GB | "
            f"Allocated after load: {loaded.vram_after_load_gb:.3f} GB"
        )

        # 1. Prefill TTFT profiling (B=1, L in prefill_lengths)
        for seq_len in cfg.prefill_lengths:
            key = f"{variant}|prefill|B=1|L={seq_len}"
            if not force and is_valid_entry(results, key, ["ttft_ms_mean", "peak_vram_gb"]):
                print(f"  [SKIP] {key}")
                continue

            inputs = build_fixed_inputs(tokenizer, batch_size=1, seq_len=seq_len, device=device)
            times_sec, peak_bytes = time_generate(
                model, inputs, new_tokens=1,
                warmup_runs=cfg.warmup_runs, timed_runs=cfg.timed_runs,
                pad_token_id=pad_id,
            )
            ttft_ms_runs = [t * 1000.0 for t in times_sec]
            ttft_mean, ttft_std = _mean_std(ttft_ms_runs)

            results[key] = {
                "variant": variant,
                "task": "prefill",
                "backend": loaded.backend_info,
                "batch_size": 1,
                "seq_len": seq_len,
                "new_tokens": 1,
                "ttft_ms_mean": round(ttft_mean, 4),
                "ttft_ms_std": round(ttft_std, 4),
                "ttft_ms_runs": [round(x, 4) for x in ttft_ms_runs],
                "prefill_tok_s": round(seq_len / (ttft_mean / 1000.0), 2),
                "static_weights_bytes": loaded.static_weights_bytes,
                "static_weights_gb": round(loaded.static_weights_gb, 4),
                "vram_after_load_gb": round(loaded.vram_after_load_gb, 4),
                "peak_vram_gb": round(peak_bytes / 1e9, 4),
            }
            save_json_checkpoint(cfg.latency_path, results)
            print(
                f"  [PREFILL] L={seq_len:4d} | TTFT={ttft_mean:7.2f} ± {ttft_std:5.2f} ms | "
                f"Peak VRAM={peak_bytes/1e9:.2f} GB"
            )
            del inputs

        # 2. Decode scaling by Batch Size (L=decode_prompt_len, N=decode_new_tokens)
        n_dec = cfg.decode_new_tokens - 1  # 127 decode steps when N=128
        for batch_size in cfg.decode_batch_sizes:
            key = f"{variant}|decode|B={batch_size}|L={cfg.decode_prompt_len}|N={cfg.decode_new_tokens}"
            if not force and is_valid_entry(results, key, ["tpot_ms_mean", "throughput_tok_s_mean", "peak_vram_gb"]):
                print(f"  [SKIP] {key}")
                continue

            inputs = build_fixed_inputs(tokenizer, batch_size=batch_size, seq_len=cfg.decode_prompt_len, device=device)

            # Measure T_prefill_1 for exact same (B, L)
            prefill_times, _ = time_generate(
                model, inputs, new_tokens=1,
                warmup_runs=cfg.warmup_runs, timed_runs=cfg.timed_runs,
                pad_token_id=pad_id,
            )
            t_prefill_mean, t_prefill_std = _mean_std(prefill_times)

            # Measure T_total_N for exact same (B, L, N)
            total_times, peak_bytes = time_generate(
                model, inputs, new_tokens=cfg.decode_new_tokens,
                warmup_runs=cfg.warmup_runs, timed_runs=cfg.timed_runs,
                pad_token_id=pad_id,
            )
            t_total_mean, t_total_std = _mean_std(total_times)

            # Pure decode times per timed run: T_total_N - T_prefill_1_mean
            decode_times = [max(t_tot - t_prefill_mean, 1e-6) for t_tot in total_times]
            tpot_ms_runs = [(dt / n_dec) * 1000.0 for dt in decode_times]
            tps_runs = [(batch_size * n_dec) / dt for dt in decode_times]

            tpot_mean, tpot_std = _mean_std(tpot_ms_runs)
            tps_mean, tps_std = _mean_std(tps_runs)

            # Effective HBM bandwidth (meaningful for weight-read bound decode, especially B=1)
            bw_eff_gbs = (loaded.static_weights_bytes / 1e9) / (tpot_mean / 1000.0)
            hbm_util_pct_gpu = (bw_eff_gbs / gpu_peak_bw_gbs) * 100.0
            hbm_util_pct_1555 = (bw_eff_gbs / A100_40GB_BW_GBS) * 100.0

            results[key] = {
                "variant": variant,
                "task": "decode",
                "backend": loaded.backend_info,
                "batch_size": batch_size,
                "seq_len": cfg.decode_prompt_len,
                "new_tokens": cfg.decode_new_tokens,
                "decode_steps": n_dec,
                "t_prefill_1_ms_mean": round(t_prefill_mean * 1000.0, 4),
                "t_prefill_1_ms_std": round(t_prefill_std * 1000.0, 4),
                "t_total_ms_mean": round(t_total_mean * 1000.0, 4),
                "t_total_ms_std": round(t_total_std * 1000.0, 4),
                "tpot_ms_mean": round(tpot_mean, 4),
                "tpot_ms_std": round(tpot_std, 4),
                "tpot_ms_runs": [round(x, 4) for x in tpot_ms_runs],
                "throughput_tok_s_mean": round(tps_mean, 2),
                "throughput_tok_s_std": round(tps_std, 2),
                "throughput_tok_s_runs": [round(x, 2) for x in tps_runs],
                "static_weights_bytes": loaded.static_weights_bytes,
                "static_weights_gb": round(loaded.static_weights_gb, 4),
                "vram_after_load_gb": round(loaded.vram_after_load_gb, 4),
                "peak_vram_gb": round(peak_bytes / 1e9, 4),
                "bw_eff_gbs": round(bw_eff_gbs, 2),
                "hbm_util_pct_gpu": round(hbm_util_pct_gpu, 2),
                "hbm_util_pct_1555": round(hbm_util_pct_1555, 2),
            }
            save_json_checkpoint(cfg.latency_path, results)
            print(
                f"  [DECODE]  B={batch_size:2d} | TPOT={tpot_mean:6.2f} ± {tpot_std:4.2f} ms/tok | "
                f"Thru={tps_mean:7.1f} tok/s | BW_eff={bw_eff_gbs:6.1f} GB/s ({hbm_util_pct_gpu:4.1f}%) | "
                f"Peak VRAM={peak_bytes/1e9:.2f} GB"
            )
            del inputs

        del model, tokenizer, loaded
        cleanup_gpu()
        print(f"    [CLEANUP OK] VRAM allocated after cleanup: {torch.cuda.memory_allocated()/1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run latency & hardware roofline benchmark.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke-test", action="store_true", help="Run fast smoke test.")
    group.add_argument("--full", action="store_true", help="Run full benchmark (default).")
    parser.add_argument("--variants", nargs="+", default=VARIANT_ORDER, choices=VARIANT_ORDER)
    parser.add_argument("--force", action="store_true", help="Re-run even if keys exist in JSON.")
    args = parser.parse_args()

    cfg = get_config(smoke_test=args.smoke_test)
    run_benchmark(cfg, variants=args.variants, force=args.force)


if __name__ == "__main__":
    main()
