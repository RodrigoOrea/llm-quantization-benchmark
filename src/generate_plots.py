"""Generate publication-quality 300 DPI figures from benchmark JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import (
    A100_40GB_BW_GBS,
    FIGURES_DIR,
    LATENCY_RESULTS_PATH,
    MODEL_VARIANTS,
    QUALITY_RESULTS_PATH,
    VARIANT_ORDER,
    ensure_dirs,
)

# ---------------------------------------------------------------------------
# Global Styling
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MARKERS = {
    "fp16": "o",
    "int8_bnb": "s",
    "int4_nf4": "^",
    "int4_gptq": "D",
    "int4_awq": "P",
}


def load_results(latency_path: Path, quality_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    with latency_path.open("r", encoding="utf-8") as f:
        lat = json.load(f)
    with quality_path.open("r", encoding="utf-8") as f:
        qual = json.load(f)
    return lat, qual


def get_available_variants(lat: Dict[str, Any], qual: Dict[str, Any] | None = None) -> List[str]:
    present = []
    for v in VARIANT_ORDER:
        has_lat = any(k.startswith(f"{v}|") for k in lat.keys())
        has_qual = True if qual is None else (v in qual)
        if has_lat and has_qual:
            present.append(v)
    return present


# ---------------------------------------------------------------------------
# Figure 1: Decode Scaling (TPOT & Throughput vs Batch Size)
# ---------------------------------------------------------------------------
def plot_fig1_decode_scaling(lat: Dict[str, Any], out_dir: Path) -> Path:
    variants = get_available_variants(lat)
    meta = lat.get("_meta", {})
    prompt_len = meta.get("decode_prompt_len", 256)
    new_tokens = meta.get("decode_new_tokens", 128)
    batch_sizes = sorted({
        int(v["batch_size"])
        for k, v in lat.items()
        if isinstance(v, dict) and v.get("task") == "decode"
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    for var in variants:
        cfg = MODEL_VARIANTS[var]
        bs_list, tpot_means, tpot_stds, tps_means, tps_stds = [], [], [], [], []
        for b in batch_sizes:
            key = f"{var}|decode|B={b}|L={prompt_len}|N={new_tokens}"
            if key in lat:
                rec = lat[key]
                bs_list.append(b)
                tpot_means.append(rec["tpot_ms_mean"])
                tpot_stds.append(rec["tpot_ms_std"])
                tps_means.append(rec["throughput_tok_s_mean"])
                tps_stds.append(rec["throughput_tok_s_std"])

        if not bs_list:
            continue

        ax1.errorbar(
            bs_list, tpot_means, yerr=tpot_stds,
            label=cfg["label"], color=cfg["color"], marker=MARKERS[var],
            linewidth=2.2, markersize=7, capsize=3.5,
        )
        ax2.errorbar(
            bs_list, tps_means, yerr=tps_stds,
            label=cfg["label"], color=cfg["color"], marker=MARKERS[var],
            linewidth=2.2, markersize=7, capsize=3.5,
        )

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(batch_sizes)
    ax1.set_xticklabels([str(b) for b in batch_sizes])
    ax1.set_xlabel("Batch Size (B)")
    ax1.set_ylabel("TPOT (ms / output token)")
    ax1.set_title(f"A. Decode Latency (TPOT) vs. Batch Size (L={prompt_len}, N={new_tokens})")
    ax1.legend(loc="best", frameon=True)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(batch_sizes)
    ax2.set_xticklabels([str(b) for b in batch_sizes])
    ax2.set_xlabel("Batch Size (B)")
    ax2.set_ylabel("Aggregate Throughput (tokens / s)")
    ax2.set_title(f"B. Decode Throughput vs. Batch Size (L={prompt_len}, N={new_tokens})")
    ax2.legend(loc="best", frameon=True)

    gpu_name = meta.get("gpu_name", "NVIDIA A100")
    fig.suptitle(f"Qwen2.5-7B-Instruct Decode Scaling on {gpu_name}", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "fig1_decode_scaling.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 2: HBM Bandwidth Roofline & Prefill vs Decode Contrast
# ---------------------------------------------------------------------------
def plot_fig2_bandwidth_roofline(lat: Dict[str, Any], out_dir: Path) -> Path:
    variants = get_available_variants(lat)
    meta = lat.get("_meta", {})
    gpu_name = meta.get("gpu_name", "NVIDIA A100")
    peak_bw = float(meta.get("gpu_peak_bw_gbs", A100_40GB_BW_GBS))
    prompt_len = meta.get("decode_prompt_len", 256)
    new_tokens = meta.get("decode_new_tokens", 128)

    prefill_lengths = sorted({
        int(v["seq_len"])
        for k, v in lat.items()
        if isinstance(v, dict) and v.get("task") == "prefill"
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    # Left panel: Effective HBM Bandwidth at B=1
    labels, bws, colors, utils_gpu, utils_1555 = [], [], [], [], []
    for var in variants:
        key = f"{var}|decode|B=1|L={prompt_len}|N={new_tokens}"
        if key not in lat:
            continue
        rec = lat[key]
        labels.append(MODEL_VARIANTS[var]["short_label"])
        bws.append(rec["bw_eff_gbs"])
        colors.append(MODEL_VARIANTS[var]["color"])
        utils_gpu.append(rec["hbm_util_pct_gpu"])
        utils_1555.append(rec["hbm_util_pct_1555"])

    x = np.arange(len(labels))
    bars = ax1.bar(x, bws, color=colors, width=0.58, edgecolor="black", linewidth=0.7)

    ax1.axhline(
        peak_bw, color="#b22222", linestyle="--", linewidth=1.8,
        label=f"{gpu_name} Peak HBM ({peak_bw:.0f} GB/s)",
    )
    if abs(peak_bw - A100_40GB_BW_GBS) > 1.0:
        ax1.axhline(
            A100_40GB_BW_GBS, color="#555555", linestyle=":", linewidth=1.5,
            label=f"A100-40GB Ref. ({A100_40GB_BW_GBS:.0f} GB/s)",
        )

    for bar, bw, u_gpu in zip(bars, bws, utils_gpu):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(peak_bw * 0.015, 20),
            f"{bw:.0f} GB/s\n({u_gpu:.1f}%)",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Effective HBM Bandwidth at B=1 (GB/s)")
    ax1.set_ylim(0, max(peak_bw, max(bws) if bws else 1000) * 1.15)
    ax1.set_title("A. Effective HBM Bandwidth (B=1 Decode) vs. Hardware Ceiling")
    ax1.legend(loc="upper right", frameon=True)

    # Right panel: Prefill TTFT vs Sequence Length (+ TPOT B=1 annotation)
    for var in variants:
        cfg = MODEL_VARIANTS[var]
        ls, ttft_m, ttft_s = [], [], []
        for L in prefill_lengths:
            key = f"{var}|prefill|B=1|L={L}"
            if key in lat:
                ls.append(L)
                ttft_m.append(lat[key]["ttft_ms_mean"])
                ttft_s.append(lat[key]["ttft_ms_std"])
        if not ls:
            continue
        dec_key = f"{var}|decode|B=1|L={prompt_len}|N={new_tokens}"
        tpot_str = f" (TPOT={lat[dec_key]['tpot_ms_mean']:.1f}ms)" if dec_key in lat else ""
        ax2.errorbar(
            ls, ttft_m, yerr=ttft_s,
            label=f"{cfg['short_label']}{tpot_str}",
            color=cfg["color"], marker=MARKERS[var],
            linewidth=2.2, markersize=7, capsize=3.5,
        )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(prefill_lengths)
    ax2.set_xticklabels([str(L) for L in prefill_lengths])
    ax2.set_xlabel("Prompt Length L (tokens, B=1)")
    ax2.set_ylabel("TTFT — Time To First Token (ms)")
    ax2.set_title("B. Prefill Latency (TTFT, Compute-Bound) vs. Decode TPOT")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)

    fig.suptitle(f"Hardware Roofline & Prefill/Decode Regime Contrast ({gpu_name})", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "fig2_bandwidth_roofline.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 3: Pareto Frontier (Quality vs Decode Latency TPOT B=1)
# ---------------------------------------------------------------------------
def _compute_pareto_indices(xs: List[float], ys: List[float], minimize_y: bool) -> List[int]:
    """Return sorted indices on the Pareto frontier (always minimizing x)."""
    order = sorted(range(len(xs)), key=lambda i: (xs[i], ys[i] if minimize_y else -ys[i]))
    pareto = []
    best_y = float("inf") if minimize_y else float("-inf")
    for idx in order:
        y = ys[idx]
        if (minimize_y and y <= best_y) or ((not minimize_y) and y >= best_y):
            pareto.append(idx)
            best_y = y
    return pareto


def plot_fig3_pareto_quality_latency(lat: Dict[str, Any], qual: Dict[str, Any], out_dir: Path) -> Path:
    variants = get_available_variants(lat, qual)
    meta = lat.get("_meta", {})
    prompt_len = meta.get("decode_prompt_len", 256)
    new_tokens = meta.get("decode_new_tokens", 128)

    rows = []
    for var in variants:
        dec_key = f"{var}|decode|B=1|L={prompt_len}|N={new_tokens}"
        if dec_key not in lat or var not in qual:
            continue
        q = qual[var]
        if q.get("wikitext_ppl") is None or q.get("gsm8k_accuracy_pct") is None:
            continue
        rows.append({
            "var": var,
            "tpot": lat[dec_key]["tpot_ms_mean"],
            "ppl": q["wikitext_ppl"],
            "gsm8k": q["gsm8k_accuracy_pct"],
            "kl": q.get("kl_divergence_mean", 0.0),
        })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    if rows:
        tpots = [r["tpot"] for r in rows]
        ppls = [r["ppl"] for r in rows]
        accs = [r["gsm8k"] for r in rows]

        # Explicit non-overlapping offsets (in points) for clean camera-ready layout
        offsets_a = {
            "fp16": (14, 12),
            "int8_bnb": (-110, 14),
            "int4_nf4": (18, -32),
            "int4_gptq": (14, 16),
            "int4_awq": (16, 12),
        }
        offsets_b = {
            "fp16": (14, -28),
            "int8_bnb": (-155, -34),
            "int4_nf4": (16, 12),
            "int4_gptq": (14, 16),
            "int4_awq": (16, -28),
        }
        arrow_kw = dict(arrowstyle="-", color="#666666", lw=0.9, shrinkA=0, shrinkB=5)

        # Panel A: PPL vs TPOT (lower-left is better)
        p_idx_a = _compute_pareto_indices(tpots, ppls, minimize_y=True)
        if len(p_idx_a) >= 2:
            ax1.plot(
                [tpots[i] for i in p_idx_a],
                [ppls[i] for i in p_idx_a],
                color="#333333", linestyle="--", linewidth=1.6, alpha=0.8,
                label="Pareto Frontier", zorder=1,
            )
        for r in rows:
            cfg = MODEL_VARIANTS[r["var"]]
            ax1.scatter(
                r["tpot"], r["ppl"],
                color=cfg["color"], marker=MARKERS[r["var"]],
                s=130, edgecolor="black", linewidth=0.9, zorder=3,
                label=cfg["short_label"],
            )
            dx, dy = offsets_a.get(r["var"], (12, 10))
            ax1.annotate(
                f"{cfg['short_label']}\nPPL={r['ppl']:.3f} | KL={r['kl']:.4f}",
                (r["tpot"], r["ppl"]),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=8.4, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cfg["color"], alpha=0.92),
                arrowprops=arrow_kw,
            )

        ax1.set_xlim(min(tpots) - 4, max(tpots) + 8)
        ax1.set_ylim(min(ppls) - 0.04, max(ppls) + 0.08)
        ax1.set_xlabel("Decode Latency TPOT at B=1 (ms / token)  [Lower is Better]")
        ax1.set_ylabel("WikiText-2 Perplexity  [Lower is Better]")
        ax1.set_title("A. Pareto Frontier: Perplexity vs. Decode Latency")
        ax1.legend(loc="center right", frameon=True, fontsize=8.8)

        # Panel B: GSM8K Accuracy vs TPOT (upper-left is better)
        p_idx_b = _compute_pareto_indices(tpots, accs, minimize_y=False)
        if len(p_idx_b) >= 2:
            ax2.plot(
                [tpots[i] for i in p_idx_b],
                [accs[i] for i in p_idx_b],
                color="#333333", linestyle="--", linewidth=1.6, alpha=0.8,
                label="Pareto Frontier", zorder=1,
            )
        for r in rows:
            cfg = MODEL_VARIANTS[r["var"]]
            ax2.scatter(
                r["tpot"], r["gsm8k"],
                color=cfg["color"], marker=MARKERS[r["var"]],
                s=130, edgecolor="black", linewidth=0.9, zorder=3,
                label=cfg["short_label"],
            )
            dx, dy = offsets_b.get(r["var"], (12, 10))
            ax2.annotate(
                f"{cfg['short_label']}\n{r['gsm8k']:.1f}% | KL={r['kl']:.4f}",
                (r["tpot"], r["gsm8k"]),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=8.4, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cfg["color"], alpha=0.92),
                arrowprops=arrow_kw,
            )

        ax2.set_xlim(min(tpots) - 4, max(tpots) + 8)
        ax2.set_ylim(min(accs) - 0.6, max(accs) + 0.6)
        ax2.set_xlabel("Decode Latency TPOT at B=1 (ms / token)  [Lower is Better]")
        ax2.set_ylabel("GSM8K 0-Shot CoT Accuracy (%)  [Higher is Better]")
        ax2.set_title("B. Pareto Frontier: Reasoning Accuracy vs. Decode Latency")
        ax2.legend(loc="lower right", frameon=True, fontsize=8.8)

    fig.suptitle("Quality–Latency Trade-off & KL Fidelity (Qwen2.5-7B-Instruct)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "fig3_pareto_quality_latency.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 4: VRAM Breakdown (Static Weights vs Peak VRAM across Batch Sizes)
# ---------------------------------------------------------------------------
def plot_fig4_vram_breakdown(lat: Dict[str, Any], out_dir: Path) -> Path:
    variants = get_available_variants(lat)
    meta = lat.get("_meta", {})
    prompt_len = meta.get("decode_prompt_len", 256)
    new_tokens = meta.get("decode_new_tokens", 128)
    batch_sizes = sorted({
        int(v["batch_size"])
        for k, v in lat.items()
        if isinstance(v, dict) and v.get("task") == "decode"
    })
    max_b = max(batch_sizes) if batch_sizes else 32

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left panel: Grouped bars (Static weights, Peak B=1, Peak B=max_b)
    labels, w_gb, p_b1, p_bmax = [], [], [], []
    for var in variants:
        k1 = f"{var}|decode|B=1|L={prompt_len}|N={new_tokens}"
        km = f"{var}|decode|B={max_b}|L={prompt_len}|N={new_tokens}"
        if k1 not in lat:
            continue
        labels.append(MODEL_VARIANTS[var]["short_label"])
        w_gb.append(lat[k1]["static_weights_gb"])
        p_b1.append(lat[k1]["peak_vram_gb"])
        p_bmax.append(lat[km]["peak_vram_gb"] if km in lat else lat[k1]["peak_vram_gb"])

    x = np.arange(len(labels))
    width = 0.26
    b1 = ax1.bar(x - width, w_gb, width, label="Static Weights", color="#4c72b0", edgecolor="black", linewidth=0.6)
    b2 = ax1.bar(x, p_b1, width, label="Peak VRAM (B=1)", color="#55a868", edgecolor="black", linewidth=0.6)
    b3 = ax1.bar(x + width, p_bmax, width, label=f"Peak VRAM (B={max_b})", color="#c44e52", edgecolor="black", linewidth=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.25, f"{h:.1f}", ha="center", va="bottom", fontsize=8.3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("GPU Memory (GB)")
    ax1.set_title(f"A. Static Model Weights vs. Peak VRAM (B=1 & B={max_b})")
    ax1.legend(loc="upper right", frameon=True)

    # Right panel: Peak VRAM scaling across batch sizes
    for var in variants:
        cfg = MODEL_VARIANTS[var]
        bs_list, peaks = [], []
        for b in batch_sizes:
            key = f"{var}|decode|B={b}|L={prompt_len}|N={new_tokens}"
            if key in lat:
                bs_list.append(b)
                peaks.append(lat[key]["peak_vram_gb"])
        if bs_list:
            ax2.plot(
                bs_list, peaks,
                label=cfg["label"], color=cfg["color"], marker=MARKERS[var],
                linewidth=2.2, markersize=7,
            )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(batch_sizes)
    ax2.set_xticklabels([str(b) for b in batch_sizes])
    ax2.set_xlabel("Batch Size (B)")
    ax2.set_ylabel("Peak Allocated VRAM (GB)")
    ax2.set_title(f"B. Peak VRAM Scaling by Batch Size (L={prompt_len}, N={new_tokens})")
    ax2.legend(loc="best", frameon=True)

    fig.suptitle("GPU Memory Footprint & KV-Cache Scaling Breakdown", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "fig4_vram_breakdown.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark plots (300 DPI).")
    parser.add_argument("--latency", type=Path, default=LATENCY_RESULTS_PATH)
    parser.add_argument("--quality", type=Path, default=QUALITY_RESULTS_PATH)
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    ensure_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lat, qual = load_results(args.latency, args.quality)

    p1 = plot_fig1_decode_scaling(lat, args.out_dir)
    p2 = plot_fig2_bandwidth_roofline(lat, args.out_dir)
    p3 = plot_fig3_pareto_quality_latency(lat, qual, args.out_dir)
    p4 = plot_fig4_vram_breakdown(lat, args.out_dir)

    print("Generated figures:")
    for p in (p1, p2, p3, p4):
        print(f"  - {p}")


if __name__ == "__main__":
    main()
