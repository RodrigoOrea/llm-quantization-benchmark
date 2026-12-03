# LLM Weight Quantization Benchmark: Decode Latency, Hardware Efficiency & Generation Quality

An empirical systems-level benchmark evaluating post-training weight quantization (**FP16 vs. INT8-LLM.int8 vs. INT4-NF4 vs. INT4-GPTQ vs. INT4-AWQ**) on **`Qwen/Qwen2.5-7B-Instruct`** running on an **NVIDIA A100-SXM4-80GB** GPU.

> **Full Technical Report:** Read **[REPORT.md](REPORT.md)** for the complete theoretical background on quantization, experimental methodology, all four 300 DPI figures, and an in-depth interpretation of every result.

---

## Key Highlights

- **Decode Throughput Crossover (Marlin vs. FP16):** In eager PyTorch (`transformers.generate()`), Python/CUDA host-dispatch overhead creates a ~16 ms/token floor at `B=1` that hides 4-bit weight-read savings. Once batch size scales (`B ≥ 4`), **INT4-GPTQ (Marlin fused W4A16 CUDA kernel)** breaks ahead of FP16—delivering **+29.3% higher throughput at `B=16` (`905.1` vs. `699.9 tok/s`)** and peaking at **`1,176.2 tok/s` at `B=32`** while cutting peak VRAM by **57.2%** (`7.22 GB` vs. `16.88 GB`).
- **LLM.int8 Outlier Bottleneck Confirmed:** `int8_bnb` achieves near-lossless fidelity (`+0.48%` WikiText-2 PPL, `KL = 0.0133`, `96.0%` GSM8K) and saves `42.8%` weight memory, but dynamic FP16/INT8 outlier decomposition degrades `B=1` decode latency to **`79.29 ms/tok` (4.83× slower than FP16)** at just **`5.4%` HBM utilization**.
- **Kernel Dispatch Matters as Much as Bit-Width:** Comparing three 4-bit methods (`NF4`, `GPTQ-Marlin`, `AWQ-Triton`) with nearly identical weight footprints (`5.57–5.85 GB`, **~63.4% compression**) reveals dramatic performance differences driven purely by kernel fusion and dispatch heuristics—including a non-monotonic prefill speedup in AutoAWQ (`198.76 ms` at `L=512` dropping to `153.86 ms` at `L=2048`) traced directly to its `M >= 1024` cuBLAS fallback threshold in `awq/modules/linear/gemm.py:60`.
- **Strong Reasoning Retention at 4-Bit:** Across 100 GSM8K 0-shot Chain-of-Thought problems (`seed=42`, `0` unparsed outputs), all 4-bit methods retain `92.0%–94.0%` accuracy compared to `95.0%` in FP16, with **INT4-AWQ (`94.0%`)** leading 4-bit mathematical reasoning and **INT4-GPTQ (`93.0%`)** dominating the overall speed–memory–quality frontier.

---

## Summary Results (`Qwen2.5-7B-Instruct`, NVIDIA A100-SXM4-80GB)

| Variant | Static Weights (GB) | Peak VRAM `B=32` (GB) | TPOT `B=1` (ms/tok) | Thru `B=1` (tok/s) | Thru `B=16` (tok/s) | Thru `B=32` (tok/s) | Eff. HBM BW `B=1` (GB/s) | WikiText-2 PPL | Mean KL vs. FP16 | Top-1 Agree (%) | GSM8K Acc (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | 15.23 | 16.88 | 16.42 ± 0.10 | 60.9 | 699.9 | 1136.4 | 927.7 (45.5%) | **5.7460** | 0.0000 | 100.0% | 95.0% |
| **INT8 (LLM.int8 / BnB)** | 8.71 | 10.71 | 79.29 ± 0.50 | 12.6 | 163.9 | 318.6 | 109.9 (5.4%) | 5.7736 | 0.0133 | 92.0% | **96.0%** |
| **INT4-NF4 (BnB)** | 5.85 | 7.51 | 21.66 ± 0.23 | 46.2 | 526.8 | 870.7 | 270.2 (13.2%) | 6.0603 | 0.0912 | 82.0% | 92.0% |
| **INT4-GPTQ (Marlin)** | **5.57** | **7.22** | 16.90 ± 0.21 | 59.2 | **905.1** | **1176.2** | 329.6 (16.2%) | 6.0815 | 0.1178 | 88.0% | 93.0% |
| **INT4-AWQ (Triton)** | **5.57** | **7.22** | 31.34 ± 0.18 | 31.9 | 517.7 | 969.4 | 177.8 (8.7%) | 6.1559 | 0.1270 | 86.0% | 94.0% |

---

## Repository Structure

```text
.
├── README.md                          # Project overview, quick results, and reproduction guide
├── REPORT.md                          # Full academic report (theory, methodology, figures, analysis)
├── PLAN.md                            # Experimental execution checklist and backend engineering log
├── src/
│   ├── config.py                      # Constants, variant registry, smoke/full profiles, atomic JSON checkpoints
│   ├── loaders.py                     # Unified model factory for all 5 variants + strict GPU cleanup (<1 GB assert)
│   ├── bench_latency.py               # Prefill TTFT, Decode TPOT/Throughput scaling, VRAM & HBM roofline profiler
│   ├── eval_quality.py                # WikiText-2 PPL, 50-prompt KL-divergence vs. FP16, GSM8K 0-shot CoT
│   └── generate_plots.py              # Publication-quality 300 DPI Matplotlib figure generator
├── results/
│   ├── latency_metrics.json           # Complete latency, throughput, VRAM, and bandwidth measurements (--full)
│   ├── quality_metrics.json           # Complete PPL, KL-divergence, and GSM8K accuracy results (--full)
│   ├── smoke_latency_metrics.json     # Verification smoke-test latency checkpoints
│   └── smoke_quality_metrics.json     # Verification smoke-test quality checkpoints
└── figures/
    ├── fig1_decode_scaling.png        # TPOT & aggregate throughput vs. batch size (B=1..32)
    ├── fig2_bandwidth_roofline.png    # Effective HBM bandwidth vs. A100 ceiling & Prefill TTFT contrast
    ├── fig3_pareto_quality_latency.png# Quality–latency Pareto frontiers (WikiText-2 PPL & GSM8K + KL)
    └── fig4_vram_breakdown.png        # Static weights vs. peak VRAM scaling across batch sizes
```

---

## Environment & Reproduction

### Tested Hardware & Software Stack
- **GPU:** NVIDIA A100-SXM4-80GB (80 GB HBM2e, 2,039 GB/s theoretical peak bandwidth)
- **Runtime:** Python 3.12.3, PyTorch `2.8.0+cu129`, Triton `3.4.0`
- **Key Libraries:** `transformers==4.51.3`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `optimum==2.3.1`, `datasets==5.0.1`, `autoawq==0.2.9`, `gptqmodel==4.2.5+cu12.torch2.8`, `tokenicer==0.0.5`

### Installation
```bash
pip install --prefer-binary \
  "transformers==4.51.3" "huggingface-hub<1.0,>=0.34.0" "tokenizers<0.22,>=0.21" \
  accelerate bitsandbytes datasets optimum hf_transfer safetensors \
  matplotlib seaborn pandas scipy zstandard

# Prebuilt GPTQModel wheel with Marlin & ExLlamaV2 CUDA kernels for PyTorch 2.8 + CUDA 12
pip install --no-deps \
  "https://github.com/ModelCloud/GPTQModel/releases/download/v4.2.5/gptqmodel-4.2.5+cu12.torch2.8-cp312-cp312-linux_x86_64.whl"
pip install --prefer-binary "tokenicer==0.0.5" device-smi logbar threadpoolctl sentencepiece protobuf

# AutoAWQ (uses native Triton W4A16 fused kernel without legacy PyTorch 2.6 autoawq-kernels ABI)
pip install --no-deps "autoawq==0.2.9"
```

### Running the Benchmark Pipeline
All scripts support atomic, idempotent JSON checkpointing (previously completed keys are automatically skipped unless `--force` is passed) and strict VRAM cleanup (`< 1 GB` asserted between variants).

```bash
export PROJECT_DIR="$(pwd)"
export HF_HOME="/path/to/hf_cache"

# 1. Fast end-to-end verification across all 5 variants
python3 src/bench_latency.py --smoke-test
python3 src/eval_quality.py --smoke-test

# 2. Full experimental sweep (3 warm-up + 5 timed runs; 32 WikiText blocks; 50 KL prompts; 100 GSM8K problems)
python3 src/bench_latency.py --full
python3 src/eval_quality.py --full

# 3. Regenerate all four 300 DPI figures from JSON checkpoints
python3 src/generate_plots.py
```

---

## Documentation
- **[REPORT.md](REPORT.md)** — Full Deep Learning project report covering quantization theory, experimental design, embedded figures, and quantitative analysis.
- **[PLAN.md](PLAN.md)** — Detailed phase checklist and kernel/dependency engineering log.
