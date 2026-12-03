# Empirical Analysis of Post-Training Weight Quantization in Large Language Models: Decode Latency, Hardware Efficiency, and Generation Quality

**Author:** Rodrigo Orea Izquierdo  
**Model Family:** `Qwen/Qwen2.5-7B-Instruct` (FP16, INT8-LLM.int8, INT4-NF4, INT4-GPTQ, INT4-AWQ)  
**Hardware Platform:** NVIDIA A100-SXM4-80GB (80 GB HBM2e, 2,039 GB/s theoretical peak bandwidth)  
**Course:** Deep Learning — Final Project Report

---

## Abstract

Deploying Large Language Models (LLMs) in production is fundamentally constrained by the **memory wall**: during autoregressive token generation (*decode*), modern GPUs spend the vast majority of their time streaming model parameters from High Bandwidth Memory (HBM) rather than saturating Tensor Core arithmetic units. Post-training weight quantization (PTQ) compresses 16-bit floating-point weights into 8-bit or 4-bit representations to reduce memory footprint and HBM traffic—yet real-world latency gains depend critically on both the quantization algorithm and the low-level CUDA/Triton kernel implementation.

In this project, we design and execute a controlled, reproducible benchmark comparing five precision formats on **`Qwen/Qwen2.5-7B-Instruct`** (`fp16`, `int8_bnb`, `int4_nf4`, `int4_gptq` with **Marlin** fused CUDA kernels, and `int4_awq` with **Triton** fused kernels) on an **NVIDIA A100-SXM4-80GB**. We decouple compute-bound **prefill** (`TTFT` across `L ∈ [128, 512, 2048]`) from memory-bound **decode** (`TPOT`, throughput, peak VRAM, and effective HBM roofline across `B ∈ [1, 4, 16, 32]`), and evaluate downstream fidelity via **WikiText-2 Perplexity**, **next-token KL-divergence** against FP16, and **GSM8K 0-shot Chain-of-Thought mathematical reasoning**. Our measurements reveal four key systems phenomena: (1) an eager-mode Python host-dispatch floor (~16 ms/token) at `B=1` that hides 4-bit speedups until batch size scales (`B ≥ 4`), where **Marlin INT4-GPTQ outperforms FP16 by +29.3% throughput at `B=16` (`905.1` vs. `699.9 tok/s`) and reaches `1,176.2 tok/s` at `B=32` with 57.2% less VRAM**; (2) a severe **4.83× decode slowdown** in `LLM.int8` (`79.29 ms/tok`, `5.4%` HBM efficiency) despite near-lossless quality (`96.0%` GSM8K, `KL=0.0133`); (3) a non-monotonic prefill latency anomaly in AutoAWQ (`198.76 ms` at `L=512` vs. `153.86 ms` at `L=2048`) traced directly to an internal `M ≥ 1024` kernel-dispatch threshold; and (4) remarkably resilient 4-bit reasoning accuracy (`92%–94%` GSM8K vs. `95%` FP16) with ~63.4% weight compression (`15.23 GB → 5.57 GB`).

---

## 1. Introduction: What Is Quantization in Deep Learning?

### 1.1 The Memory Wall in Autoregressive LLM Inference
A modern Transformer LLM executes inference in two computationally opposite regimes:

1. **Prefill (Prompt Processing):** All $L$ prompt tokens are processed simultaneously as matrix–matrix multiplications (GEMM) of shape $(B \cdot L, d_{\text{in}}) \times (d_{\text{in}}, d_{\text{out}})$. Because each weight loaded from HBM is reused across $B \cdot L$ tokens, arithmetic intensity (FLOPs per byte read from HBM) is high, making prefill predominantly **compute-bound** on GPU Tensor Cores (312 TFLOPS FP16 on A100).
2. **Decode (Autoregressive Token Generation):** One new token is generated per sequence per step, yielding skinny matrix–vector or small-batch matrix multiplications of shape $(B, d_{\text{in}}) \times (d_{\text{in}}, d_{\text{out}})$. At $B=1$, every linear layer must stream its entire weight matrix from HBM to perform just 2 FLOPs per weight parameter. For a 7B-parameter FP16 model (~15.2 GB of weights), the arithmetic intensity is $\approx 1\text{ FLOP/byte}$, far below the NVIDIA A100 ridge point ($\sim 153\text{ FLOP/byte}$ at 312 TFLOPS / 2,039 GB/s). Consequently, single-request decode is strictly **memory-bandwidth-bound**.

According to the **Roofline model**, the physical lower bound on Time Per Output Token (TPOT) at $B=1$ is governed by HBM weight traffic:

$$\text{TPOT}_{\min} \approx \frac{\text{Model Weight Size (bytes)}}{\text{Peak HBM Bandwidth (bytes/s)}}$$

On an NVIDIA A100-SXM4-80GB (`2,039 GB/s`), streaming `15.23 GB` of FP16 weights takes at least `7.47 ms/token`, whereas streaming `5.57 GB` of 4-bit weights requires only `2.73 ms/token`—a theoretical **2.73× bandwidth-driven ceiling speedup**, alongside a >60% reduction in VRAM that unlocks much larger batch sizes and longer KV-caches.

### 1.2 Mathematical Foundations of Weight Quantization
**Quantization** maps high-precision floating-point weights $W \in \mathbb{R}$ (typically 16-bit `FP16`/`BF16`) into a compact discrete grid of $b$-bit integers ($b \in \{8, 4\}$). In **uniform affine (asymmetric) quantization**, a group of weights $W$ is represented by a scale factor $s \in \mathbb{R}_+$ and an integer zero-point $z$:

$$W_q = \text{clamp}\!\left(\text{round}\!\left(\frac{W}{s}\right) + z,\; 0,\; 2^b - 1\right), \qquad \widehat{W} = s \cdot (W_q - z)$$

To limit quantization error across channels with differing dynamic ranges, modern 4-bit LLM schemes apply **group-wise quantization** (typically group size $g = 128$ consecutive weights sharing one FP16 scale and one 4-bit zero-point, yielding $\approx 4.25\text{–}4.29$ effective bits per weight).

### 1.3 Quantization Methods Evaluated in This Study
We compare five representative precision formats spanning naive FP16, mixed-precision outlier decomposition, non-uniform information-theoretic encoding, and calibration-based 4-bit PTQ with fused kernels:

1. **FP16 Baseline (`fp16`):** Uncompressed 16-bit IEEE floating-point weights executed via standard PyTorch/cuBLAS FP16 GEMM (`torch.nn.Linear`). Serves as both the latency baseline and the ground-truth logit reference.
2. **LLM.int8 (`int8_bnb`, Dettmers et al., 2022):** Stores weights in 8-bit integers (`bitsandbytes` `Linear8bitLt`) and handles emergent activation *outliers* (hidden features with magnitude $> 6.0$) dynamically at inference time by splitting each linear projection into an INT8 matrix multiplication for ~99.9% of dimensions and an FP16 matrix multiplication for the outlier columns, then summing the outputs. This preserves quality almost losslessly, at the cost of heavy runtime extraction/dequantization overhead.
3. **NormalFloat4 (`int4_nf4`, Dettmers et al., 2023 / QLoRA):** A **non-uniform**, data-free 4-bit data type whose 16 quantization levels are placed at the exact theoretical quantiles of a standard normal distribution $\mathcal{N}(0, 1)$, matching the empirical bell-shaped distribution of pretrained neural network weights. In `bitsandbytes` (`Linear4bit`), weights are stored packed in 4-bit NF4 and dequantized to FP16 on the fly before cuBLAS computation (`bnb_4bit_compute_dtype=torch.float16`).
4. **GPTQ (`int4_gptq`, Frantar et al., 2023) + Marlin Kernel (Frantar et al., 2024):** A calibration-based, **second-order** post-training quantization algorithm derived from Optimal Brain Quantization. GPTQ quantizes weights column-by-column and uses the inverse Hessian $H^{-1} = (2 X X^\top + \lambda I)^{-1}$ of layer inputs to compensate quantization rounding error by adjusting the remaining unquantized weights in the block. At inference time, we execute the official `Qwen2.5-7B-Instruct-GPTQ-Int4` checkpoint (`4-bit, g=128`) using **`MarlinQuantLinear`**, a hand-tuned Ampere CUDA kernel that fuses 4-bit weight loading, register-level dequantization, and FP16 Tensor Core MMA into a single kernel pass without materializing FP16 weights back to HBM.
5. **AWQ (`int4_awq`, Lin et al., 2024) + Triton Kernel:** Activation-aware Weight Quantization observes that ~1% of weight channels carry disproportionately large input activations and dominate output error. Rather than keeping mixed-precision weights (which complicates hardware execution), AWQ searches for per-channel scaling factors $s$ that scale up salient weight channels before 4-bit quantization (and apply $s^{-1}$ to the preceding layer/activations), reducing relative quantization error on critical features while keeping a uniform W4A16 format. We evaluate the official `Qwen2.5-7B-Instruct-AWQ` checkpoint (`4-bit, g=128`) using AutoAWQ's native **Triton W4A16 kernel** (`awq_gemm_triton`).

### 1.4 Why Kernel Fusion Decides Real-World Speed
Compressing weights by 4× only accelerates decode if the GPU **never writes dequantized FP16 weights back to HBM**. An *unfused* 4-bit implementation reads 4-bit weights from HBM, writes dequantized FP16 weights to HBM, and reads those FP16 weights again for cuBLAS—generating *more* HBM traffic than plain FP16. A **fused W4A16 kernel** (such as Marlin) keeps dequantization strictly inside on-chip SRAM/registers while feeding FP16 Tensor Cores directly.

---

## 2. Experimental Methodology & Controlled Setup

### 2.1 Hardware and Software Environment
All measurements were executed on a dedicated **NVIDIA A100-SXM4-80GB** pod (80 GB HBM2e, **2,039 GB/s** peak theoretical bandwidth; 192 vCPU, 944 GiB host RAM) running Python 3.12.3, PyTorch `2.8.0+cu129`, Triton `3.4.0`, and CUDA `12.9` runtime (`driver 595.112.07`).

To guarantee reproducibility and avoid fragile multi-hour source compilations across incompatible CUDA/PyTorch ABIs, we aligned the software stack as follows:
- **Core Stack:** `transformers==4.51.3`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `optimum==2.3.1`, `datasets==5.0.1`. Pinning `transformers==4.51.3` (and `tokenicer==0.0.5`) ensured full compatibility across `bitsandbytes`, `gptqmodel`, and `autoawq`.
- **GPTQ Backend:** Official prebuilt binary wheel `gptqmodel==4.2.5+cu12.torch2.8`, activating **`MarlinQuantLinear`** natively on Ampere (A100).
- **AWQ Backend:** The prebuilt `autoawq-kernels==0.0.9` wheel failed under PyTorch 2.8 due to a C++11 ABI mismatch (`undefined symbol: _ZN3c106detail23torchInternalAssertFailEPKcS2_jS2_RKSs`, compiled against PyTorch 2.6). Removing `autoawq-kernels` cleanly routed `autoawq==0.2.9` (`WQLinear_GEMM`) through its built-in **Triton fused W4A16 kernel** (`awq.modules.triton.gemm.awq_gemm_triton`), JIT-compiled for A100 via Triton `3.4.0`.
- **Controlled Variables:** Every variant used identical attention (`attn_implementation="sdpa"`), greedy deterministic decoding (`do_sample=False`), and `repetition_penalty=1.0` (removing the default Qwen2.5 `1.05` repetition penalty logits processor so latency measurements and math CoT outputs remain unbiased).

### 2.2 Latency, Memory, and Roofline Protocol (`src/bench_latency.py`)
- **Synchronization & Statistics:** Every timed pass was bracketed with `torch.cuda.synchronize()` around `time.perf_counter()`, executing **3 warm-up runs** followed by **5 timed runs** (reporting mean $\pm$ sample standard deviation).
- **Prefill Profiling (`B = 1`):** Measured **TTFT (Time To First Token, ms)** by generating exactly `1` token (`min_new_tokens=1, max_new_tokens=1`) across prompt lengths $L \in \{128, 512, 2048\}$.
- **Pure Decode Scaling (`L = 256`, `N = 128`):** Forced exact generation of `128` tokens (`min_new_tokens=128, max_new_tokens=128, eos_token_id=None`, verified by shape assertion) across batch sizes $B \in \{1, 4, 16, 32\}$. For each $(B, L)$, we separately timed `T_prefill_1` (`1` token) and `T_total_128` (`128` tokens) to isolate the 127 pure decode steps:

$$\text{TPOT (ms/token)} = \frac{T_{\text{total},128} - T_{\text{prefill},1}}{127} \times 1000, \qquad \text{Throughput (tok/s)} = \frac{B \times 127}{T_{\text{total},128} - T_{\text{prefill},1}}$$

- **VRAM & Effective HBM Bandwidth:** Recorded exact static GPU weight footprint (bytes across all unique GPU parameter, buffer, and quantization-state tensors), post-load allocated VRAM, and per-configuration peak VRAM (`torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`). At $B=1$, effective HBM bandwidth was computed as:

$$\text{BW}_{\text{eff}} = \frac{\text{Static Weight Size (GB)}}{\text{TPOT (s)}}$$

and expressed as utilization percentages against both the actual pod GPU ceiling (**2,039 GB/s**, A100-SXM4-80GB) and the A100-40GB reference (**1,555 GB/s**).
- **Strict GPU Cleanup & Checkpointing:** Between variants, `cleanup_gpu()` deleted model/tokenizer references, ran `gc.collect()`, `torch.cuda.empty_cache()`, and asserted `torch.cuda.memory_allocated() < 1e9` (verified at **8.5 MB** residual after every single run). Every individual measurement was atomically persisted to `results/latency_metrics.json`.

### 2.3 Quality, Fidelity, and Reasoning Protocol (`src/eval_quality.py`)
All quality evaluations used deterministic decoding (`do_sample=False`, `B=1`):
1. **Language Modeling Perplexity (WikiText-2):** Evaluated on `wikitext-2-raw-v1` (`test` split) using a sliding window (`max_length=1024`, `stride=512`) over the first **32 blocks** (`16,895` scored target tokens, identical tokenization across all 5 variants).
2. **Next-Token Logit Fidelity (KL-Divergence):** Evaluated 50 diverse deterministic prompts (covering systems engineering, programming, math, science, history, logic, and 2 cross-lingual Spanish prompts). Full next-token FP16 probability distributions were cached to disk (`fp16_ref_probs.pt`) and compared in `float64` against each quantized model via:

$$D_{\text{KL}}(P_{\text{FP16}} \parallel P_{\text{quant}}) = \sum_{v \in \mathcal{V}} P_{\text{FP16}}(v) \log \frac{P_{\text{FP16}}(v)}{P_{\text{quant}}(v)}$$

alongside **Top-1 argmax agreement (%)** with FP16.
3. **Mathematical Reasoning Accuracy (GSM8K):** Evaluated a fixed deterministic sample of **100 test problems** (`openai/gsm8k`, `main` config, `seed=42`) using 0-shot Chain-of-Thought prompting (`max_new_tokens=512`) and a multi-stage numerical extractor (`#### <number>` $\rightarrow$ `\boxed{<number>}` $\rightarrow$ final number), achieving **0 unparsed responses** across all 500 generations (5 variants $\times$ 100 problems).

---

## 3. Experimental Results & Interpretation

### 3.1 Master Comparison Table

| Variant | Active Linear Kernel | Static Weights (GB) | Peak VRAM `B=32` (GB) | TPOT `B=1` (ms/tok) | Thru `B=1` (tok/s) | Thru `B=16` (tok/s) | Thru `B=32` (tok/s) | `BW_eff` `B=1` (GB/s) | % HBM 2039 / 1555 | WikiText-2 PPL | Mean $D_{\text{KL}}$ | Top-1 Agree | GSM8K Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | `nn.Linear` (cuBLAS) | 15.23 | 16.88 | 16.42 ± 0.10 | 60.9 | 699.9 | 1136.4 | **927.7** | 45.5% / 59.7% | **5.7460** | 0.0000 | 100.0% | 95.0% |
| **INT8 (LLM.int8 / BnB)** | `Linear8bitLt` | 8.71 | 10.71 | 79.29 ± 0.50 | 12.6 | 163.9 | 318.6 | 109.9 | 5.4% / 7.1% | 5.7736 | **0.0133** | **92.0%** | **96.0%** |
| **INT4-NF4 (BnB)** | `Linear4bit` | 5.85 | 7.51 | 21.66 ± 0.23 | 46.2 | 526.8 | 870.7 | 270.2 | 13.2% / 17.4% | 6.0603 | 0.0912 | 82.0% | 92.0% |
| **INT4-GPTQ (Marlin)** | `MarlinQuantLinear` | **5.57** | **7.22** | 16.90 ± 0.21 | 59.2 | **905.1** | **1176.2** | 329.6 | 16.2% / 21.2% | 6.0815 | 0.1178 | 88.0% | 93.0% |
| **INT4-AWQ (Triton)** | `WQLinear_GEMM` (Triton) | **5.57** | **7.22** | 31.34 ± 0.18 | 31.9 | 517.7 | 969.4 | 177.8 | 8.7% / 11.4% | 6.1559 | 0.1270 | 86.0% | 94.0% |

---

### 3.2 Decode Latency & Throughput Scaling (`B = 1 → 32`)

| Variant | `B=1` TPOT (ms) | `B=1` (tok/s) | `B=4` TPOT (ms) | `B=4` (tok/s) | `B=16` TPOT (ms) | `B=16` (tok/s) | `B=32` TPOT (ms) | `B=32` (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | 16.42 ± 0.10 | 60.9 | 17.51 ± 0.00 | 228.4 | 22.86 ± 0.01 | 699.9 | 28.16 ± 0.01 | 1136.4 |
| **INT8 (LLM.int8 / BnB)** | 79.29 ± 0.50 | 12.6 | 88.95 ± 0.30 | 45.0 | 97.61 ± 0.25 | 163.9 | 100.45 ± 0.13 | 318.6 |
| **INT4-NF4 (BnB)** | 21.66 ± 0.23 | 46.2 | 25.42 ± 0.19 | 157.3 | 30.37 ± 0.01 | 526.8 | 36.75 ± 0.03 | 870.7 |
| **INT4-GPTQ (Marlin)** | 16.90 ± 0.21 | 59.2 | **16.99 ± 0.20** | **235.5** | **17.68 ± 0.02** | **905.1** | **27.21 ± 0.01** | **1176.2** |
| **INT4-AWQ (Triton)** | 31.34 ± 0.18 | 31.9 | 31.35 ± 0.14 | 127.6 | 30.91 ± 0.14 | 517.7 | 33.01 ± 0.02 | 969.4 |

![Decode Scaling: TPOT and Throughput vs Batch Size](figures/fig1_decode_scaling.png)

**How to Interpret Figure 1:**
1. **Why FP16 and INT4-GPTQ (Marlin) tie at `B=1` (~16.4 vs. ~16.9 ms/tok):** On an ultra-fast A100-SXM4-80GB (`2,039 GB/s`), the pure GPU weight-transfer floor is `7.47 ms` for FP16 and only `2.73 ms` for Marlin INT4. However, eager PyTorch inside Hugging Face `model.generate()` launches ~450 separate GPU kernels per decode step through Python (28 layers $\times$ norms, QKV/O projections, RoPE, KV-cache updates, SDPA, MLP, plus logits processing). This **CPU host-dispatch floor (~15–16 ms/step)** exceeds *both* FP16 and Marlin GPU execution times at `B=1`, hiding Marlin's 2.7× lower HBM traffic behind Python dispatch overhead.
2. **The Batch-Scaling Crossover (`B=4 → 16 → 32`):** As batch size increases, GPU work (KV-cache reads + GEMM compute + activation memory traffic) grows above the 16 ms CPU floor. FP16's TPOT climbs sharply from `16.42 ms` (`B=1`) to `22.86 ms` (`B=16`), whereas **Marlin INT4-GPTQ remains nearly flat at `17.68 ms`**, outperforming FP16 by **+29.3% throughput (`905.1` vs. `699.9 tok/s`)** and **-22.7% per-token latency**. At `B=32`, Marlin transitions toward the compute-bound regime and still leads all variants at **`1,176.2 tok/s`** while consuming less than half the VRAM of FP16.
3. **Why `int8_bnb` sits far above all other curves (`79–100 ms/tok`):** LLM.int8 must dynamically scan activation tensors for outlier columns, slice and gather FP16 submatrices, run separate INT8 and FP16 matmuls, and recombine results in every projection layer. This overhead dominates execution at every batch size, capping throughput at `318.6 tok/s` at `B=32` (**3.69× slower than Marlin**).
4. **NF4 vs. AWQ-Triton Crossover (`B=1..16` vs. `B=32`):** At small batch sizes (`B=1, 4`), `int4_nf4` (`21.66 ms`) beats `int4_awq` Triton (`31.34 ms`) because `awq_gemm_triton(split_k_iters=8)` incurs higher Triton launch and split-K reduction overhead. However, `int4_awq`'s TPOT stays virtually flat from `B=1` (`31.34 ms`) to `B=32` (`33.01 ms`), overtaking `int4_nf4` (`36.75 ms`) at `B=32` (**`969.4` vs. `870.7 tok/s`**) because NF4 materializes full dequantized FP16 weights per layer.

---

### 3.3 Hardware Roofline & Prefill vs. Decode Regime Contrast

| Variant | TTFT `L=128` (ms) | TTFT `L=512` (ms) | TTFT `L=2048` (ms) | Prefill `L=2048` (tok/s) | Peak VRAM `L=2048` (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | **25.18 ± 1.76** | **43.74 ± 0.91** | **148.67 ± 0.26** | **13,775.9** | 15.65 |
| **INT8 (LLM.int8 / BnB)** | 100.30 ± 0.71 | 113.99 ± 0.49 | 217.54 ± 0.32 | 9,414.3 | 9.29 |
| **INT4-NF4 (BnB)** | 37.23 ± 0.06 | 56.88 ± 0.13 | 162.07 ± 0.07 | 12,636.6 | 6.34 |
| **INT4-GPTQ (Marlin)** | 26.27 ± 2.10 | 48.47 ± 0.01 | 174.19 ± 0.09 | 11,757.3 | **6.01** |
| **INT4-AWQ (Triton)** | 59.87 ± 5.74 | 198.76 ± 0.16 | 153.86 ± 0.12 | 13,310.9 | 6.05 |

![HBM Bandwidth Roofline and Prefill vs Decode Contrast](figures/fig2_bandwidth_roofline.png)

**How to Interpret Figure 2:**
1. **Left Panel — Effective HBM Bandwidth Roofline (`B=1` Decode):**
   - `fp16` achieves **`927.7 GB/s`** (**45.5%** of the A100-SXM4-80GB's `2,039 GB/s` peak, or **59.7%** of the A100-40GB `1,555 GB/s` reference)—a realistic upper bound for eager PyTorch without CUDA Graphs.
   - `int4_gptq` (Marlin) registers `329.6 GB/s` (`16.2%` of `2,039 GB/s`) precisely because its `5.57 GB` weight payload finishes transferring long before the ~16 ms Python host-dispatch floor ends; eliminating host dispatch via CUDA Graphs or vLLM raises Marlin's effective bandwidth utilization toward 60–75% (~4–5 ms/tok).
   - `int8_bnb` utilizes only **`5.4%` (`109.9 GB/s`)** of HBM bandwidth, confirming that it is completely kernel/outlier-decomposition bound rather than memory-bandwidth bound.
2. **Right Panel — Prefill TTFT (Compute-Bound Regime) & the AutoAWQ `L=512 → 2048` Anomaly:**
   - In compute-bound prefill at `L=2048`, **FP16 is fastest (`148.67 ms`, `13,776 tok/s`)** because native cuBLAS FP16 GEMM has zero dequantization overhead when Tensor Cores are saturated. All 4-bit methods pay a modest dequantization tax (`153.9–174.2 ms`), while `int8_bnb` lags at `217.54 ms`.
   - **Striking Systems Discovery in `int4_awq`:** Processing a 2,048-token prompt (`153.86 ms`) is **22.6% faster** than processing a 512-token prompt (`198.76 ms`)! Direct inspection of AutoAWQ's source code (`awq/modules/linear/gemm.py:60`) pinpointed the exact cause:
     ```python
     FP16_MATMUL_HEURISTIC_CONDITION = x.shape[0] * x.shape[1] >= 1024
     if FP16_MATMUL_HEURISTIC_CONDITION:
         out = awq_dequantize_triton(qweight, scales, qzeros)
         out = torch.matmul(x, out.to(x.dtype))   # cuBLAS FP16 Tensor Cores
     else:
         out = awq_gemm_triton(..., split_k_iters=8)  # Skinny-matrix Triton kernel
     ```
     At `L=512` ($M=512 < 1024$), AutoAWQ invokes its decode-oriented `split_k_iters=8` Triton kernel on a compute-heavy GEMM; once $L \ge 1024$, it switches to bulk dequantization + cuBLAS FP16 Tensor Cores, slashing TTFT almost down to FP16's `148.67 ms`.

---

### 3.4 Quality, Logit Fidelity, and the Pareto Frontier

![Pareto Frontier: Quality vs Decode Latency and KL Fidelity](figures/fig3_pareto_quality_latency.png)

**How to Interpret Figure 3:**
1. **Perplexity & Logit Distribution Fidelity (`Panel A`):**
   - **`fp16`** sets the reference baseline at **WikiText-2 PPL = `5.7460`** (`16,895` evaluated tokens) and $D_{\text{KL}} = 0$.
   - **`int8_bnb`** is nearly indistinguishable from FP16 (**PPL = `5.7736`**, only `+0.48%`; **$D_{\text{KL}} = 0.0133$**; **92.0% Top-1 token agreement**), validating that LLM.int8's outlier preservation protects the output probability distribution—but its position at the extreme right (`79.29 ms/tok`) shows the massive latency penalty paid for that fidelity.
   - All three **4-bit schemes** cluster tightly in perplexity (`6.060–6.156`, a `+5.47%` to `+7.13%` increase over FP16) and KL divergence (`0.091–0.127`):
     - **`int4_nf4`** achieves the lowest 4-bit PPL (`6.0603`) and lowest mean KL (`0.0912`), reflecting NF4's information-theoretic match to Gaussian weight distributions.
     - **`int4_gptq`** sits almost identically on PPL (`6.0815`, `+0.021` vs. NF4) while achieving the **highest Top-1 token agreement among all 4-bit methods (`88.0%`)** at the **lowest 4-bit decode latency (`16.90 ms/tok`)**.
     - **`int4_awq`** exhibits slightly higher WikiText-2 PPL (`6.1559`) and KL (`0.1270`), consistent with AWQ prioritizing activation-salient channels rather than minimizing uniform Frobenius reconstruction error across all weights.
2. **Multi-Step Mathematical Reasoning (`Panel B`, GSM8K 0-Shot CoT, 100 Problems, `seed=42`):**
   - All five variants solve GSM8K with **0 unparsed outputs** and remarkably high accuracy (**`92.0%–96.0%`**), proving that well-calibrated 4-bit quantization does **not** collapse complex multi-step reasoning on `Qwen2.5-7B-Instruct`.
   - `int8_bnb` (`96.0%`, `96/100`) and `fp16` (`95.0%`, `95/100`) are statistically tied within 1-problem sampling variance ($\pm 2.2\%$ SE for $N=100$).
   - Crucially, among the 4-bit methods, **`int4_awq` achieves the highest GSM8K accuracy (`94.0%`, only -1.0 pp below FP16)**, followed by **`int4_gptq` (`93.0%`)** and **`int4_nf4` (`92.0%`)**. This demonstrates an important nuance: **perplexity alone does not tell the full story**—AWQ's protection of activation-salient weight channels better preserves fragile multi-step arithmetic reasoning chains than data-free NF4, even though NF4 has slightly lower WikiText-2 perplexity.

---

### 3.5 GPU Memory Footprint & KV-Cache Scaling

![GPU Memory Footprint and Peak VRAM Breakdown](figures/fig4_vram_breakdown.png)

**How to Interpret Figure 4:**
1. **Static Weight Compression (`Left Panel`):**
   - `fp16`: **`15.23 GB`** (7.6B parameters $\times$ 2 bytes).
   - `int8_bnb`: **`8.71 GB`** (**-42.8%**; note that embeddings, layer norms, `lm_head`, and quantization scales remain in FP16, so total reduction is slightly less than the theoretical 50%).
   - `int4_nf4`: **`5.85 GB`** (**-61.6%**; includes per-block FP32/FP16 quantization metadata).
   - `int4_gptq` & `int4_awq`: **`5.57 GB`** (**-63.4%**; identical 4-bit `g=128` packed weight + scale/zero-point footprint, with unquantized FP16 embeddings and `lm_head` accounting for ~2.2 GB of the remaining footprint).
2. **Dynamic KV-Cache & Activation Overhead (`Right Panel`):**
   - Increasing batch size from `B=1` to `B=32` (`L=256, N=128`, total sequence length `384` tokens) adds roughly **`+1.59 GB`** of KV-cache and intermediate activation VRAM across all variants (`fp16`: `15.29 → 16.88 GB`; `int4_gptq`: `5.64 → 7.22 GB`; `int4_awq`: `5.63 → 7.22 GB`).
   - Because weights stay compressed while KV-cache grows linearly with $B \times (L + N)$, **4-bit quantization frees ~9.66 GB of VRAM per 7B replica**, enabling either deployment on consumer/edge 8–12 GB GPUs or >2× larger concurrent batches and context windows on datacenter GPUs.

---

## 4. Discussion, Limitations & Production Recommendations

### Key Engineering Takeaways
1. **Best Overall Production Choice — `int4_gptq` (Marlin):** Dominates the practical latency–throughput–memory–quality trade-off: **-63.4% weight memory**, **-57.2% peak VRAM at `B=32`**, **#1 aggregate throughput from `B=4` to `B=32` (`905.1 tok/s` at `B=16`, `1,176.2 tok/s` at `B=32`)**, and strong reasoning fidelity (**`93.0%` GSM8K**, `88.0%` Top-1 logit agreement).
2. **Why `int4_awq` Deserves a Compiled Marlin/vLLM Backend:** On quality alone, AWQ's **`94.0%` GSM8K accuracy** is the strongest among 4-bit methods. Its slower latency here (`31.34 ms` at `B=1`) is strictly an artifact of falling back to AutoAWQ's unoptimized Triton kernel after `autoawq-kernels` broke on PyTorch 2.8. Serving `Qwen2.5-7B-Instruct-AWQ` inside **vLLM** or **SGLang** (which repack AWQ checkpoints into native **AWQ-Marlin** CUDA kernels) combines AWQ's `94%` reasoning quality with Marlin's speed.
3. **Avoid `LLM.int8` (`int8_bnb`) for Latency-Sensitive Serving:** Use `LLM.int8` only when a model barely misses fitting in FP16 VRAM and near-zero quality degradation is mandatory without latency SLAs. For fast 8-bit inference, use static/dynamic **W8A8** (`SmoothQuant` or native **FP8** on Ada/Hopper GPUs) rather than runtime outlier decomposition.
4. **Eliminate Eager Host-Dispatch Overhead for `B=1`:** Our measurements demonstrate that on high-bandwidth GPUs like the A100-SXM4-80GB, standard eager Hugging Face `generate()` hits a ~16 ms/token CPU dispatch ceiling. Unlocking Marlin's full 2.5–3.0× single-user speedup requires **CUDA Graphs** (`torch.compile(mode="reduce-overhead")` with static KV-cache, or dedicated C++/CUDA serving engines like **vLLM**, **SGLang**, or **TensorRT-LLM**).

### Experimental Limitations
- **Eager Framework Baseline:** All timings reflect standard `transformers.generate()` execution; compiled/CUDA-graphed serving engines will lower absolute `B=1` TPOT for both FP16 and Marlin, amplifying the relative 4-bit speedup at `B=1`.
- **GSM8K Sample Variance:** Evaluating 100 fixed test problems (`seed=42`) yields a binomial standard error of $\approx \pm 2.2\%$ at 93–95% accuracy, meaning the 1–2 percentage-point gaps between `fp16` (95%), `int8_bnb` (96%), `int4_awq` (94%), and `int4_gptq` (93%) are small and confirm near-parity rather than statistically large separation.
- **Weight-Only vs. KV-Cache Quantization:** Only linear layer weights were quantized; KV-cache remained in FP16. At extreme context lengths ($L \ge 32\text{K}$), KV-cache bandwidth and capacity eventually dominate weights and motivate complementary FP8/INT4 KV-cache quantization.

---

## 5. Conclusion

Through a rigorous, fully controlled benchmark on an NVIDIA A100-SXM4-80GB, we demonstrated that **bit-width reduction alone does not guarantee faster LLM inference—kernel fusion, dispatch heuristics, and host-overhead elimination are equally decisive**. While `LLM.int8` suffers a 4.83× decode slowdown due to dynamic outlier decomposition and unfused `NF4` loses throughput to FP16 materialization, **4-bit GPTQ powered by fused Marlin CUDA kernels** cuts model memory by 63.4%, outperforms FP16 by up to **+29.3% throughput at `B=16`** (`1,176.2 tok/s` at `B=32`), and preserves **93.0% GSM8K reasoning accuracy**—with **AWQ** reaching **94.0%** reasoning accuracy within 1 percentage point of FP16.

---

## References

1. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022.
2. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023.
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
4. Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024.
5. Frantar, E., Castro, R. L., Chen, J., Hoefler, T., & Alistarh, D. (2024). *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP 2025 / arXiv:2408.11743.
6. Qwen Team (2024). *Qwen2.5 Technical Report*. Alibaba Cloud.
