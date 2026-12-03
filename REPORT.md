# Empirical Analysis of Post-Training Weight Quantization in Large Language Models: Decode Latency, Hardware Efficiency, and Generation Quality

**Author:** Rodrigo Orea Izquierdo  
**Model Family:** `Qwen/Qwen2.5-7B-Instruct` (FP16, INT8-LLM.int8, INT4-NF4, INT4-GPTQ, INT4-AWQ)  
**Hardware Platform:** NVIDIA A100-SXM4-80GB (80 GB HBM2e)  
**Course:** Deep Learning — Final Project Report

---

## Abstract

Running Large Language Models (LLMs) efficiently is largely limited by GPU memory bandwidth rather than raw compute speed, because generating each new token requires reading the entire model from memory. Post-training weight quantization addresses this bottleneck by compressing 16-bit model weights into compact 8-bit or 4-bit formats, reducing both memory footprint and data movement. In this project, we systematically evaluate five precision formats on `Qwen/Qwen2.5-7B-Instruct` using an NVIDIA A100 GPU, comparing prompt processing latency, token generation speed across batch sizes, memory usage, and downstream generation quality. Our results show that reducing bit-width alone does not automatically guarantee faster inference: real-world performance depends heavily on how the underlying GPU kernels handle dequantization and how batch size amortizes execution overhead. Overall, 4-bit quantization cuts model weight memory by nearly two-thirds while preserving strong language and mathematical reasoning quality, with GPTQ powered by fused Marlin kernels offering the best practical trade-off between memory savings, throughput, and accuracy.

---

## 1. Introduction: What Is Quantization in Deep Learning?

### 1.1 The Memory Wall in Autoregressive LLM Inference
A modern Transformer language model operates in two very different computational phases:

1. **Prefill (Prompt Processing):** When a user submits a prompt, the model processes all input tokens in parallel through large matrix multiplications. Because each model weight loaded from GPU memory is reused across every token in the prompt, the GPU spends most of its time doing useful arithmetic. Prefill is therefore **compute-bound**.
2. **Decode (Token Generation):** Once the prompt has been read, the model generates the answer one token at a time. At a batch size of one, every linear layer must load its full weight matrix from High Bandwidth Memory (HBM) just to process a single token vector. As a result, the GPU's arithmetic units sit mostly idle waiting for weights to arrive from memory, making single-user decode strictly **memory-bandwidth-bound**.

Under the **Roofline model**, the theoretical minimum time required to generate one token at batch size one is simply the time needed to read all model weights from GPU memory:

$$\text{TPOT}_{\min} \approx \frac{\text{Model Weight Size (bytes)}}{\text{Peak HBM Bandwidth (bytes/s)}}$$

This simple relationship explains why quantization is so attractive: if we shrink a model's weights from 16 bits to 4 bits, we cut both its memory footprint and the volume of data moved from HBM per generated token, freeing memory for larger batches and longer contexts while raising the theoretical speed ceiling.

### 1.2 How Weight Quantization Works
**Weight quantization** maps high-precision floating-point weights $W \in \mathbb{R}$ (normally stored in 16-bit floating point) onto a smaller grid of $b$-bit integers, typically 8-bit or 4-bit. In **uniform affine quantization**, a group of weights is compressed using a positive scaling factor $s$ and an integer zero-point $z$, and later approximated back to floating point during inference:

$$W_q = \text{clamp}\!\left(\text{round}\!\left(\frac{W}{s}\right) + z,\; 0,\; 2^b - 1\right), \qquad \widehat{W} = s \cdot (W_q - z)$$

Because a few extreme weight values can distort the quantization range of an entire layer, modern 4-bit methods apply **group-wise quantization**, assigning an independent scale and zero-point to each small block of consecutive weights (such as 128 weights per group).

### 1.3 Quantization Methods Evaluated
To understand how different compression strategies behave in practice, we compare five formats on the same base model (`Qwen/Qwen2.5-7B-Instruct`):

| Variant | Checkpoint | Core Idea | Active GPU Kernel |
| :--- | :--- | :--- | :--- |
| **`fp16`** | `Qwen2.5-7B-Instruct` | Uncompressed 16-bit floating-point baseline | PyTorch / cuBLAS `nn.Linear` |
| **`int8_bnb`** | `Qwen2.5-7B-Instruct` | **LLM.int8:** 8-bit weights with dynamic FP16 handling for activation outliers | bitsandbytes `Linear8bitLt` |
| **`int4_nf4`** | `Qwen2.5-7B-Instruct` | **NormalFloat4:** data-free 4-bit grid tailored to bell-shaped weight distributions | bitsandbytes `Linear4bit` |
| **`int4_gptq`** | `Qwen2.5-7B-Instruct-GPTQ-Int4` | **GPTQ:** calibrated second-order error compensation across weight blocks | GPTQModel **Marlin** fused CUDA |
| **`int4_awq`** | `Qwen2.5-7B-Instruct-AWQ` | **AWQ:** activation-aware scaling that protects the most influential weight channels | AutoAWQ **Triton** fused kernel |

- **FP16 (`fp16`)** serves as our uncompressed baseline for both speed and output quality.
- **LLM.int8 (`int8_bnb`)** stores most weights in 8 bits, but detects unusually large activation channels ("outliers") on the fly and computes them separately in 16-bit precision so accuracy barely drops.
- **NormalFloat4 (`int4_nf4`)** uses 16 non-uniform quantization levels spaced according to a standard normal distribution, matching the natural bell-curve shape of pretrained neural network weights without needing calibration data.
- **GPTQ (`int4_gptq`)** uses a small calibration set and second-order curvature information (the inverse Hessian) to adjust nearby unquantized weights as each column is rounded, reducing cumulative layer error. We run it with **Marlin**, a specialized CUDA kernel built for NVIDIA Ampere GPUs.
- **AWQ (`int4_awq`)** identifies the small fraction of weight channels linked to the largest input activations and scales them up before quantization, protecting critical features while keeping a uniform 4-bit format. We run it using AutoAWQ's native **Triton** kernel.

### 1.4 Why Kernel Fusion Matters
Compressing weights only makes generation faster if the GPU avoids writing decompressed 16-bit weights back into main memory. An *unfused* implementation reads 4-bit weights from HBM, expands them to 16-bit in HBM, and reads them a second time to multiply—often creating *more* memory traffic than plain FP16. A **fused kernel** (such as Marlin) unpacks the 4-bit weights directly inside fast on-chip registers and immediately feeds the Tensor Cores in a single memory pass.

---

## 2. Experimental Methodology & Controlled Setup

### 2.1 Hardware and Software Environment
All experiments were executed on a dedicated **NVIDIA A100-SXM4-80GB** GPU (80 GB HBM2e, 2,039 GB/s theoretical peak bandwidth; we also report utilization against the 1,555 GB/s A100-40GB reference for broader comparison). To keep the comparison completely fair across all five methods, every variant shared the same PyTorch 2.8 / CUDA 12.9 runtime, identical scaled dot-product attention (`sdpa`), deterministic greedy decoding (`do_sample=False`), and neutral repetition penalty (`1.0`).

For the two calibrated 4-bit backends, we used official precompiled packages rather than slow, fragile source compilations: **GPTQModel** ran its native prebuilt **Marlin** CUDA kernel, while **AutoAWQ** ran its built-in **Triton** kernel (because the legacy `autoawq-kernels` binary extension is incompatible with PyTorch 2.8's C++ ABI).

### 2.2 Latency, Memory, and Roofline Measurements (`src/bench_latency.py`)
Every timing run synchronized the GPU strictly before and after execution, using three warm-up passes followed by five timed passes to report both means and standard deviations. Between variants, a dedicated cleanup routine released the model, emptied the CUDA cache, and verified that residual GPU memory fell below 1 GB (consistently under 10 MB).

- **Prefill Latency (TTFT):** Time to generate the very first output token for single prompts of short, medium, and long length (128, 512, and 2,048 tokens).
- **Pure Decode Scaling (TPOT & Throughput):** Time per output token and total tokens generated per second across batch sizes 1, 4, 16, and 32, forcing an exact output length of 128 tokens from a 256-token prompt. Subtracting the one-token prefill time isolates the 127 pure decode steps:

$$\text{TPOT (ms/token)} = \frac{T_{\text{total},128} - T_{\text{prefill},1}}{127} \times 1000, \qquad \text{Throughput (tokens/s)} = \frac{B \times 127}{T_{\text{total},128} - T_{\text{prefill},1}}$$

- **Memory Footprint & Effective Bandwidth:** Static GPU weight memory, peak allocated VRAM per batch size, and effective HBM bandwidth achieved at batch size one ($\text{Static Weight Size} / \text{TPOT}$).

### 2.3 Generation Quality & Fidelity Measurements (`src/eval_quality.py`)
To verify whether compression harms language fluency or reasoning ability, all five models were tested deterministically on three complementary benchmarks:

1. **WikiText-2 Perplexity:** Measures next-token prediction quality on standard English text using a sliding window across 32 evaluation blocks. Lower perplexity indicates stronger language modeling.
2. **Next-Token Logit Fidelity (KL-Divergence):** Measures how closely each quantized model's output probability distribution matches the original FP16 model across 50 diverse prompts (covering technical topics, coding, mathematics, reasoning, and two cross-lingual Spanish prompts):

$$D_{\text{KL}}(P_{\text{FP16}} \parallel P_{\text{quant}}) = \sum_{v \in \mathcal{V}} P_{\text{FP16}}(v) \log \frac{P_{\text{FP16}}(v)}{P_{\text{quant}}(v)}$$

We also record how often the quantized model picks the exact same top-1 next token as FP16.
3. **Mathematical Reasoning (GSM8K):** Evaluates 100 grade-school math word problems (`seed=42`) using zero-shot Chain-of-Thought prompting. A multi-pattern parser extracts the final numerical answer cleanly, achieving zero unparsed responses across all 500 evaluated generations.

---

## 3. Experimental Results & Interpretation

### 3.1 Master Overview
Table 1 summarizes every major metric measured across the five model variants, bringing together memory footprint, decode speed, hardware bandwidth efficiency, and generation quality in one view.

| Variant | Static Weights (GB) | Peak VRAM `B=32` (GB) | TPOT `B=1` (ms/tok) | Thru `B=1` (tok/s) | Thru `B=16` (tok/s) | Thru `B=32` (tok/s) | Eff. BW `B=1` (GB/s) | % HBM 2039 / 1555 | WikiText-2 PPL | Mean $D_{\text{KL}}$ | Top-1 Agree | GSM8K Acc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | 15.23 | 16.88 | **16.42 ± 0.10** | **60.9** | 699.9 | 1136.4 | **927.7** | 45.5% / 59.7% | **5.7460** | 0.0000 | 100.0% | 95.0% |
| **INT8 (LLM.int8)** | 8.71 | 10.71 | 79.29 ± 0.50 | 12.6 | 163.9 | 318.6 | 109.9 | 5.4% / 7.1% | 5.7736 | **0.0133** | **92.0%** | **96.0%** |
| **INT4-NF4 (BnB)** | 5.85 | 7.51 | 21.66 ± 0.23 | 46.2 | 526.8 | 870.7 | 270.2 | 13.2% / 17.4% | 6.0603 | 0.0912 | 82.0% | 92.0% |
| **INT4-GPTQ (Marlin)** | **5.57** | **7.22** | 16.90 ± 0.21 | 59.2 | **905.1** | **1176.2** | 329.6 | 16.2% / 21.2% | 6.0815 | 0.1178 | 88.0% | 93.0% |
| **INT4-AWQ (Triton)** | **5.57** | **7.22** | 31.34 ± 0.18 | 31.9 | 517.7 | 969.4 | 177.8 | 8.7% / 11.4% | 6.1559 | 0.1270 | 86.0% | 94.0% |

---

### 3.2 Decode Latency and Throughput Scaling

| Variant | `B=1` TPOT (ms) | `B=1` (tok/s) | `B=4` TPOT (ms) | `B=4` (tok/s) | `B=16` TPOT (ms) | `B=16` (tok/s) | `B=32` TPOT (ms) | `B=32` (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | **16.42 ± 0.10** | **60.9** | 17.51 ± 0.00 | 228.4 | 22.86 ± 0.01 | 699.9 | 28.16 ± 0.01 | 1136.4 |
| **INT8 (LLM.int8)** | 79.29 ± 0.50 | 12.6 | 88.95 ± 0.30 | 45.0 | 97.61 ± 0.25 | 163.9 | 100.45 ± 0.13 | 318.6 |
| **INT4-NF4 (BnB)** | 21.66 ± 0.23 | 46.2 | 25.42 ± 0.19 | 157.3 | 30.37 ± 0.01 | 526.8 | 36.75 ± 0.03 | 870.7 |
| **INT4-GPTQ (Marlin)** | 16.90 ± 0.21 | 59.2 | **16.99 ± 0.20** | **235.5** | **17.68 ± 0.02** | **905.1** | **27.21 ± 0.01** | **1176.2** |
| **INT4-AWQ (Triton)** | 31.34 ± 0.18 | 31.9 | 31.35 ± 0.14 | 127.6 | 30.91 ± 0.14 | 517.7 | 33.01 ± 0.02 | 969.4 |

![Decode Scaling: TPOT and Throughput vs Batch Size](figures/fig1_decode_scaling.png)

**How to Read Figure 1:**
- **Why FP16 and Marlin tie at a batch size of one:** One might expect a 4-bit model to be immediately faster than FP16 for a single user. On a high-bandwidth A100 GPU, however, reading either model from memory takes less time than Python needs to launch hundreds of individual PyTorch operations per token. That CPU launch overhead creates a flat latency floor that hides Marlin's memory advantage at batch size one.
- **Why Marlin pulls ahead as batch size grows:** Once multiple requests are batched together, the GPU does enough work to rise above that Python launch floor. FP16 latency climbs noticeably as memory and compute pressure build, whereas Marlin stays nearly flat through moderate batch sizes and clearly overtakes FP16 in both speed and total throughput, reaching the highest generation rate in the study at batch size 32 while using less than half the VRAM.
- **Why LLM.int8 is dramatically slower everywhere:** Separating outlier activations into a parallel 16-bit calculation and recombining the results at every layer adds massive runtime overhead. As Figure 1 shows, LLM.int8 sits far above every other latency curve—almost five times slower than FP16 for a single user—confirming that it is a memory-saving technique rather than a speed optimization.
- **How NF4 and AWQ-Triton trade places:** At small batch sizes, NF4 is faster than AWQ because AutoAWQ's Triton kernel carries a higher fixed launch cost. As the batch grows toward 32, however, AWQ amortizes that fixed cost and overtakes NF4, whose unfused dequantization overhead grows more quickly with batch size.

---

### 3.3 Hardware Roofline and Prefill vs. Decode Behavior

| Variant | TTFT `L=128` (ms) | TTFT `L=512` (ms) | TTFT `L=2048` (ms) | Prefill `L=2048` (tok/s) | Peak VRAM `L=2048` (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | **25.18 ± 1.76** | **43.74 ± 0.91** | **148.67 ± 0.26** | **13,775.9** | 15.65 |
| **INT8 (LLM.int8)** | 100.30 ± 0.71 | 113.99 ± 0.49 | 217.54 ± 0.32 | 9,414.3 | 9.29 |
| **INT4-NF4 (BnB)** | 37.23 ± 0.06 | 56.88 ± 0.13 | 162.07 ± 0.07 | 12,636.6 | 6.34 |
| **INT4-GPTQ (Marlin)** | 26.27 ± 2.10 | 48.47 ± 0.01 | 174.19 ± 0.09 | 11,757.3 | **6.01** |
| **INT4-AWQ (Triton)** | 59.87 ± 5.74 | 198.76 ± 0.16 | 153.86 ± 0.12 | 13,310.9 | 6.05 |

![HBM Bandwidth Roofline and Prefill vs Decode Contrast](figures/fig2_bandwidth_roofline.png)

**How to Read Figure 2:**
- **Effective Memory Bandwidth (Left Panel):** The baseline FP16 model reaches nearly half of the A100-80GB's theoretical HBM ceiling during single-user decoding—a typical upper bound for eager PyTorch without CUDA Graphs. Marlin achieves a lower apparent bandwidth number at batch size one only because its much smaller 4-bit weights finish loading well before the Python launch floor ends. By contrast, LLM.int8 uses barely one-twentieth of available memory bandwidth, proving its bottleneck is computation and data routing rather than memory speed.
- **Prompt Processing Latency (Right Panel):** For long prompts, where the GPU is compute-bound rather than memory-bound, uncompressed FP16 is the fastest option because native Tensor Core matrix multiplication pays zero dequantization cost. Every quantized format adds a modest unpacking overhead, while LLM.int8 remains the slowest overall.
- **An Unexpected Behavior in AutoAWQ:** Looking at the purple curve in Figure 2, AutoAWQ paradoxically processes a 2,048-token prompt *faster* than a 512-token prompt. Inspecting AutoAWQ's source code (`awq/modules/linear/gemm.py`, line 60) revealed the exact reason:

```python
FP16_MATMUL_HEURISTIC_CONDITION = x.shape[0] * x.shape[1] >= 1024
if FP16_MATMUL_HEURISTIC_CONDITION:
    out = awq_dequantize_triton(qweight, scales, qzeros)
    out = torch.matmul(x, out.to(x.dtype))         # cuBLAS FP16 Tensor Cores
else:
    out = awq_gemm_triton(..., split_k_iters=8)    # Decode-oriented Triton kernel
```

Below 1,024 tokens, AutoAWQ routes medium prompts through a Triton kernel designed for thin single-token decoding, which performs poorly on wide prompt matrices. Once the prompt crosses 1,024 tokens, AutoAWQ switches to full dequantization followed by cuBLAS FP16 multiplication, immediately restoring near-FP16 prefill speed.

---

### 3.4 Generation Quality, Logit Fidelity, and the Pareto Frontier

![Pareto Frontier: Quality vs Decode Latency and KL Fidelity](figures/fig3_pareto_quality_latency.png)

**How to Read Figure 3:**
- **Language Modeling & Probability Fidelity (Left Panel):** Ideal models sit toward the bottom-left corner (fast generation and low perplexity). LLM.int8 preserves FP16's output distribution almost identically—confirming that its outlier strategy works as intended—but its position far to the right illustrates its severe latency penalty. All three 4-bit methods form a tight cluster with only a small, well-contained rise in perplexity and modest KL divergence. Among them, NF4 achieves the lowest perplexity and KL drift, while GPTQ-Marlin matches its language quality closely with the highest top-1 token agreement and fastest 4-bit latency.
- **Multi-Step Mathematical Reasoning (Right Panel):** Ideal models sit toward the top-left corner (fast generation and high accuracy). Contrary to the common fear that 4-bit quantization ruins complex reasoning, all five variants perform strongly on GSM8K, with every 4-bit model staying within just a few percentage points of FP16. Notably, **AWQ achieves the highest reasoning accuracy among the 4-bit methods** even though its WikiText-2 perplexity is slightly higher than NF4's. This highlights an important lesson: perplexity alone does not capture every aspect of model quality, and protecting activation-salient weight channels helps preserve delicate step-by-step arithmetic.

---

### 3.5 GPU Memory Footprint and KV-Cache Scaling

![GPU Memory Footprint and Peak VRAM Breakdown](figures/fig4_vram_breakdown.png)

**How to Read Figure 4:**
- **Weight Compression (Left Panel):** Moving from FP16 to 4-bit GPTQ or AWQ reduces static model weight memory by nearly two-thirds (Table 1). The savings are slightly below the naive 75% theoretical ratio because token embeddings, normalization layers, the output vocabulary head, and per-group quantization scales stay in 16-bit precision.
- **Batch Scaling and KV-Cache Growth (Right Panel):** As batch size increases from 1 to 32, peak VRAM grows smoothly across all five variants by roughly the same amount due to the shared 16-bit KV-cache and intermediate activations. Because the base weights remain small, 4-bit quantization frees nearly 10 GB of GPU memory per model replica—enough either to fit a 7B model comfortably on consumer GPUs or to serve more than twice as many concurrent requests on datacenter hardware.

---

## 4. Practical Recommendations & Limitations

### Recommendations for Deployment
1. **Best Overall Choice for Production (`int4_gptq` with Marlin):** Offers the strongest all-around balance—cutting weight memory by nearly two-thirds, delivering the highest throughput across batched workloads, and retaining strong language and mathematical reasoning accuracy.
2. **Pairing AWQ Quality with Compiled Serving Engines:** Because AWQ preserved the highest 4-bit reasoning accuracy in our evaluation, its slower latency here reflects only our fallback to AutoAWQ's Triton kernel under PyTorch 2.8. Serving the same AWQ checkpoint inside dedicated inference engines such as **vLLM** or **SGLang** (which execute AWQ weights using native Marlin CUDA kernels) combines AWQ's reasoning accuracy with Marlin's speed.
3. **Eliminating Single-User Dispatch Overhead:** To unlock full 4-bit speedups even for a single user on high-bandwidth GPUs, production systems should eliminate Python kernel-launch overhead using **CUDA Graphs** (`torch.compile` with a static KV-cache) or C++/CUDA serving runtimes.
4. **When to Avoid LLM.int8:** Avoid `int8_bnb` whenever response speed matters. If near-lossless 8-bit inference is required with low latency, hardware-friendly static/dynamic W8A8 methods (such as SmoothQuant or native FP8 on newer GPU architectures) are far better suited than runtime outlier splitting.

### Limitations
- **Eager Execution Baseline:** Latency was measured in standard Hugging Face eager mode to ensure an identical software path across all five libraries; compiled serving engines would lower single-user latency and widen Marlin's advantage at batch size one.
- **Sample Size on Reasoning:** On a 100-question GSM8K sample, small one-to-two question differences sit within normal statistical sampling noise, so the takeaway is that 4-bit GPTQ and AWQ remain essentially competitive with FP16 rather than strictly ranked by a single problem.
- **Weight-Only Quantization:** Only model weights were compressed while the KV-cache stayed in FP16. For very long contexts, KV-cache memory eventually dominates weights and motivates complementary KV-cache quantization.

---

## 5. Conclusion

This study demonstrates that **compressing an LLM to fewer bits is only half the story—how those compressed weights are executed on the GPU matters just as much**. On an NVIDIA A100 GPU, naive runtime outlier decomposition (`LLM.int8`) preserves accuracy at an unacceptable latency cost, and unfused 4-bit kernels (`NF4`) leave substantial throughput on the table. In contrast, **4-bit post-training quantization paired with fused CUDA kernels (`GPTQ + Marlin`)** shrinks weight memory by nearly two-thirds, surpasses full FP16 throughput across batched inference, and preserves strong fluency and mathematical reasoning—while **AWQ** demonstrates that activation-aware scaling can keep 4-bit reasoning accuracy remarkably close to full half-precision.

---

## References

1. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022.
2. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023.
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
4. Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024.
5. Frantar, E., Castro, R. L., Chen, J., Hoefler, T., & Alistarh, D. (2024). *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. ACM SIGPLAN PPoPP 2025 / arXiv:2408.11743.
6. Qwen Team (2024). *Qwen2.5 Technical Report*. Alibaba Cloud.
