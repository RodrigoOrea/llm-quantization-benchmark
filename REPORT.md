# Does Weight Quantization Really Accelerate LLMs? An Empirical Study of Speed, Memory, and Quality

**Author:** Rodrigo Orea Izquierdo  
**Model:** `Qwen/Qwen2.5-7B-Instruct` · **Hardware:** NVIDIA A100-SXM4-80GB  
**Course:** Deep Learning — Final Project Report

---

## Abstract

Serving Large Language Models (LLMs) is primarily limited by GPU memory bandwidth rather than compute power, because generating each token requires reading the entire model from memory. Post-training weight quantization promises to break this bottleneck by compressing 16-bit weights down to 8 or 4 bits. This project investigates a straightforward question: **does compressing a 7-billion-parameter LLM actually make it faster and cheaper to run in practice, and how much generation quality do we lose in return?** Evaluating five quantization formats on `Qwen/Qwen2.5-7B-Instruct` using an NVIDIA A100 GPU, we find that fewer bits do not automatically mean faster inference—execution speed depends just as heavily on whether the GPU kernel fuses dequantization on-chip and how requests are batched. In practice, 4-bit quantization cuts model weight memory by nearly two-thirds while preserving strong fluency and mathematical reasoning, with GPTQ powered by fused Marlin kernels delivering the best overall balance of memory savings, throughput, and accuracy.

---

## 1. Introduction: What Is Quantization in Deep Learning?

### 1.1 The Memory Wall in Autoregressive LLM Inference
A modern Transformer language model operates in two very different computational phases:

1. **Prefill (Prompt Processing):** When a user submits a prompt, the model processes all input tokens in parallel through large matrix multiplications. Because each weight loaded from GPU memory is reused across every token in the prompt, the GPU spends most of its time performing useful arithmetic. Prefill is therefore **compute-bound**.
2. **Decode (Token Generation):** Once the prompt has been read, the model generates its response one token at a time. At a batch size of one, every linear layer must load its full weight matrix from High Bandwidth Memory (HBM) just to process a single token vector. The GPU's arithmetic units sit mostly idle waiting for weights to arrive from memory, making single-user decoding strictly **memory-bandwidth-bound**.

Under the **Roofline model**, the theoretical minimum time required to generate one token at batch size one is simply the time needed to read all model weights from GPU memory:

$$\text{TPOT}_{\min} \approx \frac{\text{Model Weight Size (bytes)}}{\text{Peak HBM Bandwidth (bytes/s)}}$$

This relationship explains why quantization is so attractive: shrinking weights from 16 bits to 4 bits reduces both memory footprint and the amount of data moved per token, freeing VRAM for larger batches and raising the theoretical speed ceiling.

### 1.2 How Weight Quantization Works
**Weight quantization** maps high-precision floating-point weights $W \in \mathbb{R}$ (normally stored in 16-bit floating point) onto a smaller grid of $b$-bit integers, typically 8-bit or 4-bit. In **uniform affine quantization**, a group of weights is compressed using a positive scaling factor $s$ and an integer zero-point $z$, and approximated back to floating point during inference:

$$W_q = \text{clamp}\!\left(\text{round}\!\left(\frac{W}{s}\right) + z,\; 0,\; 2^b - 1\right), \qquad \widehat{W} = s \cdot (W_q - z)$$

Because a few extreme weight values can distort the quantization range of an entire layer, modern 4-bit methods apply **group-wise quantization**, assigning an independent scale and zero-point to each small block of consecutive weights (typically 128 weights per group).

### 1.3 Quantization Methods Evaluated
To test how different compression strategies perform in practice, we compare five formats on the same base model (`Qwen/Qwen2.5-7B-Instruct`):

| Variant | Core Quantization Strategy | Active GPU Kernel |
| :--- | :--- | :--- |
| **`fp16`** | Uncompressed 16-bit floating-point baseline | PyTorch / cuBLAS `nn.Linear` |
| **`int8_bnb`** | **LLM.int8:** 8-bit weights with dynamic FP16 handling for outlier activations | bitsandbytes `Linear8bitLt` |
| **`int4_nf4`** | **NormalFloat4:** data-free 4-bit grid matched to bell-shaped weight distributions | bitsandbytes `Linear4bit` |
| **`int4_gptq`** | **GPTQ:** calibrated second-order error compensation across weight blocks | GPTQModel **Marlin** fused CUDA |
| **`int4_awq`** | **AWQ:** activation-aware scaling that protects the most influential channels | AutoAWQ **Triton** fused kernel |

- **FP16 (`fp16`)** provides our uncompressed baseline for both speed and output quality.
- **LLM.int8 (`int8_bnb`)** stores most weights in 8 bits, but detects unusually large activation channels ("outliers") at runtime and computes them separately in 16-bit precision so accuracy barely drops.
- **NormalFloat4 (`int4_nf4`)** places its 16 non-uniform levels at the quantiles of a standard normal distribution, matching the natural bell-curve shape of pretrained weights without needing calibration data.
- **GPTQ (`int4_gptq`)** uses a small calibration set and second-order curvature information (the inverse Hessian) to adjust neighboring unquantized weights as each column is rounded, reducing cumulative layer error. We run it with **Marlin**, a specialized fused CUDA kernel built for NVIDIA Ampere GPUs.
- **AWQ (`int4_awq`)** identifies the small fraction of weight channels linked to the largest input activations and scales them up before quantization, protecting critical features while keeping a uniform 4-bit layout. We run it with AutoAWQ's native **Triton** kernel.

### 1.4 Why Kernel Fusion Matters
Compressing weights only makes generation faster if the GPU avoids writing decompressed 16-bit weights back to main memory. An *unfused* implementation reads 4-bit weights from HBM, expands them to 16-bit in HBM, and reads them a second time to multiply—often generating *more* memory traffic than plain FP16. A **fused kernel** such as Marlin unpacks 4-bit weights directly inside fast on-chip registers and immediately feeds the Tensor Cores in a single pass.

---

## 2. Experimental Design

To answer our central question fairly, every variant was evaluated on the exact same **NVIDIA A100-SXM4-80GB** GPU (2,039 GB/s theoretical HBM bandwidth) using identical software controls: PyTorch 2.8, Transformers 4.51.3, scaled dot-product attention (`sdpa`), deterministic greedy decoding (`do_sample=False`), and neutral repetition penalty (`1.0`). Between models, GPU memory was explicitly freed and verified to drop below 10 MB so no run could contaminate the next.

### 2.1 Measuring Speed and Hardware Efficiency
Every latency measurement synchronized the GPU before and after timing, running three warm-up passes followed by five timed passes. We measure two complementary aspects of performance:

- **Prefill vs. Decode Separation:** We time prompt processing (**TTFT**, Time To First Token) across short (128 tokens), medium (512 tokens), and long (2,048 tokens) prompts. Separately, we time pure token generation across batch sizes 1, 4, 16, and 32 (generating 128 tokens from a 256-token prompt), subtracting the one-token prefill to isolate the 127 pure decode steps:

$$\text{TPOT (ms/token)} = \frac{T_{\text{total},128} - T_{\text{prefill},1}}{127} \times 1000, \qquad \text{Throughput (tokens/s)} = \frac{B \times 127}{T_{\text{total},128} - T_{\text{prefill},1}}$$

- **Memory & Hardware Roofline:** We record static model weight memory, peak allocated VRAM during batched generation, and effective HBM bandwidth at batch size one ($\text{Static Weight Size} / \text{TPOT}$) relative to the A100's 2,039 GB/s ceiling.

### 2.2 Explaining the Quality Benchmarks
A fast compressed model is useless if quantization degrades its answers. Because no single metric captures every way an LLM can fail, we evaluate quality at three progressively stricter levels:

1. **WikiText-2 Perplexity — General Language Fluency:**  
   *What it is:* WikiText-2 is a standard benchmark built from verified Wikipedia articles. **Perplexity (PPL)** measures how surprised the model is by real human text—intuitively, the effective number of equally likely words the model is choosing among at each step.  
   *Why we use it:* Perplexity is a sensitive early warning signal for broad statistical distortion across the model's vocabulary. We evaluate 32 sliding-window blocks (1,024-token windows with a 512-token stride, scoring 16,895 tokens) so every token benefits from realistic prior context. **Lower perplexity is better.**

2. **Next-Token KL-Divergence & Top-1 Agreement — Direct Fidelity to FP16:**  
   *What it is:* Even when two models achieve similar perplexity on Wikipedia, quantization can subtly shift which specific token a model prefers. To measure that shift directly, we run 50 diverse prompts (spanning coding, science, logic, general knowledge, and two Spanish prompts to check cross-lingual stability) and compare each quantized model's full next-token probability distribution against the uncompressed FP16 model using the Kullback–Leibler divergence:

   $$D_{\text{KL}}(P_{\text{FP16}} \parallel P_{\text{quant}}) = \sum_{v \in \mathcal{V}} P_{\text{FP16}}(v) \log \frac{P_{\text{FP16}}(v)}{P_{\text{quant}}(v)}$$

   *Why we use it:* A KL divergence of zero means the quantized model assigns the exact same probabilities as FP16. Alongside KL, **Top-1 Agreement** reports the percentage of prompts where the quantized model picks the exact same top-ranked next token as FP16—directly reflecting whether greedy text generation would diverge. **Lower KL and higher Top-1 agreement are better.**

3. **GSM8K (Zero-Shot Chain-of-Thought) — Multi-Step Mathematical Reasoning:**  
   *What it is:* GSM8K (Grade School Math 8K) is a benchmark of multi-step arithmetic word problems that require reading comprehension, planning intermediate calculations, and producing an exact numerical answer.  
   *Why we use it:* Multi-step reasoning is a far harsher stress test for quantization than general text fluency: a single rounding mistake in step two can derail the entire chain of thought and produce a wrong final answer. We evaluate a fixed, reproducible sample of 100 test problems (`seed=42`) using zero-shot Chain-of-Thought prompting, instructing the model to reason step by step and end with its final number. Every one of the 500 generated solutions (5 models $\times$ 100 problems) parsed cleanly with zero formatting failures. **Higher accuracy (%) is better.**

---

## 3. Experimental Findings

Rather than listing every raw log entry, we organize our results around the four questions that matter when deciding whether—and how—to quantize an LLM.

### 3.1 Question 1: How Much Memory Does Quantization Actually Save?

| Variant | Static Weights (GB) | Weight Savings vs. FP16 | Peak VRAM at Batch 32 (GB) |
| :--- | ---: | ---: | ---: |
| **FP16 (Baseline)** | 15.23 | — | 16.88 |
| **INT8 (LLM.int8)** | 8.71 | −42.8% | 10.71 |
| **INT4-NF4 (BnB)** | 5.85 | −61.6% | 7.51 |
| **INT4-GPTQ (Marlin)** | **5.57** | **−63.4%** | **7.22** |
| **INT4-AWQ (Triton)** | **5.57** | **−63.4%** | **7.22** |

![GPU Memory Footprint and Peak VRAM Breakdown](figures/fig4_vram_breakdown.png)

The memory benefit is clear and immediate. Moving from FP16 to 4-bit GPTQ or AWQ cuts static model weights by **nearly two-thirds** (freeing almost 10 GB of VRAM), while 8-bit LLM.int8 saves a little over 40%.

Two practical details stand out in Figure 4:
- **Why 4-bit saves 63% rather than the theoretical 75%:** Only the transformer linear weights are quantized. Token embeddings, layer norms, the large output vocabulary projection (`lm_head`), and per-group quantization scales remain in 16-bit precision, creating a fixed memory floor of roughly 2 GB.
- **KV-cache scales identically across formats:** Growing the batch size from 1 to 32 adds roughly 1.6 GB of dynamic KV-cache and activation memory to every model. Because 4-bit weights start much smaller, total peak VRAM at batch size 32 stays just above 7 GB—less than half of FP16—making it possible to fit a 7B model on consumer GPUs or double serving concurrency on datacenter cards.

---

### 3.2 Question 2: Does Fewer Bits Automatically Mean Faster Generation?

| Variant | Single-User Latency (`B=1`, ms/tok) | Batch-16 Throughput (tok/s) | Batch-32 Throughput (tok/s) | Speedup vs. FP16 at `B=16` |
| :--- | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | **16.42** | 699.9 | 1,136.4 | 1.00× |
| **INT8 (LLM.int8)** | 79.29 | 163.9 | 318.6 | 0.23× |
| **INT4-NF4 (BnB)** | 21.66 | 526.8 | 870.7 | 0.75× |
| **INT4-GPTQ (Marlin)** | 16.90 | **905.1** | **1,176.2** | **1.29×** |
| **INT4-AWQ (Triton)** | 31.34 | 517.7 | 969.4 | 0.74× |

![Decode Scaling: TPOT and Throughput vs Batch Size](figures/fig1_decode_scaling.png)

The short answer is **no**—bit-width reduction alone does not guarantee speed. Figure 1 reveals three striking patterns that explain why:

1. **At batch size one, Python dispatch overhead masks 4-bit speedups:** On an A100-80GB GPU, reading the entire model from memory takes less time than Python needs to launch hundreds of individual PyTorch operations per token. That ~16 ms CPU launch floor pins both FP16 and Marlin to almost the same single-user latency.
2. **Once requests are batched, fused Marlin kernels pull decisively ahead:** As batch size increases, GPU work rises above the Python launch floor. FP16 slows down noticeably under growing memory and compute load, whereas Marlin keeps per-token latency nearly flat up to batch size 16—delivering **29% higher throughput than FP16**—and still leads all variants at batch size 32.
3. **Unfused or outlier-splitting kernels pay a steep tax:** `LLM.int8` is almost **five times slower** than FP16 for a single user because splitting outlier columns into parallel 16-bit computations at every layer dominates runtime. Meanwhile, `NF4` stays slower than FP16 across all batch sizes because it expands weights back to FP16 without full kernel fusion, and `AWQ` (running on AutoAWQ's Triton kernel due to PyTorch 2.8 ABI incompatibility with legacy `autoawq-kernels`) carries higher fixed launch overhead at small batches before overtaking NF4 at batch size 32.

---

### 3.3 Question 3: Why Do Different Kernels Behave So Differently? (Roofline & Prefill)

| Variant | Effective HBM BW (`B=1`, GB/s) | % of A100-80GB Peak | Short Prompt TTFT (`L=128`, ms) | Long Prompt TTFT (`L=2048`, ms) |
| :--- | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | **927.7** | **45.5%** | **25.2** | **148.7** |
| **INT8 (LLM.int8)** | 109.9 | 5.4% | 100.3 | 217.5 |
| **INT4-NF4 (BnB)** | 270.2 | 13.2% | 37.2 | 162.1 |
| **INT4-GPTQ (Marlin)** | 329.6 | 16.2% | 26.3 | 174.2 |
| **INT4-AWQ (Triton)** | 177.8 | 8.7% | 59.9 | 153.9 |

![HBM Bandwidth Roofline and Prefill vs Decode Contrast](figures/fig2_bandwidth_roofline.png)

Figure 2 connects our latency numbers directly back to GPU hardware behavior:

- **Hardware Roofline Gap (Left Panel):** In eager PyTorch, FP16 reaches almost half of the A100's 2,039 GB/s HBM ceiling. Marlin shows a lower apparent utilization at batch size one only because its compact 4-bit weights finish transferring long before the ~16 ms Python launch floor ends. By contrast, LLM.int8 uses barely 5% of available memory bandwidth, proving its bottleneck is kernel/routing overhead rather than memory speed.
- **Why FP16 Still Wins Long Prompts (Right Panel):** During long-prompt prefill (`L=2048`), the GPU is compute-bound rather than memory-bound. Native FP16 Tensor Core matrix multiplication has zero unpacking cost and finishes first, while all 4-bit schemes pay a small dequantization tax.
- **Case Study — AutoAWQ's Non-Monotonic Prefill Jump:** In Figure 2, AutoAWQ paradoxically takes longer on a 512-token prompt (~199 ms) than on a 2,048-token prompt (~154 ms). Inspecting AutoAWQ's implementation (`awq/modules/linear/gemm.py`, line 60) revealed an explicit switching threshold:

```python
if x.shape[0] * x.shape[1] >= 1024:
    out = awq_dequantize_triton(qweight, scales, qzeros)
    out = torch.matmul(x, out.to(x.dtype))         # Fast cuBLAS FP16 Tensor Cores
else:
    out = awq_gemm_triton(..., split_k_iters=8)    # Skinny decode Triton kernel
```

Below 1,024 tokens, AutoAWQ runs medium prompts through a Triton kernel tuned for thin single-token decoding; above 1,024 tokens, it switches to cuBLAS FP16 Tensor Cores and recovers near-FP16 prefill speed. This single finding illustrates how strongly kernel dispatch heuristics shape real-world performance.

---

### 3.4 Question 4: How Much Generation Quality Do We Lose?

| Variant | WikiText-2 Perplexity (↓) | Mean KL Drift vs. FP16 (↓) | Top-1 Agreement (↑) | GSM8K Accuracy (↑) |
| :--- | ---: | ---: | ---: | ---: |
| **FP16 (Baseline)** | **5.75** | 0.000 | 100% | 95% |
| **INT8 (LLM.int8)** | 5.77 | **0.013** | **92%** | **96%** |
| **INT4-NF4 (BnB)** | 6.06 | 0.091 | 82% | 92% |
| **INT4-GPTQ (Marlin)** | 6.08 | 0.118 | 88% | 93% |
| **INT4-AWQ (Triton)** | 6.16 | 0.127 | 86% | 94% |

![Pareto Frontier: Quality vs Decode Latency and KL Fidelity](figures/fig3_pareto_quality_latency.png)

Figure 3 plots our quality metrics directly against single-user decode speed, revealing a reassuring and nuanced story:

- **LLM.int8 protects quality almost perfectly—at an unusable speed:** Its perplexity barely moves, its KL drift is tiny, and it matches FP16's reasoning accuracy. Yet its isolated position on the far right of both panels makes clear why dynamic outlier splitting is rarely viable for interactive serving.
- **4-bit quantization causes only modest language drift:** All three 4-bit methods cluster tightly with a small rise in perplexity (roughly +5% to +7%) and moderate KL divergence. NF4 shows the lowest perplexity and KL drift thanks to its normal-quantile grid, while GPTQ-Marlin achieves the highest 4-bit top-1 token agreement with FP16 (88%) alongside the fastest 4-bit speed.
- **Complex reasoning survives 4-bit compression remarkably well:** All three 4-bit variants score between **92% and 94% on GSM8K**, staying within just a few percentage points of FP16 (95%). Interestingly, **AWQ leads all 4-bit models on mathematical reasoning (94%)** even though its WikiText-2 perplexity is slightly higher than NF4's. This confirms that perplexity alone does not capture reasoning fidelity: scaling up activation-salient weight channels helps protect fragile multi-step arithmetic.

---

## 4. Practical Takeaways & Limitations

### Which Quantization Method Should You Choose?
- **Best all-around choice (`INT4-GPTQ + Marlin`):** Cuts model memory by nearly two-thirds, delivers the highest batched throughput (beating FP16 by nearly 30% at batch size 16), and retains 93% GSM8K accuracy.
- **Best 4-bit reasoning quality (`INT4-AWQ`, paired with a compiled engine):** AWQ retained the highest 4-bit math accuracy (94%). Its slower speed in this benchmark is solely due to falling back to AutoAWQ's Triton kernel under PyTorch 2.8; running the same AWQ checkpoint in **vLLM** or **SGLang** (which use native AWQ-Marlin CUDA kernels) combines AWQ's reasoning accuracy with Marlin's speed.
- **Unlocking single-user speed:** To see Marlin's full 4-bit speedup even at batch size one, production systems must remove eager Python launch overhead using **CUDA Graphs** (`torch.compile` with a static KV-cache) or C++/CUDA serving engines.
- **When to avoid `LLM.int8`:** Avoid `int8_bnb` whenever latency matters. If near-lossless 8-bit inference is needed with low latency, hardware-native FP8 or static W8A8 methods (such as SmoothQuant) are far better choices.

### Limitations
Three boundaries define the scope of this study: (1) latency was measured in eager Hugging Face mode so all five libraries shared an identical execution path—compiled engines would lower single-user latency further; (2) on a 100-problem GSM8K sample, 1–2 question differences sit within normal statistical variance, showing practical parity between FP16, AWQ, and GPTQ rather than a strict 1-point ranking; and (3) only model weights were quantized while the KV-cache remained in FP16, whereas extreme context lengths eventually require KV-cache quantization as well.

---

## 5. Conclusion

Returning to our central question: **yes, 4-bit post-training quantization can make a 7B LLM dramatically smaller and faster with minimal quality loss—but only when paired with fused GPU kernels and sufficient parallelism to amortize framework overhead.** While dynamic outlier splitting (`LLM.int8`) sacrifices too much speed and unfused 4-bit kernels (`NF4`) leave throughput behind, **4-bit GPTQ with fused Marlin kernels** cuts static weight memory by 63%, outperforms full FP16 throughput across batched workloads, and retains strong fluency and mathematical reasoning, while **AWQ** demonstrates that activation-aware scaling preserves 4-bit reasoning accuracy within a single percentage point of FP16.

---

## References

1. Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022.
2. Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023.
3. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS 2023.
4. Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024.
5. Frantar, E., Castro, R. L., Chen, J., Hoefler, T., & Alistarh, D. (2024). *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP 2025 / arXiv:2408.11743.
6. Qwen Team (2024). *Qwen2.5 Technical Report*. Alibaba Cloud.
