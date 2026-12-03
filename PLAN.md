# Experimental Plan: Impact of Weight Quantization on Decode Latency, Hardware Efficiency, and Generation Quality (Qwen2.5-7B-Instruct on NVIDIA A100)

## 1. Execution Environment & Infrastructure
- **Compute platform:** Dedicated remote GPU pod equipped with an **NVIDIA A100-SXM4-80GB** (80 GB HBM2e, **theoretical peak HBM2e bandwidth = 2,039 GB/s**; the **1,555 GB/s** A100-40GB specification is also recorded as a secondary reference for cross-hardware comparison).
- **Verified software stack:** Python 3.12.3, PyTorch `2.8.0+cu129`, Triton `3.4.0`, CUDA Toolkit `13.2` (driver `595.112.07`), `transformers==4.51.3`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `gptqmodel==4.2.5+cu12.torch2.8`, `autoawq==0.2.9`, `datasets==5.0.1`, `optimum==2.3.1`.
- **Reproducibility & persistence:** All modular scripts (`src/`), raw JSON metric checkpoints (`results/`), and 300 DPI figures (`figures/`) were synced from the remote pod workspace (`/workspace/dl_quant_project`) into this repository.

## 2. Evaluated Model Variants (`Qwen/Qwen2.5-7B-Instruct`)
| Variant | Hugging Face Checkpoint | Quantization Method / Active Kernel Backend | Technical Notes |
| :--- | :--- | :--- | :--- |
| `fp16` | `Qwen/Qwen2.5-7B-Instruct` | PyTorch FP16 / cuBLAS (`nn.Linear`) | Full half-precision reference baseline |
| `int8_bnb` | `Qwen/Qwen2.5-7B-Instruct` | `bitsandbytes` LLM.int8 (`Linear8bitLt`, `load_in_8bit=True`) | Dynamic FP16/INT8 outlier decomposition |
| `int4_nf4` | `Qwen/Qwen2.5-7B-Instruct` | `bitsandbytes` NF4 (`Linear4bit`, `compute_dtype=fp16`) | 4-bit NormalFloat quantization |
| `int4_gptq` | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` | `GPTQModel` **Marlin** fused W4A16 CUDA kernel (`MarlinQuantLinear`) | Second-order Hessian PTQ, 4-bit `g=128` |
| `int4_awq` | `Qwen/Qwen2.5-7B-Instruct-AWQ` | `AutoAWQ` **Triton** fused W4A16 kernel (`WQLinear_GEMM` / `awq_gemm_triton`) | Activation-aware salient-channel PTQ, 4-bit `g=128` |

## 3. Execution Phases Checklist

### Phase 0 — Planning & Environment Setup
- [x] Connect to the remote A100 pod and inspect hardware/software specifications (`nvidia-smi`, storage, Python, PyTorch, CUDA).
- [x] Create remote project directories (`/workspace/dl_quant_project/{src,results,figures}` and `/workspace/hf_cache`).
- [x] Install core deep learning stack (`transformers==4.51.3`, `accelerate==1.16.0`, `bitsandbytes==0.50.2`, `datasets==5.0.1`, `optimum==2.3.1`, `matplotlib`, `seaborn`, `pandas`, `scipy`).
- [x] Install and validate prebuilt fused W4A16 backends for `int4_gptq` and `int4_awq` without lengthy source compilations (>5 min), documenting all dependency decisions below.

### Phase 1 — Modular Implementation (`src/`)
- [x] `src/config.py`: constants, variant registry, `--smoke-test` / `--full` hyperparameter profiles, and atomic idempotent JSON checkpointing utilities.
- [x] `src/loaders.py`: unified loader factory for all 5 variants, exact static GPU weight measurement, and `cleanup_gpu()` asserting `torch.cuda.memory_allocated() < 1e9`.
- [x] `src/bench_latency.py`: TTFT prefill profiling (`B=1`, `L ∈ [128, 512, 2048]`), decode scaling (`L=256`, `N=128`, `B ∈ [1, 4, 16, 32]`), TPOT, aggregate throughput, peak VRAM, and effective HBM bandwidth roofline.
- [x] `src/eval_quality.py`: WikiText-2 sliding-window perplexity (32 blocks, `max_length=1024, stride=512`), next-token KL-divergence vs `fp16` (50 diverse prompts, `fp16_ref_probs.pt`), and GSM8K 0-shot CoT reasoning accuracy (100 test problems, `seed=42`).
- [x] `src/generate_plots.py`: automated generation of 4 publication-grade 300 DPI figures in `figures/`.

### Phase 2 — Mandatory Smoke Test (`--smoke-test`)
- [x] Run `src/bench_latency.py --smoke-test` across all 5 variants; verify valid JSON output and GPU VRAM cleanup (8.5 MB residual after every variant).
- [x] Run `src/eval_quality.py --smoke-test` across all 5 variants; verify PPL, KL-divergence, GSM8K extraction, and GPU cleanup.
- [x] Resolve environment edge cases discovered during smoke testing: replaced `datasets.Dataset.shuffle()` (which triggered `os.chmod` `PermissionError` on the network FUSE volume) with deterministic in-memory `random.Random(seed).sample()`, and explicitly set `repetition_penalty=1.0` to eliminate unnecessary logits-processor overhead and avoid penalizing repeated digits in math CoT.

### Phase 3 — Full Experimental Benchmark (`--full`)
- [x] Run `src/bench_latency.py --full` across all 5 variants (3 warm-up + 5 timed runs per point, idempotent checkpointing to `results/latency_metrics.json`).
- [x] Run `src/eval_quality.py --full` across all 5 variants (idempotent per-metric checkpointing to `results/quality_metrics.json`).
- [x] Verify completeness and numerical integrity of `results/latency_metrics.json` and `results/quality_metrics.json`.

### Phase 4 — Visualization, Documentation & Delivery
- [x] Run `src/generate_plots.py` and visually inspect all 4 figures (`fig1_decode_scaling.png`, `fig2_bandwidth_roofline.png`, `fig3_pareto_quality_latency.png`, `fig4_vram_breakdown.png`).
- [x] Sync `src/`, `results/`, and `figures/` to the local project repository.
- [x] Remove unused `experiment.ipynb` and deliver comprehensive English documentation (`README.md`, `REPORT.md`, `PLAN.md`) with all figures embedded.

## 4. Engineering Decisions & Backend Diagnostics Log
1. **Dependency Alignment (`torch 2.8.0+cu129` + `transformers 4.51.3`):**
   - `transformers>=4.52` removed `PytorchGELUTanh`, breaking `autoawq==0.2.9`. Pinning `transformers==4.51.3`, `huggingface-hub==0.36.2`, `tokenizers==0.21.4`, and `tokenicer==0.0.5` kept all five backends interoperable while preserving the preinstalled `torch 2.8.0+cu129` runtime.
2. **GPTQ Fused Backend (`int4_gptq`):**
   - Installed the official precompiled binary wheel `gptqmodel==4.2.5+cu12.torch2.8` (CPython 3.12, Linux x86_64) without compiling from source.
   - Verified both `gptqmodel_marlin_kernels` (**Marlin** fused W4A16 Ampere CUDA kernel) and `gptqmodel_exllamav2_kernels` (**ExLlamaV2**). Selected `BACKEND.MARLIN` (`MarlinQuantLinear`) as primary with automatic fallback to `BACKEND.EXLLAMA_V2`.
3. **AWQ Fused Backend (`int4_awq`):**
   - The prebuilt `autoawq-kernels==0.0.9` wheel was compiled against the PyTorch 2.6 C++ ABI and raised `undefined symbol: _ZN3c106detail23torchInternalAssertFailEPKcS2_jS2_RKSs` under PyTorch 2.8.
   - Rather than compiling legacy CUDA extensions against a mismatched host compiler (`nvcc 13.2` vs `torch cu129`), `autoawq-kernels` was removed so `autoawq==0.2.9` dispatches its native **Triton fused W4A16 kernel** (`awq.modules.triton.gemm.awq_gemm_triton` compiled JIT via Triton `3.4.0`).
   - Source inspection of `awq/modules/linear/gemm.py:60` confirmed a dispatch heuristic (`x.shape[0] * x.shape[1] >= 1024`) that switches from `awq_gemm_triton(split_k_iters=8)` to `awq_dequantize_triton + torch.matmul` (cuBLAS FP16 Tensor Cores), explaining the measured non-monotonic TTFT drop from `198.76 ms` (`L=512`) to `153.86 ms` (`L=2048`).
4. **Hardware Roofline Reference:**
   - The actual pod GPU (`NVIDIA A100-SXM4-80GB`) has a theoretical HBM2e ceiling of **2,039 GB/s**. Both `% of 2,039 GB/s (actual GPU)` and `% of 1,555 GB/s (A100-40GB reference)` are logged in `results/latency_metrics.json`.
5. **Controlled Attention & Decoding Controls:**
   - All five variants use identical `attn_implementation="sdpa"`, deterministic greedy decoding (`do_sample=False`), and `repetition_penalty=1.0` so that measured latency and quality deltas strictly isolate weight quantization and linear kernel behavior.
