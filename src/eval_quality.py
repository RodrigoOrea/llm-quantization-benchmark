"""Quality and fidelity evaluation: WikiText-2 PPL, KL-divergence vs FP16, and GSM8K 0-shot CoT."""

from __future__ import annotations

import argparse
import math
import random
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

from config import (
    MODEL_VARIANTS,
    VARIANT_ORDER,
    BenchmarkConfig,
    ensure_dirs,
    get_config,
    load_json_checkpoint,
    save_json_checkpoint,
)
from loaders import cleanup_gpu, load_variant

# ---------------------------------------------------------------------------
# 50 Diverse Deterministic Prompts for Next-Token KL-Divergence Fidelity
# (Intentionally includes 2 Spanish prompts to probe cross-lingual logit stability)
# ---------------------------------------------------------------------------
KL_PROMPTS: List[str] = [
    "Explain the difference between memory-bandwidth-bound and compute-bound GPU kernels in deep learning inference.",
    "In Python, write a concise function to compute the longest increasing subsequence of a list of integers:\ndef lis(nums):",
    "The primary reason transformer autoregressive decoding achieves low Tensor Core utilization at batch size 1 is",
    "Summarize the main causes of the fall of the Western Roman Empire in three bullet points.",
    "Solve step by step: If a train travels 180 kilometers in 2 hours and 15 minutes, its average speed in km/h is",
    "What is the time complexity of building a binary heap from an unsorted array of n elements, and why?",
    "En física cuántica, el principio de incertidumbre de Heisenberg establece que",
    "Translate the following technical sentence into Spanish: 'Weight quantization reduces HBM traffic during token generation.'",
    "Describe how FlashAttention reduces HBM memory reads and writes during scaled dot-product attention.",
    "Write a SQL query to find the top 5 customers by total order value in the last 30 days:\nSELECT",
    "The capital of Australia is not Sydney; it is",
    "Explain how TCP congestion control uses AIMD (Additive Increase, Multiplicative Decrease) to avoid network collapse.",
    "Given a binary search tree, an in-order traversal visits the nodes in",
    "What happens to the variance of a random variable X when every observation is multiplied by a constant c?",
    "In CUDA programming, shared memory bank conflicts occur when",
    "List three advantages and two limitations of post-training quantization compared to quantization-aware training.",
    "Derive the gradient of the cross-entropy loss with respect to the pre-softmax logits z:",
    "During photosynthesis, light-dependent reactions take place in the",
    "Explain the role of rotary positional embeddings (RoPE) in modern large language models.",
    "Write a bash one-liner to find the 10 largest files in the current directory recursively:",
    "If a fair six-sided die is rolled twice, the probability that the sum of the two rolls equals 9 is",
    "Compare symmetric and asymmetric uniform integer quantization in terms of zero-point overhead.",
    "In macroeconomics, the Phillips curve traditionally illustrates an inverse relationship between",
    "Why does LLM.int8() split matrix multiplications into an INT8 path and an FP16 outlier path?",
    "Write a short haiku about a graphics card running at full memory bandwidth:",
    "What is the difference between a process and a thread in Linux operating systems?",
    "Explain why KV-cache memory grows linearly with both batch size and sequence length.",
    "In organic chemistry, an SN2 reaction proceeds through a single concerted step resulting in",
    "Implement a thread-safe LRU cache sketch in C++ or Python:",
    "The Battle of Waterloo took place in the year",
    "Why does grouped-query attention (GQA) reduce memory bandwidth pressure during decoding?",
    "Explain the bias-variance tradeoff in supervised machine learning.",
    "Calcula la derivada de f(x) = x^3 * ln(x) respecto a x:",
    "What distinguishes AWQ (Activation-aware Weight Quantization) from standard round-to-nearest quantization?",
    "In distributed systems, the CAP theorem states that a networked data store cannot simultaneously guarantee",
    "Describe the role of Hessian information in GPTQ weight quantization.",
    "A company sells 120 widgets at $15 each and 80 gadgets at $22 each. Total revenue is",
    "Explain how Roofline analysis determines whether a kernel is compute-bound or memory-bound.",
    "What are the main differences between L1 cache, L2 cache, and HBM on an NVIDIA A100 GPU?",
    "In linear algebra, a symmetric positive definite matrix always has eigenvalues that are",
    "Write a short formal email declining a meeting invitation due to a scheduling conflict.",
    "How does NormalFloat4 (NF4) exploit the empirical distribution of pretrained neural network weights?",
    "In human physiology, hemoglobin binds oxygen cooperatively, producing a dissociation curve shaped like a",
    "Explain the difference between perplexity and cross-entropy loss in language modeling.",
    "Write a regular expression that matches valid IPv4 addresses:",
    "Why is fused dequantization inside the GEMM kernel critical for achieving speedups with 4-bit weights?",
    "The speed of light in vacuum is approximately 299,792,458",
    "Explain what KV-cache quantization changes compared to weight-only quantization.",
    "If f(x) = 2x + 3 and g(x) = x^2 - 1, then f(g(4)) equals",
    "Summarize the architectural differences between GPT-style decoder-only transformers and encoder-decoder models.",
]


# ---------------------------------------------------------------------------
# 1. WikiText-2 Perplexity (Sliding Window)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_wikitext_ppl(model: Any, tokenizer: Any, cfg: BenchmarkConfig) -> Dict[str, Any]:
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in ds["text"] if t and t.strip())
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids  # shape (1, total_tokens)
    seq_len = input_ids.size(1)

    max_length = cfg.wikitext_max_length
    stride = cfg.wikitext_stride
    max_blocks = cfg.wikitext_num_blocks
    device = torch.device("cuda:0")

    nll_sum = 0.0
    total_target_tokens = 0
    prev_end_loc = 0
    blocks_evaluated = 0

    for begin_loc in tqdm(range(0, seq_len, stride), total=max_blocks, desc="WikiText-2 PPL", leave=False):
        if blocks_evaluated >= max_blocks:
            break
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        if trg_len <= 1:
            break

        chunk = input_ids[:, begin_loc:end_loc].to(device)
        target_ids = chunk.clone()
        target_ids[:, :-trg_len] = -100

        outputs = model(chunk)
        # Shift logits and labels identically to HuggingFace CausalLM loss
        shift_logits = outputs.logits[:, :-1, :].float().contiguous()
        shift_labels = target_ids[:, 1:].contiguous()

        valid_mask = shift_labels != -100
        num_valid = int(valid_mask.sum().item())
        if num_valid > 0:
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
            nll_sum += loss_sum
            total_target_tokens += num_valid

        prev_end_loc = end_loc
        blocks_evaluated += 1
        del chunk, target_ids, outputs, shift_logits, shift_labels
        if end_loc == seq_len:
            break

    ppl = math.exp(nll_sum / total_target_tokens)
    return {
        "wikitext_ppl": round(ppl, 4),
        "wikitext_nll_mean": round(nll_sum / total_target_tokens, 6),
        "wikitext_blocks": blocks_evaluated,
        "wikitext_tokens": total_target_tokens,
    }


# ---------------------------------------------------------------------------
# 2. Next-Token Logit Fidelity (KL-Divergence vs FP16)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def evaluate_kl_divergence(
    variant: str, model: Any, tokenizer: Any, cfg: BenchmarkConfig
) -> Dict[str, Any]:
    prompts = KL_PROMPTS[: cfg.kl_num_prompts]
    device = torch.device("cuda:0")

    log_probs_list: List[torch.Tensor] = []
    probs_list: List[torch.Tensor] = []

    for prompt in tqdm(prompts, desc=f"KL logits ({variant})", leave=False):
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        out = model(**enc)
        last_logits = out.logits[0, -1, :].to(torch.float64)
        lp = F.log_softmax(last_logits, dim=-1).cpu()
        p = torch.exp(lp)
        log_probs_list.append(lp)
        probs_list.append(p)
        del enc, out, last_logits

    log_probs = torch.stack(log_probs_list, dim=0)  # (N, V), float64
    probs = torch.stack(probs_list, dim=0)

    if variant == "fp16":
        cfg.fp16_ref_probs_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "num_prompts": len(prompts),
                "prompts": prompts,
                "probs": probs.to(torch.float32),
                "log_probs": log_probs.to(torch.float32),
            },
            cfg.fp16_ref_probs_path,
        )
        return {
            "kl_divergence_mean": 0.0,
            "kl_divergence_std": 0.0,
            "kl_divergence_median": 0.0,
            "kl_top1_agreement_pct": 100.0,
            "kl_num_prompts": len(prompts),
        }

    if not cfg.fp16_ref_probs_path.exists():
        raise FileNotFoundError(
            f"FP16 reference probabilities not found at {cfg.fp16_ref_probs_path}. "
            "Run variant 'fp16' first."
        )

    ref = torch.load(cfg.fp16_ref_probs_path, map_location="cpu", weights_only=False)
    ref_probs = ref["probs"].to(torch.float64)
    ref_log_probs = ref["log_probs"].to(torch.float64)
    assert ref_probs.shape == probs.shape, (
        f"Reference prob shape {ref_probs.shape} != current {probs.shape}"
    )

    # D_KL(P_FP16 || P_quant) = sum_v P_FP16(v) * (log P_FP16(v) - log P_quant(v))
    kl_per_prompt = (ref_probs * (ref_log_probs - log_probs)).sum(dim=-1).clamp(min=0.0)
    kl_vals = kl_per_prompt.tolist()

    top1_ref = ref_log_probs.argmax(dim=-1)
    top1_cur = log_probs.argmax(dim=-1)
    top1_agree = float((top1_ref == top1_cur).float().mean().item() * 100.0)

    return {
        "kl_divergence_mean": round(statistics.mean(kl_vals), 6),
        "kl_divergence_std": round(statistics.stdev(kl_vals) if len(kl_vals) > 1 else 0.0, 6),
        "kl_divergence_median": round(statistics.median(kl_vals), 6),
        "kl_top1_agreement_pct": round(top1_agree, 2),
        "kl_num_prompts": len(prompts),
    }


# ---------------------------------------------------------------------------
# 3. GSM8K 0-Shot Chain-of-Thought Accuracy
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
_HASH_RE = re.compile(r"####\s*([$€£]?\s*[-+]?\d+(?:,\d{3})*(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _clean_number(raw: str) -> Optional[float]:
    s = raw.strip().replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("%", "").strip()
    m = _NUM_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def extract_gsm8k_answer(text: str) -> Optional[float]:
    """Robustly extract final numerical answer: #### -> \\boxed{} -> last number."""
    m_hash = _HASH_RE.findall(text)
    if m_hash:
        val = _clean_number(m_hash[-1])
        if val is not None:
            return val

    m_box = _BOXED_RE.findall(text)
    if m_box:
        val = _clean_number(m_box[-1])
        if val is not None:
            return val

    nums = _NUM_RE.findall(text)
    if nums:
        return _clean_number(nums[-1])
    return None


def answers_match(pred: Optional[float], gold: Optional[float]) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= 1e-4 * max(1.0, abs(gold))


@torch.inference_mode()
def evaluate_gsm8k(variant: str, model: Any, tokenizer: Any, cfg: BenchmarkConfig) -> Dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(cfg.gsm8k_seed)
    indices = rng.sample(range(len(ds)), cfg.gsm8k_num_samples)
    subset = [ds[i] for i in indices]

    device = torch.device("cuda:0")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    correct = 0
    total = len(subset)
    unparsed = 0

    for idx_i, ex in enumerate(tqdm(subset, desc=f"GSM8K ({variant})", leave=False), start=1):
        question = ex["question"]
        gold = extract_gsm8k_answer(ex["answer"])

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful math assistant. Think step by step and show brief, "
                    "clear calculations, then end your response with the final numerical answer "
                    "on the last line in the exact format: #### <number>"
                ),
            },
            {"role": "user", "content": question},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        prompt_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=cfg.gsm8k_max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=pad_id,
        )
        gen_text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
        pred = extract_gsm8k_answer(gen_text)
        if pred is None:
            unparsed += 1
        elif answers_match(pred, gold):
            correct += 1

        if idx_i % 20 == 0 or idx_i == total:
            print(
                f"        [GSM8K {variant}] {idx_i}/{total} | running acc = {(correct / idx_i) * 100:.1f}% "
                f"({correct}/{idx_i}, unparsed={unparsed})",
                flush=True,
            )

        del enc, out

    acc_pct = (correct / total) * 100.0 if total > 0 else 0.0
    return {
        "gsm8k_accuracy_pct": round(acc_pct, 2),
        "gsm8k_correct": correct,
        "gsm8k_total": total,
        "gsm8k_unparsed": unparsed,
        "gsm8k_seed": cfg.gsm8k_seed,
    }


# ---------------------------------------------------------------------------
# Main Runner with Per-Metric Checkpointing
# ---------------------------------------------------------------------------
def run_quality_eval(cfg: BenchmarkConfig, variants: List[str], force: bool = False) -> None:
    ensure_dirs()
    results = load_json_checkpoint(cfg.quality_path)
    results["_meta"] = {
        "mode": cfg.mode,
        "wikitext_max_length": cfg.wikitext_max_length,
        "wikitext_stride": cfg.wikitext_stride,
        "wikitext_num_blocks": cfg.wikitext_num_blocks,
        "kl_num_prompts": cfg.kl_num_prompts,
        "gsm8k_num_samples": cfg.gsm8k_num_samples,
        "gsm8k_seed": cfg.gsm8k_seed,
        "gsm8k_max_new_tokens": cfg.gsm8k_max_new_tokens,
    }
    save_json_checkpoint(cfg.quality_path, results)

    print(f"=== Quality Evaluation ({cfg.mode.upper()}) ===")

    for variant in variants:
        entry = results.get(variant, {})
        has_ppl = (not force) and (entry.get("wikitext_ppl") is not None)
        has_kl = (not force) and (entry.get("kl_divergence_mean") is not None) and (
            variant != "fp16" or cfg.fp16_ref_probs_path.exists()
        )
        has_gsm = (not force) and (entry.get("gsm8k_accuracy_pct") is not None)

        if has_ppl and has_kl and has_gsm:
            print(f"[SKIP] Variant '{variant}' already has complete quality metrics in {cfg.quality_path.name}.")
            continue

        print(f"\n>>> Loading variant: {variant} ({MODEL_VARIANTS[variant]['label']})")
        loaded = load_variant(variant)
        model = loaded.model
        tokenizer = loaded.tokenizer

        entry.setdefault("variant", variant)
        entry["backend"] = loaded.backend_info
        entry["static_weights_gb"] = round(loaded.static_weights_gb, 4)

        if not has_ppl:
            print(f"  [1/3] Running WikiText-2 PPL ({cfg.wikitext_num_blocks} blocks)...")
            ppl_res = evaluate_wikitext_ppl(model, tokenizer, cfg)
            entry.update(ppl_res)
            results[variant] = entry
            save_json_checkpoint(cfg.quality_path, results)
            print(f"        WikiText-2 PPL = {ppl_res['wikitext_ppl']:.4f} ({ppl_res['wikitext_tokens']} tokens)")
        else:
            print(f"  [SKIP] WikiText-2 PPL ({entry['wikitext_ppl']:.4f})")

        if not has_kl:
            print(f"  [2/3] Running KL-Divergence ({cfg.kl_num_prompts} prompts)...")
            kl_res = evaluate_kl_divergence(variant, model, tokenizer, cfg)
            entry.update(kl_res)
            results[variant] = entry
            save_json_checkpoint(cfg.quality_path, results)
            print(
                f"        KL mean = {kl_res['kl_divergence_mean']:.6f} | "
                f"Top-1 agreement = {kl_res['kl_top1_agreement_pct']:.2f}%"
            )
        else:
            print(f"  [SKIP] KL-Divergence ({entry['kl_divergence_mean']:.6f})")

        if not has_gsm:
            print(f"  [3/3] Running GSM8K 0-shot CoT ({cfg.gsm8k_num_samples} problems, seed={cfg.gsm8k_seed})...")
            gsm_res = evaluate_gsm8k(variant, model, tokenizer, cfg)
            entry.update(gsm_res)
            results[variant] = entry
            save_json_checkpoint(cfg.quality_path, results)
            print(
                f"        GSM8K Acc = {gsm_res['gsm8k_accuracy_pct']:.2f}% "
                f"({gsm_res['gsm8k_correct']}/{gsm_res['gsm8k_total']}, unparsed={gsm_res['gsm8k_unparsed']})"
            )
        else:
            print(f"  [SKIP] GSM8K ({entry['gsm8k_accuracy_pct']:.2f}%)")

        del model, tokenizer, loaded
        cleanup_gpu()
        print(f"    [CLEANUP OK] VRAM allocated after cleanup: {torch.cuda.memory_allocated()/1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quality & fidelity evaluation.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke-test", action="store_true", help="Run fast smoke test.")
    group.add_argument("--full", action="store_true", help="Run full quality evaluation (default).")
    parser.add_argument("--variants", nargs="+", default=VARIANT_ORDER, choices=VARIANT_ORDER)
    parser.add_argument("--force", action="store_true", help="Re-run even if metrics exist.")
    args = parser.parse_args()

    cfg = get_config(smoke_test=args.smoke_test)
    run_quality_eval(cfg, variants=args.variants, force=args.force)


if __name__ == "__main__":
    main()
