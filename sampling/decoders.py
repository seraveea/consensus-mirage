import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Import official LED kernel directly from external/led
RUN_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = RUN_ROOT / "external"
if (EXTERNAL_DIR / "led").exists():
    sys.path.insert(0, str(EXTERNAL_DIR / "led"))
    from led.decoding import LatentDecodingParams, latent_exploration_decoding
else:
    LatentDecodingParams = None
    latent_exploration_decoding = None


class _LogitsBox:
    __slots__ = ("next_token_logits",)

    def __init__(self, next_token_logits: torch.Tensor):
        self.next_token_logits = next_token_logits


# ==============================================================================
# Core distribution helpers (all computed in float32 for numerical stability)
# ==============================================================================

def shannon_entropy_nats(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Shannon entropy H(p) in nats along last dimension."""
    p = probs.float().clamp_min(eps)
    return -(probs.float() * torch.log(p)).sum(dim=-1)


def js_divergence_nats(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence D_JS(p || q) in nats, bounded in [0, ln 2]."""
    pf = p.float()
    qf = q.float()
    m = 0.5 * (pf + qf)
    kl_pm = (pf * (torch.log(pf.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1)
    kl_qm = (qf * (torch.log(qf.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=-1)
    return (0.5 * (kl_pm + kl_qm)).clamp_min(0.0)


def apply_min_p_probs(logits: torch.Tensor, temperature: float, min_p: float) -> torch.Tensor:
    """ICLR 2025 Min-P: temperature scaling FIRST, then keep tokens with p >= min_p * p_max."""
    scaled = logits.float() / max(float(temperature), 1e-6)
    probs = F.softmax(scaled, dim=-1)
    p_max = probs.max(dim=-1, keepdim=True).values
    thresh = p_max * float(min_p)
    mask = probs >= thresh
    # Guarantee at least argmax survives
    top_idx = probs.argmax(dim=-1, keepdim=True)
    mask.scatter_(-1, top_idx, True)
    filtered = torch.where(mask, probs, torch.zeros_like(probs))
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def apply_top_p_probs(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Nucleus (top-p) sampling after temperature scaling."""
    scaled = logits.float() / max(float(temperature), 1e-6)
    probs = F.softmax(scaled, dim=-1)
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    remove = (cumsum - sorted_probs) > float(top_p)
    remove[..., 0] = False
    sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(-1, sorted_idx, sorted_probs)
    return out


def apply_top_h_probs(logits: torch.Tensor, temperature: float = 1.0, top_n: int = 100, alpha: float = 0.4) -> torch.Tensor:
    """NeurIPS 2025 Top-H Decoding — exact batched match to external/top_h/logit_processor.py."""
    B, V = logits.shape
    scaled = logits.float() / max(float(temperature), 1e-6)
    probs = F.softmax(scaled, dim=-1)
    k = min(int(top_n), V)
    top_p, top_i = torch.topk(probs, k=k, dim=-1, largest=True, sorted=True)

    # Exact formula from external/top_h/logit_processor.py lines 101-121:
    # alpha_sum = sum(top_n_probs)
    # H(top_n_probs / alpha_sum) = -sum((p/alpha_sum) * log2(p/alpha_sum))
    # tau = ((H_norm - log2(alpha_sum)) * alpha_sum) * coef
    alpha_sum = top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_norm = (top_p / alpha_sum).clamp_min(1e-12)
    h_norm = -(p_norm * torch.log2(p_norm)).sum(dim=-1)  # (B,)
    tau = ((h_norm - torch.log2(alpha_sum.squeeze(-1))) * alpha_sum.squeeze(-1)) * float(alpha)

    # Match exact loop semantics from official TopH_LogitsProcessor:
    # At step m (0-indexed, appending top_p[m]), it updates sigma and H with top_p[m+1] (lookahead!)
    # and breaks if ((H/sigma) + log2(sigma)) > (tau/sigma + log2(sigma)) i.e. H > tau!
    # Notice: (H/sigma) + log2(sigma) > (tau/sigma) + log2(sigma) <=> H > tau!
    # We keep the exact official lookahead update to match bit-for-bit.
    eps = 1e-12
    term = -top_p * torch.log2(top_p.clamp_min(eps))  # (B, k)
    cum_H = torch.cumsum(term, dim=-1)  # cum_H[:, j] = sum_{0..j} -p_r log2 p_r
    # Official loop: ind starts at 1; iteration m=0 appends idx[0], then adds top_p[1] to H, checks H > tau.
    # So idx[0] is ALWAYS kept. idx[m] (m>=1) is kept iff for all r in 0..m-1, cum_H[r+1] <= tau.
    # For the last token (m = k-1), official code actually hits IndexError if it never broke before k-1;
    # we safely clamp lookahead index to k-1.
    exceed = cum_H > tau.unsqueeze(-1)  # (B, k): exceed[:, j] means after including index j, H > tau
    # After iteration m (0-based), it checks exceed[:, min(m+1, k-1)].
    # So token m is included if NO previous iteration r < m triggered break.
    shifted = torch.zeros_like(exceed)
    if k > 1:
        shifted[:, 1:] = exceed[:, 1:]  # break after iter r checks exceed[:, r+1], preventing iter r+1!
    # Wait: in official code:
    # iter 0: append idx[0]; ind becomes 2; adds top_p[1] (so H = cum_H[1]); if cum_H[1] > tau: break (so idx[1] is NOT appended!)
    # iter 1: append idx[1]; ind becomes 3; adds top_p[2] (so H = cum_H[2]); if cum_H[2] > tau: break (so idx[2] is NOT appended!)
    # Thus idx[m] is kept iff all(cum_H[1..m] <= tau) for m >= 1, and idx[0] is ALWAYS kept!
    any_broken_before = torch.cummax(shifted.to(torch.int32), dim=-1).values.bool()
    keep_top = ~any_broken_before
    keep_top[:, 0] = True

    masked_top_p = torch.where(keep_top, top_p, torch.zeros_like(top_p))
    masked_top_p = masked_top_p / masked_top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(-1, top_i, masked_top_p)
    return out


def mix_distributions(
    post_logits: torch.Tensor,
    base_logits: torch.Tensor,
    method: str,
    temperature: float = 0.6,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Combine post-trained and base logits according to the selected dual-model method.

    Returns:
      probs: final sampling distribution (B, V)
      gate: per-item effective base weight lambda_t (B,)
      diag: diagnostic tensors (h_post, h_base, delta_h, d_js)
    """
    cfg = params or {}
    T = max(float(temperature), 1e-6)
    p_post = F.softmax(post_logits.float() / T, dim=-1)
    p_base = F.softmax(base_logits.float() / T, dim=-1)

    h_post = shannon_entropy_nats(p_post)
    h_base = shannon_entropy_nats(p_base)
    delta_h = (h_base - h_post).clamp_min(0.0)
    d_js = js_divergence_nats(p_base, p_post)
    diag = {"h_post": h_post, "h_base": h_base, "delta_h": delta_h, "d_js": d_js}

    base_min_p = float(cfg.get("base_min_p", 0.05))
    p_base_clean = apply_min_p_probs(base_logits, temperature=T, min_p=base_min_p)

    if method == "static_logit_mix":
        lam = torch.full((post_logits.shape[0],), float(cfg.get("lam", 0.30)), device=post_logits.device)
        lp = (1.0 - lam.unsqueeze(-1)) * F.log_softmax(post_logits.float() / T, dim=-1) + \
             lam.unsqueeze(-1) * F.log_softmax(base_logits.float() / T, dim=-1)
        return F.softmax(lp, dim=-1), lam, diag

    if method == "static_prob_mix":
        lam = torch.full((post_logits.shape[0],), float(cfg.get("lam", 0.30)), device=post_logits.device)
        probs = (1.0 - lam.unsqueeze(-1)) * p_post + lam.unsqueeze(-1) * p_base_clean
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return probs, lam, diag

    raise ValueError(f"Unsupported mixer {method}")


_BPE_SPACE_MAP_CACHE: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def get_bpe_space_maps(tokenizer: Any, vocab_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic (space_to_bare, bare_to_space) BPE token maps for step-0 chat/plain alignment.

    Maps every leading-space BPE token (' X', prefix '\\u0120') to the first token of bare 'X',
    and maps bare tokens 'X' back to '\\u0120X' (when in vocab) for Base KV-cache synchronization.
    """
    key = (id(tokenizer), int(vocab_size))
    if key in _BPE_SPACE_MAP_CACHE:
        return _BPE_SPACE_MAP_CACHE[key]
    space_to_bare = torch.arange(vocab_size, dtype=torch.long)
    bare_to_space = torch.arange(vocab_size, dtype=torch.long)
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        for tok_str, tid in vocab.items():
            if not isinstance(tid, int) or tid < 0 or tid >= vocab_size:
                continue
            if tok_str.startswith("\u0120") and len(tok_str) > 1:
                bare_str = tok_str[1:]
                if bare_str in vocab and isinstance(vocab[bare_str], int) and 0 <= vocab[bare_str] < vocab_size:
                    btid = vocab[bare_str]
                    space_to_bare[tid] = btid
                    bare_to_space[btid] = tid
                else:
                    try:
                        raw = tokenizer.decode([tid])
                        stripped = raw.lstrip(" ")
                        if stripped:
                            ids = tokenizer.encode(stripped, add_special_tokens=False)
                            if ids and 0 <= int(ids[0]) < vocab_size:
                                space_to_bare[tid] = int(ids[0])
                    except Exception:
                        pass
    _BPE_SPACE_MAP_CACHE[key] = (space_to_bare, bare_to_space)
    return space_to_bare, bare_to_space


def compute_tr_prefix_sr_probs(
    post_logits: torch.Tensor,
    base_logits: torch.Tensor,
    temperature: float = 0.6,
    params: Optional[Dict[str, Any]] = None,
    step: int = 0,
    space_to_bare: Optional[torch.Tensor] = None,
    traj_active: Optional[torch.Tensor] = None,
    locked_lam: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Blend the temperature-scaled distributions.

    The HP configuration projects only the gate input, disables the entropy
    factor and post-model floor, and locks the initial weight across the prefix.
    NoProbe also uses the entropy factor. See settings.json for each switch.
    """
    cfg = params or {}
    T = max(float(temperature), 1e-6)
    p_post_raw = F.softmax(post_logits.float(), dim=-1)
    p_base_raw = F.softmax(base_logits.float(), dim=-1)
    p_post_T = F.softmax(post_logits.float() / T, dim=-1)
    p_base_T = F.softmax(base_logits.float() / T, dim=-1)

    bpe_gate_only = bool(cfg.get("bpe_align_gate_only", False))
    if step == 0 and space_to_bare is not None and bool(cfg.get("bpe_align", True)):
        idx = space_to_bare.to(p_base_raw.device).unsqueeze(0).expand_as(p_base_raw)
        p_base_raw_al = torch.zeros_like(p_base_raw)
        p_base_raw_al.scatter_add_(-1, idx, p_base_raw)
        p_base_raw = p_base_raw_al
        if not bpe_gate_only:
            p_base_T_al = torch.zeros_like(p_base_T)
            p_base_T_al.scatter_add_(-1, idx, p_base_T)
            p_base_T = p_base_T_al

    h_post = shannon_entropy_nats(p_post_raw)
    h_base = shannon_entropy_nats(p_base_raw)
    d_js = js_divergence_nats(p_base_raw, p_post_raw)
    bc = torch.sqrt((p_post_raw * p_base_raw).clamp_min(0.0)).sum(dim=-1)

    lam_max = float(cfg.get("lambda_max", 0.35))
    tau_bc = float(cfg.get("tau_bc", 0.50))
    k_bc = float(cfg.get("k_bc", 12.0))
    tau_h = float(cfg.get("tau_h", 1.10))
    k_h = float(cfg.get("k_h", 4.0))
    g_cut = float(cfg.get("g_cut", 0.05))
    base_min_p = float(cfg.get("base_min_p", 0.05))
    eps_post = float(cfg.get("eps_post", 1e-3))

    if locked_lam is not None and step > 0:
        lam = locked_lam.to(p_post_raw.device).float()
        if traj_active is not None:
            lam = lam * traj_active.to(lam.device).float()
    else:
        bc_gate = torch.sigmoid(k_bc * (bc - tau_bc)) if bool(cfg.get("use_bc_gate", True)) else torch.ones_like(bc)
        h_gate = torch.sigmoid(k_h * (h_post - tau_h)) if bool(cfg.get("use_h_gate", True)) else torch.ones_like(h_post)
        g = bc_gate * h_gate
        if g_cut > 0.0:
            g = torch.where(g >= g_cut, g, torch.zeros_like(g))
        if traj_active is not None:
            g = g * traj_active.to(g.device).float()
        lam = lam_max * g

    # Intersect Base min-p plausibility with Post-support trust region
    b_max = p_base_T.max(dim=-1, keepdim=True).values
    mask_base = p_base_T >= (base_min_p * b_max)
    if eps_post > 0.0:
        p_max_raw = p_post_raw.max(dim=-1, keepdim=True).values
        mask_post = p_post_raw >= (eps_post * p_max_raw)
        mask = mask_base & mask_post
    else:
        mask = mask_base

    q_filt = torch.where(mask, p_base_T, torch.zeros_like(p_base_T))
    q_sum = q_filt.sum(dim=-1, keepdim=True)
    has_support = (q_sum.squeeze(-1) > 1e-12)
    lam = torch.where(has_support, lam, torch.zeros_like(lam))
    q_hat = torch.where(q_sum > 1e-12, q_filt / q_sum.clamp_min(1e-12), p_post_T)

    probs = (1.0 - lam.unsqueeze(-1)) * p_post_T + lam.unsqueeze(-1) * q_hat
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    diag = {"h_post": h_post, "h_base": h_base, "bc": bc, "d_js": d_js, "p_base_raw_al": p_base_raw}
    return probs, lam, diag


# ==============================================================================
# Model-forward helpers (handles multi-GPU device_map and LED hidden projections)
# ==============================================================================

def _first_device(model: Any) -> torch.device:
    if hasattr(model, "hf_device_map") and model.hf_device_map:
        first_val = next(iter(model.hf_device_map.values()))
        if isinstance(first_val, int):
            return torch.device(f"cuda:{first_val}")
        return torch.device(str(first_val))
    return next(model.parameters()).device


def _get_norm_and_head(model: Any):
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    head = getattr(model, "lm_head", None)
    if norm is None or head is None:
        raise RuntimeError("Cannot locate final norm and lm_head for LED decoding")
    return norm, head


def _sample_batch_gpu_rng(probs: torch.Tensor, rngs: Sequence[np.random.Generator]) -> torch.Tensor:
    """Vectorized GPU/CPU inverse-CDF multinomial draw using per-item 256-bit PCG64 RNG streams.

    Eliminates per-sequence full-vocab GPU->CPU copies (5-8x faster on H100) while preserving
    exact per-(item_id, seed) RNG determinism.
    """
    p = probs.detach().float().clamp_min(0.0)
    sums = p.sum(dim=-1, keepdim=True)
    valid = (sums > 0.0) & torch.isfinite(sums)
    p = torch.where(valid, p / sums.clamp_min(1e-12), torch.zeros_like(p))
    cdf = torch.cumsum(p, dim=-1)
    u_cpu = np.array([float(r.random()) for r in rngs], dtype=np.float32)
    u = torch.from_numpy(u_cpu).to(device=probs.device, dtype=torch.float32).unsqueeze(-1)
    idx = torch.searchsorted(cdf, u, right=True).squeeze(-1).clamp_max(p.shape[-1] - 1)
    # Fallback to argmax on any degenerate row
    argmax_idx = probs.detach().float().argmax(dim=-1)
    idx = torch.where(valid.squeeze(-1), idx, argmax_idx)
    return idx.to(dtype=torch.long, device="cpu")


def _mask_unmapped_vocab_slots(logits: torch.Tensor, valid_vocab_size: int) -> torch.Tensor:
    """Mask unmapped lm_head padding slots (>= tokenizer vocab size) to -inf."""
    if valid_vocab_size > 0 and logits.shape[-1] > valid_vocab_size:
        out = logits.clone()
        out[..., valid_vocab_size:] = float("-inf")
        return out
    return logits


def _collect_stop_token_ids(tokenizer: Any, model: Any) -> set:
    """Collect official EOS and chat end-of-turn stop IDs matching external/rl_replace/wrb/decoding/sampling.py."""
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    gen_cfg_eos = getattr(model.generation_config, "eos_token_id", None) if hasattr(model, "generation_config") else None
    if gen_cfg_eos is not None:
        if isinstance(gen_cfg_eos, (list, tuple)):
            eos_ids.update(int(x) for x in gen_cfg_eos)
        else:
            eos_ids.add(int(gen_cfg_eos))
    # Include official end-of-turn tokens (<|eot_id|>, <|im_end|>, <|endoftext|>) if present in vocab
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        for tok_str in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
            if tok_str in vocab:
                eos_ids.add(int(vocab[tok_str]))
    return eos_ids


def _expand_past_key_values(past_key_values: Any, n_samples: int):
    """Expand a 1-row prefilled KV cache cleanly to batch size n_samples."""
    if past_key_values is None or n_samples == 1:
        return past_key_values
    if hasattr(past_key_values, "batch_repeat_interleave"):
        past_key_values.batch_repeat_interleave(n_samples)
        return past_key_values
    # Legacy caches cannot safely expand multiple prompts with repeat().
    if past_key_values and past_key_values[0][0].shape[0] > 1:
        raise TypeError("Batched runs require a Transformers cache with batch_repeat_interleave.")
    return tuple(
        tuple(t.repeat(n_samples, *([1] * (t.dim() - 1))).contiguous() for t in layer)
        for layer in past_key_values
    )


def _select_past_key_values(past_key_values: Any, keep_idx: Sequence[int]):
    """Select active batch rows from a KV cache cleanly (supports HF DynamicCache & legacy tuples)."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "batch_select_indices"):
        dev = None
        if hasattr(past_key_values, "key_cache") and len(past_key_values.key_cache) > 0:
            dev = past_key_values.key_cache[0].device
        elif hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0 and getattr(past_key_values.layers[0], "keys", None) is not None:
            dev = past_key_values.layers[0].keys.device
        idx_t = torch.tensor(list(keep_idx), dtype=torch.long, device=dev) if dev is not None else torch.tensor(list(keep_idx), dtype=torch.long)
        past_key_values.batch_select_indices(idx_t)
        return past_key_values
    return tuple(
        tuple(
            t.index_select(0, torch.tensor(list(keep_idx), dtype=torch.long, device=t.device)).contiguous()
            for t in layer
        )
        for layer in past_key_values
    )


def get_mismatched_special_ids(
    post_tokenizer: Any,
    ref_tokenizer: Optional[Any] = None,
) -> List[int]:
    """Return token IDs that differ ONLY on reserved/special <...> control slots (>=128000, <=32 slots).

    Raises ValueError if any regular BPE text token (<128000) or non-special token differs.
    """
    if ref_tokenizer is None or not hasattr(post_tokenizer, "get_vocab") or not hasattr(ref_tokenizer, "get_vocab"):
        return []
    va = {idx: tok for tok, idx in post_tokenizer.get_vocab().items()}
    vb = {idx: tok for tok, idx in ref_tokenizer.get_vocab().items()}
    common_tok = min(len(va), len(vb))
    mismatches = [i for i in range(common_tok) if va.get(i) != vb.get(i)]
    if not mismatches:
        return []
    all_special_high = (
        len(mismatches) <= 32
        and min(mismatches) >= 128000
        and all(
            isinstance(va.get(i), str) and isinstance(vb.get(i), str)
            and va[i].startswith("<") and va[i].endswith(">")
            and vb[i].startswith("<") and vb[i].endswith(">")
            for i in mismatches
        )
    )
    if all_special_high:
        return mismatches
    sample = [(i, va.get(i), vb.get(i)) for i in mismatches[:5]]
    raise ValueError(
        f"Incompatible dual-model tokenizers: {len(mismatches)} token-ID mismatches in [0, {common_tok}): {sample}"
    )


def validate_pair_vocab(
    post_model: Any,
    ref_model: Any,
    post_tokenizer: Any,
    ref_tokenizer: Optional[Any] = None,
) -> int:
    """Explicitly validate token-ID semantics for dual-model decoding.

    Verifies 100% exact token-ID match across all BPE text tokens; allows <=32 renamed special/control
    slots (>=128000, e.g. DeepSeek-R1-Distill-Llama-8B <think>/<|User|> slots) which are masked in ref_logits.
    Returns common_vocab_size to use safely.
    """
    pv = getattr(getattr(post_model, "config", None), "vocab_size", None)
    rv = getattr(getattr(ref_model, "config", None), "vocab_size", None)
    if ref_tokenizer is not None and hasattr(post_tokenizer, "get_vocab") and hasattr(ref_tokenizer, "get_vocab"):
        get_mismatched_special_ids(post_tokenizer, ref_tokenizer)
    if pv is not None and rv is not None:
        if pv != rv:
            # Allow only when extra slots are strictly beyond common tokenizer vocab (e.g. Tulu-3 pad alignment)
            if ref_tokenizer is None or not hasattr(ref_tokenizer, "get_vocab"):
                raise ValueError(f"Dual-model vocab sizes differ ({pv} vs {rv}) without ref_tokenizer semantic check")
            common_tok = min(len(post_tokenizer.get_vocab()), len(ref_tokenizer.get_vocab()))
            if min(pv, rv) < common_tok:
                raise ValueError(f"Model lm_head size ({min(pv, rv)}) < common tokenizer size ({common_tok})")
            return common_tok
        return int(pv)
    return -1


def derive_item_rng(item_id: str, seed: int) -> np.random.Generator:
    """Derive deterministic PCG64 RNG stream from SHA-256(item_id, seed)."""
    key = f"topic10-v4:{item_id}:{int(seed)}".encode("utf-8")
    digest_int = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return np.random.default_rng(digest_int)


def _extract_led_layer_logits(
    post_out: Any,
    post_logits: torch.Tensor,
    norm_mod: Any,
    lm_head: Any,
    d: int,
    ln: int = 0,
) -> torch.Tensor:
    """Exact paper-faithful LED layer stack matching external/led/sglang_led_pkg/.../qwen2.py:337-357.

    Returns (B, d_eff, V) where index 0 is final norm'd logits (hs[n_layers]) and indices
    1..d_eff-1 are intermediate layer inputs hs[n_layers-2], hs[n_layers-3], ..., hs[n_layers-d]
    projected via lm_head directly when ln=0 (official run_benchmarks.py default) or via norm_mod+lm_head when ln=1.
    """
    hs = post_out.hidden_states  # tuple length n_layers + 1: hs[0]=embed, hs[i]=input to layer i, hs[n_layers]=final normed
    n_layers = len(hs) - 1
    d_eff = min(int(d), n_layers)
    head_dev = next(lm_head.parameters()).device
    norm_dev = next(norm_mod.parameters()).device
    layer_logits = [post_logits.float().to(head_dev)]
    # Match qwen2.py:337: `n_layers - d <= i < n_layers - 1`, inserted at index 0 -> descending order:
    # i = n_layers - 2, n_layers - 3, ..., n_layers - d_eff
    for layer_idx in range(n_layers - 2, n_layers - d_eff - 1, -1):
        if layer_idx < 0:
            break
        h_mid = hs[layer_idx][:, -1, :]
        if int(ln):
            h_mid = norm_mod(h_mid.to(norm_dev))
        layer_logits.append(lm_head(h_mid.to(head_dev)).float())
    return torch.stack(layer_logits, dim=1)  # (B, len(layer_logits), V)


# ==============================================================================
# Batched KV-cached generation for one prompt x n_samples (genuine shared prefill!)
# ==============================================================================

@torch.no_grad()
def generate_samples_for_prompt(
    post_model: Any,
    tokenizer: Any,
    prompt: str,
    seeds: Sequence[int],
    max_new_tokens: int,
    stop_strings: Sequence[str],
    method: str = "standard",
    temperature: float = 0.6,
    ref_model: Optional[Any] = None,
    ref_tokenizer: Optional[Any] = None,
    item_id: str = "",
    params: Optional[Dict[str, Any]] = None,
    ref_prompt: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Generate len(seeds) independent trajectories with genuine 1-row shared KV-cache prefill.

    Each trajectory i uses an independent deterministic RNG stream keyed by (item_id, seeds[i]),
    ensuring exact cross-arm seed alignment AND cross-question RNG independence.
    """
    cfg = params or {}
    n_samples = len(seeds)
    if n_samples == 0:
        return []

    if method == "prefix_mix":
        if ref_model is None:
            raise ValueError("Method 'prefix_mix' requires ref_model (Base/predecessor checkpoint)")
        validate_pair_vocab(post_model, ref_model, tokenizer, ref_tokenizer)
        horizon_max = int(cfg.get("horizon_max", 16))
        if bool(cfg.get("probe_stop_at_horizon", False)):
            probe_cap = min(int(max_new_tokens), horizon_max + 1)
            probe_list = generate_samples_for_prompt(
                post_model=post_model, tokenizer=tokenizer, prompt=prompt, seeds=seeds[:1],
                max_new_tokens=probe_cap, stop_strings=stop_strings, method="standard",
                temperature=temperature, item_id=item_id, params=cfg,
            )
            p_res = probe_list[0]
            is_short = (not bool(p_res["hit_cap"])) and (int(p_res["n_tokens"]) <= horizon_max)
            if is_short:
                outs = generate_samples_for_prompt(
                    post_model=post_model, tokenizer=tokenizer, prompt=prompt, seeds=seeds,
                    max_new_tokens=max_new_tokens, stop_strings=stop_strings, method="tr_prefix_sr",
                    temperature=temperature, ref_model=ref_model, ref_tokenizer=ref_tokenizer,
                    item_id=item_id, params=cfg, ref_prompt=ref_prompt,
                )
            else:
                outs = generate_samples_for_prompt(
                    post_model=post_model, tokenizer=tokenizer, prompt=prompt, seeds=seeds,
                    max_new_tokens=max_new_tokens, stop_strings=stop_strings, method="standard",
                    temperature=temperature, item_id=item_id, params=cfg,
                )
            outs[0]["probe_tokens"] = int(p_res["n_tokens"])
            outs[0]["probe_prompt_tokens"] = int(p_res["prompt_tokens"])
            return outs
        out0_list = generate_samples_for_prompt(
            post_model=post_model, tokenizer=tokenizer, prompt=prompt, seeds=seeds[:1],
            max_new_tokens=max_new_tokens, stop_strings=stop_strings, method="standard",
            temperature=temperature, item_id=item_id, params=cfg,
        )
        if n_samples <= 1:
            return out0_list
        if int(out0_list[0]["n_tokens"]) <= horizon_max:
            rest = generate_samples_for_prompt(
                post_model=post_model, tokenizer=tokenizer, prompt=prompt, seeds=seeds[1:],
                max_new_tokens=max_new_tokens, stop_strings=stop_strings, method="tr_prefix_sr",
                temperature=temperature, ref_model=ref_model, ref_tokenizer=ref_tokenizer,
                item_id=item_id, params=cfg, ref_prompt=ref_prompt,
            )
        else:
            rest = generate_samples_for_prompt(
                post_model=post_model, tokenizer=tokenizer, prompt=prompt, seeds=seeds[1:],
                max_new_tokens=max_new_tokens, stop_strings=stop_strings, method="standard",
                temperature=temperature, item_id=item_id, params=cfg,
            )
        return out0_list + rest

    dual_methods = {"rl_replace", "static_logit_mix", "static_prob_mix", "tr_prefix_sr"}
    is_dual = method in dual_methods
    common_vocab = -1
    if is_dual:
        if ref_model is None:
            raise ValueError(f"Method '{method}' requires ref_model (Base/predecessor checkpoint)")
        common_vocab = validate_pair_vocab(post_model, ref_model, tokenizer, ref_tokenizer)

    post_dev = _first_device(post_model)
    ref_dev = _first_device(ref_model) if ref_model is not None else None

    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    prompt_ids_1 = enc["input_ids"].to(post_dev)  # (1, L)
    prompt_len = int(prompt_ids_1.shape[1])

    eos_ids = _collect_stop_token_ids(tokenizer, post_model)
    valid_vocab_len = len(tokenizer.get_vocab()) if hasattr(tokenizer, "get_vocab") else -1
    if is_dual and ref_tokenizer is not None and hasattr(ref_tokenizer, "get_vocab"):
        valid_vocab_len = min(valid_vocab_len, len(ref_tokenizer.get_vocab())) if valid_vocab_len > 0 else len(ref_tokenizer.get_vocab())

    # Build per-(item_id, seed) deterministic PCG64 RNG streams
    rngs = [derive_item_rng(item_id, int(s)) for s in seeds]

    need_hidden = (method == "led")
    led_d = int(cfg.get("d", 8))
    led_k = int(cfg.get("k", 8))
    led_ln = int(cfg.get("ln", 0))
    led_do_exploit = bool(cfg.get("do_exploit", True))
    led_think_only = bool(cfg.get("think_only", True))
    led_think_end_str = str(cfg.get("think_end_str", "</think>"))
    in_think_phase = [True] * n_samples
    # The prefix kernel defaults to eight steps. Static mixtures use the configured limit.
    # unless prefix_steps is explicitly provided in params (supports single-variable ablations!).
    if method == "tr_prefix_sr":
        prefix_steps = int(cfg.get("prefix_steps", 8))
    elif "prefix_steps" in cfg and cfg["prefix_steps"] is not None:
        prefix_steps = int(cfg["prefix_steps"])
    else:
        prefix_steps = max_new_tokens

    # Genuine 1-row prefill -> expand KV cache to n_samples
    attn_post_1 = torch.ones_like(prompt_ids_1)
    post_prefill = post_model(
        input_ids=prompt_ids_1,
        attention_mask=attn_post_1,
        past_key_values=None,
        use_cache=True,
        output_hidden_states=need_hidden,
    )
    post_past = _expand_past_key_values(post_prefill.past_key_values, n_samples)
    attn_post = torch.ones((n_samples, prompt_len), dtype=attn_post_1.dtype, device=post_dev)

    ref_prefill = None
    ref_past = None
    attn_ref = None
    if is_dual and prefix_steps > 0:
        if ref_prompt is not None and ref_prompt != prompt:
            ref_tok_use = ref_tokenizer if ref_tokenizer is not None else tokenizer
            prompt_ref_1 = ref_tok_use(ref_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(ref_dev)
        else:
            prompt_ref_1 = prompt_ids_1.to(ref_dev)
        ref_prompt_len = int(prompt_ref_1.shape[1])
        attn_ref_1 = torch.ones_like(prompt_ref_1)
        ref_prefill = ref_model(
            input_ids=prompt_ref_1,
            attention_mask=attn_ref_1,
            past_key_values=None,
            use_cache=True,
        )
        ref_past = _expand_past_key_values(ref_prefill.past_key_values, n_samples)
        attn_ref = torch.ones((n_samples, ref_prompt_len), dtype=attn_ref_1.dtype, device=ref_dev)

    alive = [True] * n_samples
    gen_ids: List[List[int]] = [[] for _ in range(n_samples)]
    first_entropy: List[float] = [0.0] * n_samples
    first_base_entropy: List[Optional[float]] = [None] * n_samples
    first_d_js: List[Optional[float]] = [None] * n_samples
    ent_sums: List[float] = [0.0] * n_samples
    gate_sums: List[float] = [0.0] * n_samples
    gate_steps: List[int] = [0] * n_samples
    disagree_steps: List[int] = [0] * n_samples
    ref_forward_steps = 0
    post_forward_steps = 0
    hit_caps = [False] * n_samples
    stop_reasons = [""] * n_samples

    norm_mod, lm_head = _get_norm_and_head(post_model) if need_hidden else (None, None)
    cur_post = None
    cur_ref = None
    tr_bpe_needed = (method == "tr_prefix_sr" and ref_prompt is not None and prompt.endswith("\n") and not ref_prompt.endswith("\n"))
    tr_step0_lock = bool(cfg.get("step0_gate_lock", True))
    tr_lock_lam = bool(cfg.get("lock_lambda_from_step0", False))
    traj_ref_active = [True] * n_samples
    traj_locked_lam = [0.0] * n_samples
    mismatched_special_ids = get_mismatched_special_ids(tokenizer, ref_tokenizer) if is_dual else []
    tr_sp2bare, tr_bare2sp = (None, None)
    if tr_bpe_needed and is_dual:
        v_map = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else 0)
        if v_map > 0:
            tr_sp2bare, tr_bare2sp = get_bpe_space_maps(ref_tokenizer if ref_tokenizer is not None else tokenizer, v_map)

    for step in range(max_new_tokens):
        if step == 0:
            post_out = post_prefill
            post_logits = post_out.logits[:, -1, :].expand(n_samples, -1).contiguous()
            post_forward_steps += 1
        else:
            post_out = post_model(
                input_ids=cur_post,
                attention_mask=attn_post,
                past_key_values=post_past,
                use_cache=True,
                output_hidden_states=need_hidden,
            )
            post_past = post_out.past_key_values
            post_logits = post_out.logits[:, -1, :]
            post_forward_steps += 1

        use_ref_this_step = is_dual and (step < prefix_steps) and (step == 0 or ref_past is not None)
        base_logits = None
        if use_ref_this_step:
            if step == 0:
                base_logits = ref_prefill.logits[:, -1, :].to(post_logits.device).expand(n_samples, -1).contiguous()
                ref_prefill = None
                ref_forward_steps += 1
            else:
                ref_out = ref_model(
                    input_ids=cur_ref,
                    attention_mask=attn_ref,
                    past_key_values=ref_past,
                    use_cache=True,
                )
                ref_past = ref_out.past_key_values
                base_logits = ref_out.logits[:, -1, :].to(post_logits.device)
                ref_forward_steps += 1

        # Mask unmapped lm_head padding slots beyond tokenizer vocab
        post_logits = _mask_unmapped_vocab_slots(post_logits, valid_vocab_len)
        if base_logits is not None:
            base_logits = _mask_unmapped_vocab_slots(base_logits, valid_vocab_len)
            if mismatched_special_ids:
                base_logits = base_logits.clone()
                for msid in mismatched_special_ids:
                    if msid < base_logits.shape[-1]:
                        base_logits[:, msid] = float("-inf")

        # Raw post entropy at temperature=1.0 (unscaled model policy entropy in nats!)
        raw_p_post = F.softmax(post_logits.float(), dim=-1)
        step_h_post = shannon_entropy_nats(raw_p_post)

        # Select next tokens
        step_gate = torch.zeros(n_samples, device=post_logits.device)
        step_disagree = torch.zeros(n_samples, dtype=torch.bool, device=post_logits.device)

        if method == "standard" or (is_dual and not use_ref_this_step):
            T = max(float(temperature), 1e-6)
            top_p = float(cfg.get("top_p", 1.0))
            probs = apply_top_p_probs(post_logits, T, top_p)
            next_toks = _sample_batch_gpu_rng(probs, rngs)
        elif method == "min_p":
            probs = apply_min_p_probs(post_logits, temperature=temperature, min_p=float(cfg.get("min_p", 0.05)))
            next_toks = _sample_batch_gpu_rng(probs, rngs)
        elif method == "top_h":
            probs = apply_top_h_probs(
                post_logits,
                temperature=float(cfg.get("temperature", temperature)),
                top_n=int(cfg.get("top_n", 100)),
                alpha=float(cfg.get("alpha", 0.4)),
            )
            next_toks = _sample_batch_gpu_rng(probs, rngs)
        elif method == "led":
            # Exact paper-faithful LED layer stack (qwen2.py:337-357, ln=0 default per run_benchmarks.py:81)
            if step == 0:
                stacked_1 = _extract_led_layer_logits(post_out, post_out.logits[:, -1, :], norm_mod, lm_head, d=led_d, ln=led_ln)
                stacked = stacked_1.expand(n_samples, -1, -1).contiguous()
            else:
                stacked = _extract_led_layer_logits(post_out, post_logits, norm_mod, lm_head, d=led_d, ln=led_ln)
            stacked = _mask_unmapped_vocab_slots(stacked, valid_vocab_len)
            d_eff = int(stacked.shape[1])
            led_params = LatentDecodingParams(method="led", d=d_eff, k=led_k, ln=led_ln, do_exploit=led_do_exploit)
            toks_list = []
            for i in range(n_samples):
                seed_step = int(rngs[i].integers(0, 2**31 - 1))
                torch.manual_seed(seed_step)
                box = _LogitsBox(stacked[i : i + 1].cpu().clone())
                # Official think_only_mask: True before </think> (or unrestricted if think_only=False / no </think>)
                mask_val = (in_think_phase[i] if led_think_only else True)
                mask = torch.tensor([[mask_val]], dtype=torch.bool)
                tok = latent_exploration_decoding(
                    box, led_params, is_all_greedy=False,
                    temperatures=torch.tensor([float(temperature)]),
                    think_only_mask=mask,
                )
                toks_list.append(int(tok.item()))
            next_toks = torch.tensor(toks_list, dtype=torch.long)
        elif method == "rl_replace":
            v_use = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else min(post_logits.shape[-1], base_logits.shape[-1]))
            pl = post_logits[:, :v_use]
            bl = base_logits[:, :v_use]
            b_tok = bl.argmax(dim=-1).cpu()
            r_tok = pl.argmax(dim=-1).cpu()
            disagree = b_tok != r_tok
            step_disagree = disagree.to(post_logits.device)
            base_probs = apply_top_p_probs(bl, temperature=float(temperature), top_p=float(cfg.get("top_p", 0.95)))
            sampled_base = _sample_batch_gpu_rng(base_probs, rngs)
            forced_tok = r_tok if cfg.get("at_disagreement", "rl") == "rl" else b_tok
            next_toks = torch.where(disagree, forced_tok, sampled_base)
            step_gate = (~disagree).float().to(post_logits.device)
            if step == 0:
                raw_p_base = F.softmax(bl.float(), dim=-1)
                h_b0 = shannon_entropy_nats(raw_p_base)
                d_js0 = js_divergence_nats(raw_p_base, F.softmax(pl.float(), dim=-1))
                for i in range(n_samples):
                    first_base_entropy[i] = float(h_b0[i].item())
                    first_d_js[i] = float(d_js0[i].item())
        elif method == "tr_prefix_sr":
            v_use = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else min(post_logits.shape[-1], base_logits.shape[-1]))
            pl = post_logits[:, :v_use]
            bl = base_logits[:, :v_use]
            sp_map_use = tr_sp2bare[:v_use] if (step == 0 and tr_sp2bare is not None and len(tr_sp2bare) >= v_use) else None
            t_act = torch.tensor(traj_ref_active, dtype=torch.bool, device=pl.device) if (step > 0 and tr_step0_lock) else None
            t_llam = torch.tensor(traj_locked_lam, dtype=torch.float32, device=pl.device) if (step > 0 and tr_lock_lam) else None
            probs, step_gate, diag = compute_tr_prefix_sr_probs(
                pl, bl, temperature=temperature, params=cfg, step=step, space_to_bare=sp_map_use, traj_active=t_act, locked_lam=t_llam
            )
            step_disagree = (pl.argmax(dim=-1) != diag["p_base_raw_al"].argmax(dim=-1))
            if step == 0:
                h_b0 = diag["h_base"]
                d_js0 = diag["d_js"]
                for i in range(n_samples):
                    first_base_entropy[i] = float(h_b0[i].item())
                    first_d_js[i] = float(d_js0[i].item())
                    if tr_step0_lock:
                        traj_ref_active[i] = bool(step_gate[i].item() > 0.0)
                    if tr_lock_lam:
                        traj_locked_lam[i] = float(step_gate[i].item())
            next_toks = _sample_batch_gpu_rng(probs, rngs)
        else:
            v_use = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else min(post_logits.shape[-1], base_logits.shape[-1]))
            pl = post_logits[:, :v_use]
            bl = base_logits[:, :v_use]
            probs, step_gate, diag = mix_distributions(pl, bl, method=method, temperature=temperature, params=cfg)
            step_disagree = (pl.argmax(dim=-1) != bl.argmax(dim=-1))
            if step == 0:
                raw_p_base = F.softmax(bl.float(), dim=-1)
                h_b0 = shannon_entropy_nats(raw_p_base)
                d_js0 = js_divergence_nats(raw_p_base, F.softmax(pl.float(), dim=-1))
                for i in range(n_samples):
                    first_base_entropy[i] = float(h_b0[i].item())
                    first_d_js[i] = float(d_js0[i].item())
            next_toks = _sample_batch_gpu_rng(probs, rngs)

        if step == 0:
            post_prefill = None

        # Record step metrics & check stopping
        for i in range(n_samples):
            if not alive[i]:
                continue
            tid = int(next_toks[i].item())
            if step == 0:
                first_entropy[i] = float(step_h_post[i].item())
            ent_sums[i] += float(step_h_post[i].item())
            gate_sums[i] += float(step_gate[i].item())
            gate_steps[i] += 1
            if bool(step_disagree[i].item()):
                disagree_steps[i] += 1

            if tid in eos_ids:
                alive[i] = False
                stop_reasons[i] = "eos"
                continue

            gen_ids[i].append(tid)
            if stop_strings or (method == "led" and led_think_only and in_think_phase[i]):
                dec_txt = tokenizer.decode(gen_ids[i], skip_special_tokens=True)
                if method == "led" and led_think_only and in_think_phase[i] and led_think_end_str in dec_txt:
                    in_think_phase[i] = False
                for ss in stop_strings:
                    if ss in dec_txt:
                        alive[i] = False
                        stop_reasons[i] = f"stop:{repr(ss)}"
                        break

        if not any(alive):
            break

        next_tok_post = next_toks.to(post_dev).unsqueeze(-1)
        cur_post = next_tok_post
        attn_post = torch.cat([attn_post, torch.ones((n_samples, 1), dtype=attn_post.dtype, device=post_dev)], dim=-1)

        if is_dual and (step + 1) < prefix_steps and ref_past is not None:
            if method == "tr_prefix_sr" and tr_step0_lock and not any(traj_ref_active[i] and alive[i] for i in range(n_samples)):
                ref_past = None
            else:
                ref_toks_in = next_toks
                if step == 0 and tr_bpe_needed and tr_bare2sp is not None and bool(cfg.get("bpe_align", True)) and not bool(cfg.get("bpe_align_gate_only", False)):
                    m_len = len(tr_bare2sp)
                    ref_toks_in = torch.tensor([int(tr_bare2sp[int(t)].item()) if 0 <= int(t) < m_len else int(t) for t in next_toks.tolist()], dtype=torch.long)
                cur_ref = ref_toks_in.to(ref_dev).unsqueeze(-1)
                attn_ref = torch.cat([attn_ref, torch.ones((n_samples, 1), dtype=attn_ref.dtype, device=ref_dev)], dim=-1)
        elif is_dual and (step + 1) == prefix_steps:
            ref_past = None

    results = []
    for i in range(n_samples):
        if alive[i]:
            hit_caps[i] = True
            stop_reasons[i] = "max_new_tokens"
        raw_text = tokenizer.decode(gen_ids[i], skip_special_tokens=True)
        # Trim at first stop string occurrence
        trimmed = raw_text
        for ss in stop_strings:
            pos = trimmed.find(ss)
            if pos != -1:
                trimmed = trimmed[:pos]
        n_tok = len(gen_ids[i])
        results.append({
            "seed": int(seeds[i]),
            "text": trimmed,
            "raw_text": raw_text,
            "n_tokens": n_tok,
            "prompt_tokens": prompt_len,
            "hit_cap": hit_caps[i],
            "stop_reason": stop_reasons[i],
            "first_entropy_nats": round(first_entropy[i], 6),
            "first_base_entropy_nats": round(first_base_entropy[i], 6) if first_base_entropy[i] is not None else None,
            "first_d_js_nats": round(first_d_js[i], 6) if first_d_js[i] is not None else None,
            "mean_entropy_nats": round(ent_sums[i] / max(1, gate_steps[i]), 6),
            "mean_gate": round(gate_sums[i] / max(1, gate_steps[i]), 6),
            "disagree_rate": round(disagree_steps[i] / max(1, gate_steps[i]), 6),
            "post_forward_steps": post_forward_steps,
            "ref_forward_steps": ref_forward_steps,
        })
    return results


# ==============================================================================
# Multi-prompt left-padded batched KV-cached generation (4-6x faster on H100 80GB)
# ==============================================================================

@torch.no_grad()
def generate_samples_for_batch(
    post_model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    item_ids: Sequence[str],
    seeds: Sequence[int],
    max_new_tokens: int,
    stop_strings: Sequence[str],
    method: str = "standard",
    temperature: float = 0.6,
    ref_model: Optional[Any] = None,
    ref_tokenizer: Optional[Any] = None,
    params: Optional[Dict[str, Any]] = None,
    ref_prompts: Optional[Sequence[str]] = None,
) -> List[List[Dict[str, Any]]]:
    """Generate len(seeds) independent trajectories for M prompts simultaneously with left-padded KV caching.

    Uses exact per-(item_id, seed) PCG64 RNG streams and explicit position_ids so results match
    single-prompt generation while utilizing H100 80GB memory bandwidth cleanly.
    """
    m_prompts = len(prompts)
    if m_prompts == 0:
        return []
    if m_prompts == 1:
        return [generate_samples_for_prompt(
            post_model=post_model,
            tokenizer=tokenizer,
            prompt=prompts[0],
            seeds=seeds,
            max_new_tokens=max_new_tokens,
            stop_strings=stop_strings,
            method=method,
            temperature=temperature,
            ref_model=ref_model,
            ref_tokenizer=ref_tokenizer,
            item_id=item_ids[0],
            params=params,
            ref_prompt=(ref_prompts[0] if ref_prompts is not None else None),
        )]

    cfg = params or {}
    n_samples = len(seeds)
    if n_samples == 0:
        return [[] for _ in range(m_prompts)]

    if method == "prefix_mix":
        if ref_model is None:
            raise ValueError("Method 'prefix_mix' requires ref_model")
        validate_pair_vocab(post_model, ref_model, tokenizer, ref_tokenizer)
        horizon_max = int(cfg.get("horizon_max", 16))
        if bool(cfg.get("probe_stop_at_horizon", False)):
            probe_cap = min(int(max_new_tokens), horizon_max + 1)
            probe_batch = generate_samples_for_batch(
                post_model=post_model, tokenizer=tokenizer, prompts=prompts, item_ids=item_ids,
                seeds=seeds[:1], max_new_tokens=probe_cap, stop_strings=stop_strings,
                method="standard", temperature=temperature, params=cfg,
            )
            active_idx = [
                m for m in range(m_prompts)
                if (not bool(probe_batch[m][0]["hit_cap"])) and (int(probe_batch[m][0]["n_tokens"]) <= horizon_max)
            ]
            inactive_idx = [m for m in range(m_prompts) if m not in set(active_idx)]
            grouped_out: List[List[Dict[str, Any]]] = [[] for _ in range(m_prompts)]
            extra_std_tokens = [0] * m_prompts
            extra_std_prompt_tokens = [0] * m_prompts
            if inactive_idx:
                # Batch-invariant STD execution: preserve full m_prompts batch geometry so BF16 cuBLAS/SDPA
                # numerics on inactive (long-horizon) prompts are 100% bit-for-bit identical to standalone STD.
                std_full = generate_samples_for_batch(
                    post_model=post_model, tokenizer=tokenizer,
                    prompts=prompts, item_ids=item_ids,
                    seeds=seeds, max_new_tokens=max_new_tokens, stop_strings=stop_strings,
                    method="standard", temperature=temperature, params=cfg,
                )
                for m in inactive_idx:
                    grouped_out[m] = std_full[m]
                for m in active_idx:
                    extra_std_tokens[m] = sum(int(r["n_tokens"]) for r in std_full[m])
                    extra_std_prompt_tokens[m] = int(std_full[m][0]["prompt_tokens"])
            if active_idx:
                act_outs = generate_samples_for_batch(
                    post_model=post_model, tokenizer=tokenizer,
                    prompts=[prompts[m] for m in active_idx],
                    item_ids=[item_ids[m] for m in active_idx],
                    seeds=seeds, max_new_tokens=max_new_tokens, stop_strings=stop_strings,
                    method="tr_prefix_sr", temperature=temperature, ref_model=ref_model, ref_tokenizer=ref_tokenizer,
                    params=cfg,
                    ref_prompts=([ref_prompts[m] for m in active_idx] if ref_prompts is not None else None),
                )
                for m, res_list in zip(active_idx, act_outs):
                    grouped_out[m] = res_list
            for m in range(m_prompts):
                grouped_out[m][0]["probe_tokens"] = int(probe_batch[m][0]["n_tokens"]) + extra_std_tokens[m]
                grouped_out[m][0]["probe_prompt_tokens"] = int(probe_batch[m][0]["prompt_tokens"]) + extra_std_prompt_tokens[m]
            return grouped_out
        out0_batch = generate_samples_for_batch(
            post_model=post_model, tokenizer=tokenizer, prompts=prompts, item_ids=item_ids,
            seeds=seeds[:1], max_new_tokens=max_new_tokens, stop_strings=stop_strings,
            method="standard", temperature=temperature, params=cfg,
        )
        if n_samples <= 1:
            return out0_batch
        active_idx = [m for m in range(m_prompts) if int(out0_batch[m][0]["n_tokens"]) <= horizon_max]
        inactive_idx = [m for m in range(m_prompts) if int(out0_batch[m][0]["n_tokens"]) > horizon_max]
        grouped_out: List[List[Dict[str, Any]]] = [[out0_batch[m][0]] for m in range(m_prompts)]
        if inactive_idx:
            inact_rest = generate_samples_for_batch(
                post_model=post_model, tokenizer=tokenizer,
                prompts=[prompts[m] for m in inactive_idx],
                item_ids=[item_ids[m] for m in inactive_idx],
                seeds=seeds[1:], max_new_tokens=max_new_tokens, stop_strings=stop_strings,
                method="standard", temperature=temperature, params=cfg,
            )
            for m, res_list in zip(inactive_idx, inact_rest):
                grouped_out[m].extend(res_list)
        if active_idx:
            act_rest = generate_samples_for_batch(
                post_model=post_model, tokenizer=tokenizer,
                prompts=[prompts[m] for m in active_idx],
                item_ids=[item_ids[m] for m in active_idx],
                seeds=seeds[1:], max_new_tokens=max_new_tokens, stop_strings=stop_strings,
                method="tr_prefix_sr", temperature=temperature, ref_model=ref_model, ref_tokenizer=ref_tokenizer,
                params=cfg,
                ref_prompts=([ref_prompts[m] for m in active_idx] if ref_prompts is not None else None),
            )
            for m, res_list in zip(active_idx, act_rest):
                grouped_out[m].extend(res_list)
        return grouped_out

    B = m_prompts * n_samples

    dual_methods = {"rl_replace", "static_logit_mix", "static_prob_mix", "tr_prefix_sr"}
    is_dual = method in dual_methods
    common_vocab = -1
    if is_dual:
        if ref_model is None:
            raise ValueError(f"Method '{method}' requires ref_model")
        common_vocab = validate_pair_vocab(post_model, ref_model, tokenizer, ref_tokenizer)

    post_dev = _first_device(post_model)
    ref_dev = _first_device(ref_model) if ref_model is not None else None

    eos_ids = _collect_stop_token_ids(tokenizer, post_model)
    valid_vocab_len = len(tokenizer.get_vocab()) if hasattr(tokenizer, "get_vocab") else -1
    if is_dual and ref_tokenizer is not None and hasattr(ref_tokenizer, "get_vocab"):
        valid_vocab_len = min(valid_vocab_len, len(ref_tokenizer.get_vocab())) if valid_vocab_len > 0 else len(ref_tokenizer.get_vocab())

    # Safe pad_id: must be strictly within both post and ref embedding tables
    max_safe_vocab = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else 10**9)
    if is_dual and ref_model is not None and getattr(getattr(ref_model, "config", None), "vocab_size", None):
        max_safe_vocab = min(max_safe_vocab, int(ref_model.config.vocab_size))
    pad_id = tokenizer.pad_token_id
    if pad_id is None or int(pad_id) >= max_safe_vocab or int(pad_id) < 0:
        fallback_eos = tokenizer.eos_token_id
        if isinstance(fallback_eos, (list, tuple)):
            fallback_eos = fallback_eos[0]
        pad_id = int(fallback_eos) if (fallback_eos is not None and 0 <= int(fallback_eos) < max_safe_vocab) else 0
    pad_id = int(pad_id)

    enc_list = [tokenizer(p, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for p in prompts]
    prompt_lens = [int(t.shape[0]) for t in enc_list]
    max_p_len = max(prompt_lens)

    prompt_ids_m = torch.full((m_prompts, max_p_len), pad_id, dtype=torch.long, device=post_dev)
    attn_m = torch.zeros((m_prompts, max_p_len), dtype=torch.long, device=post_dev)
    for m_idx, t in enumerate(enc_list):
        L = int(t.shape[0])
        prompt_ids_m[m_idx, max_p_len - L :] = t.to(post_dev)
        attn_m[m_idx, max_p_len - L :] = 1
    pos_m = (attn_m.cumsum(dim=-1) - 1).clamp_min(0)

    # Flat index b = m_idx * n_samples + s_idx
    rngs = [derive_item_rng(item_ids[m_idx], int(seeds[s_idx])) for m_idx in range(m_prompts) for s_idx in range(n_samples)]
    prompt_lens_b = [prompt_lens[m_idx] for m_idx in range(m_prompts) for _ in range(n_samples)]

    need_hidden = (method == "led")
    led_d = int(cfg.get("d", 8))
    led_k = int(cfg.get("k", 8))
    led_ln = int(cfg.get("ln", 0))
    led_do_exploit = bool(cfg.get("do_exploit", True))
    led_think_only = bool(cfg.get("think_only", True))
    led_think_end_str = str(cfg.get("think_end_str", "</think>"))
    in_think_phase = [True] * B

    if method == "tr_prefix_sr":
        prefix_steps = int(cfg.get("prefix_steps", 8))
    elif "prefix_steps" in cfg and cfg["prefix_steps"] is not None:
        prefix_steps = int(cfg["prefix_steps"])
    else:
        prefix_steps = max_new_tokens

    # M-row prefill -> repeat_interleave to B = M * n_samples
    post_prefill = post_model(
        input_ids=prompt_ids_m,
        attention_mask=attn_m,
        position_ids=pos_m,
        past_key_values=None,
        use_cache=True,
        output_hidden_states=need_hidden,
    )
    post_past = _expand_past_key_values(post_prefill.past_key_values, n_samples)
    attn_post = attn_m.repeat_interleave(n_samples, dim=0)
    next_pos_post = torch.tensor(prompt_lens_b, dtype=torch.long, device=post_dev).unsqueeze(-1)

    ref_prefill = None
    ref_past = None
    attn_ref = None
    next_pos_ref = None
    if is_dual and prefix_steps > 0:
        if ref_prompts is not None:
            ref_tok_use = ref_tokenizer if ref_tokenizer is not None else tokenizer
            ref_enc_list = [ref_tok_use(rp, return_tensors="pt", add_special_tokens=False)["input_ids"][0] for rp in ref_prompts]
            ref_lens = [int(t.shape[0]) for t in ref_enc_list]
            max_r_len = max(ref_lens)
            ref_ids_m = torch.full((m_prompts, max_r_len), pad_id, dtype=torch.long, device=ref_dev)
            ref_attn_m = torch.zeros((m_prompts, max_r_len), dtype=torch.long, device=ref_dev)
            for m_idx, t in enumerate(ref_enc_list):
                L = int(t.shape[0])
                ref_ids_m[m_idx, max_r_len - L :] = t.to(ref_dev)
                ref_attn_m[m_idx, max_r_len - L :] = 1
            ref_pos_m = (ref_attn_m.cumsum(dim=-1) - 1).clamp_min(0)
            ref_lens_b = [ref_lens[m_idx] for m_idx in range(m_prompts) for _ in range(n_samples)]
        else:
            ref_ids_m = prompt_ids_m.to(ref_dev)
            ref_attn_m = attn_m.to(ref_dev)
            ref_pos_m = pos_m.to(ref_dev)
            ref_lens_b = prompt_lens_b
        ref_prefill = ref_model(
            input_ids=ref_ids_m,
            attention_mask=ref_attn_m,
            position_ids=ref_pos_m,
            past_key_values=None,
            use_cache=True,
        )
        ref_past = _expand_past_key_values(ref_prefill.past_key_values, n_samples)
        attn_ref = ref_attn_m.repeat_interleave(n_samples, dim=0)
        next_pos_ref = torch.tensor(ref_lens_b, dtype=torch.long, device=ref_dev).unsqueeze(-1)

    alive = [True] * B
    active_orig: List[int] = list(range(B))
    active_rngs = [rngs[i] for i in active_orig]
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    first_entropy: List[float] = [0.0] * B
    first_base_entropy: List[Optional[float]] = [None] * B
    first_d_js: List[Optional[float]] = [None] * B
    ent_sums: List[float] = [0.0] * B
    gate_sums: List[float] = [0.0] * B
    gate_steps: List[int] = [0] * B
    disagree_steps: List[int] = [0] * B
    seq_post_steps: List[int] = [0] * B
    seq_ref_steps: List[int] = [0] * B
    hit_caps = [False] * B
    stop_reasons = [""] * B

    norm_mod, lm_head = _get_norm_and_head(post_model) if need_hidden else (None, None)
    cur_post = None
    cur_ref = None
    tr_bpe_needed_b = [
        (method == "tr_prefix_sr" and ref_prompts is not None and prompts[m_idx].endswith("\n") and not ref_prompts[m_idx].endswith("\n"))
        for m_idx in range(m_prompts) for _ in range(n_samples)
    ]
    tr_any_bpe = any(tr_bpe_needed_b)
    tr_step0_lock = bool(cfg.get("step0_gate_lock", True))
    tr_lock_lam = bool(cfg.get("lock_lambda_from_step0", False))
    traj_ref_active_b = [True] * B
    traj_locked_lam_b = [0.0] * B
    mismatched_special_ids_b = get_mismatched_special_ids(tokenizer, ref_tokenizer) if is_dual else []
    tr_sp2bare_b, tr_bare2sp_b = (None, None)
    if tr_any_bpe and is_dual:
        v_map = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else 0)
        if v_map > 0:
            tr_sp2bare_b, tr_bare2sp_b = get_bpe_space_maps(ref_tokenizer if ref_tokenizer is not None else tokenizer, v_map)

    for step in range(max_new_tokens):
        B_cur = len(active_orig)
        if step == 0:
            post_out = post_prefill
            post_logits = post_out.logits[:, -1, :].repeat_interleave(n_samples, dim=0).contiguous()
        else:
            post_out = post_model(
                input_ids=cur_post,
                attention_mask=attn_post,
                position_ids=next_pos_post,
                past_key_values=post_past,
                use_cache=True,
                output_hidden_states=need_hidden,
            )
            post_past = post_out.past_key_values
            post_logits = post_out.logits[:, -1, :]
            next_pos_post = next_pos_post + 1
        for orig in active_orig:
            seq_post_steps[orig] += 1

        use_ref_this_step = is_dual and (step < prefix_steps) and (step == 0 or ref_past is not None)
        base_logits = None
        if use_ref_this_step:
            if step == 0:
                base_logits = ref_prefill.logits[:, -1, :].to(post_logits.device).repeat_interleave(n_samples, dim=0).contiguous()
                ref_prefill = None
            else:
                ref_out = ref_model(
                    input_ids=cur_ref,
                    attention_mask=attn_ref,
                    position_ids=next_pos_ref,
                    past_key_values=ref_past,
                    use_cache=True,
                )
                ref_past = ref_out.past_key_values
                base_logits = ref_out.logits[:, -1, :].to(post_logits.device)
                next_pos_ref = next_pos_ref + 1
            for orig in active_orig:
                seq_ref_steps[orig] += 1

        post_logits = _mask_unmapped_vocab_slots(post_logits, valid_vocab_len)
        if base_logits is not None:
            base_logits = _mask_unmapped_vocab_slots(base_logits, valid_vocab_len)
            if mismatched_special_ids_b:
                base_logits = base_logits.clone()
                for msid in mismatched_special_ids_b:
                    if msid < base_logits.shape[-1]:
                        base_logits[:, msid] = float("-inf")

        raw_p_post = F.softmax(post_logits.float(), dim=-1)
        step_h_post = shannon_entropy_nats(raw_p_post)

        step_gate = torch.zeros(B_cur, device=post_logits.device)
        step_disagree = torch.zeros(B_cur, dtype=torch.bool, device=post_logits.device)

        if method == "standard" or (is_dual and not use_ref_this_step):
            T = max(float(temperature), 1e-6)
            top_p = float(cfg.get("top_p", 1.0))
            probs = apply_top_p_probs(post_logits, T, top_p)
            next_toks = _sample_batch_gpu_rng(probs, active_rngs)
        elif method == "min_p":
            probs = apply_min_p_probs(post_logits, temperature=temperature, min_p=float(cfg.get("min_p", 0.05)))
            next_toks = _sample_batch_gpu_rng(probs, active_rngs)
        elif method == "top_h":
            probs = apply_top_h_probs(
                post_logits,
                temperature=float(cfg.get("temperature", temperature)),
                top_n=int(cfg.get("top_n", 100)),
                alpha=float(cfg.get("alpha", 0.4)),
            )
            next_toks = _sample_batch_gpu_rng(probs, active_rngs)
        elif method == "led":
            if step == 0:
                stacked_m = _extract_led_layer_logits(post_out, post_out.logits[:, -1, :], norm_mod, lm_head, d=led_d, ln=led_ln)
                stacked = stacked_m.repeat_interleave(n_samples, dim=0).contiguous()
            else:
                stacked = _extract_led_layer_logits(post_out, post_logits, norm_mod, lm_head, d=led_d, ln=led_ln)
            stacked = _mask_unmapped_vocab_slots(stacked, valid_vocab_len)
            d_eff = int(stacked.shape[1])
            led_params = LatentDecodingParams(method="led", d=d_eff, k=led_k, ln=led_ln, do_exploit=led_do_exploit)
            toks_list = []
            for j, orig in enumerate(active_orig):
                seed_step = int(rngs[orig].integers(0, 2**31 - 1))
                torch.manual_seed(seed_step)
                box = _LogitsBox(stacked[j : j + 1].cpu().clone())
                mask_val = (in_think_phase[orig] if led_think_only else True)
                mask = torch.tensor([[mask_val]], dtype=torch.bool)
                tok = latent_exploration_decoding(
                    box, led_params, is_all_greedy=False,
                    temperatures=torch.tensor([float(temperature)]),
                    think_only_mask=mask,
                )
                toks_list.append(int(tok.item()))
            next_toks = torch.tensor(toks_list, dtype=torch.long)
        elif method == "rl_replace":
            v_use = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else min(post_logits.shape[-1], base_logits.shape[-1]))
            pl = post_logits[:, :v_use]
            bl = base_logits[:, :v_use]
            b_tok = bl.argmax(dim=-1).cpu()
            r_tok = pl.argmax(dim=-1).cpu()
            disagree = b_tok != r_tok
            step_disagree = disagree.to(post_logits.device)
            base_probs = apply_top_p_probs(bl, temperature=float(temperature), top_p=float(cfg.get("top_p", 0.95)))
            sampled_base = _sample_batch_gpu_rng(base_probs, active_rngs)
            forced_tok = r_tok if cfg.get("at_disagreement", "rl") == "rl" else b_tok
            next_toks = torch.where(disagree, forced_tok, sampled_base)
            step_gate = (~disagree).float().to(post_logits.device)
            if step == 0:
                raw_p_base = F.softmax(bl.float(), dim=-1)
                h_b0 = shannon_entropy_nats(raw_p_base)
                d_js0 = js_divergence_nats(raw_p_base, F.softmax(pl.float(), dim=-1))
                for j, orig in enumerate(active_orig):
                    first_base_entropy[orig] = float(h_b0[j].item())
                    first_d_js[orig] = float(d_js0[j].item())
        elif method == "tr_prefix_sr":
            v_use = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else min(post_logits.shape[-1], base_logits.shape[-1]))
            pl = post_logits[:, :v_use]
            bl = base_logits[:, :v_use]
            sp_map_use = tr_sp2bare_b[:v_use] if (step == 0 and tr_any_bpe and tr_sp2bare_b is not None and len(tr_sp2bare_b) >= v_use) else None
            t_act = torch.tensor([traj_ref_active_b[orig] for orig in active_orig], dtype=torch.bool, device=pl.device) if (step > 0 and tr_step0_lock) else None
            t_llam = torch.tensor([traj_locked_lam_b[orig] for orig in active_orig], dtype=torch.float32, device=pl.device) if (step > 0 and tr_lock_lam) else None
            probs, step_gate, diag = compute_tr_prefix_sr_probs(
                pl, bl, temperature=temperature, params=cfg, step=step, space_to_bare=sp_map_use, traj_active=t_act, locked_lam=t_llam
            )
            step_disagree = (pl.argmax(dim=-1) != diag["p_base_raw_al"].argmax(dim=-1))
            if step == 0:
                h_b0 = diag["h_base"]
                d_js0 = diag["d_js"]
                for j, orig in enumerate(active_orig):
                    first_base_entropy[orig] = float(h_b0[j].item())
                    first_d_js[orig] = float(d_js0[j].item())
                    if tr_step0_lock:
                        traj_ref_active_b[orig] = bool(step_gate[j].item() > 0.0)
                    if tr_lock_lam:
                        traj_locked_lam_b[orig] = float(step_gate[j].item())
            next_toks = _sample_batch_gpu_rng(probs, active_rngs)
        else:
            v_use = valid_vocab_len if valid_vocab_len > 0 else (common_vocab if common_vocab > 0 else min(post_logits.shape[-1], base_logits.shape[-1]))
            pl = post_logits[:, :v_use]
            bl = base_logits[:, :v_use]
            probs, step_gate, diag = mix_distributions(pl, bl, method=method, temperature=temperature, params=cfg)
            step_disagree = (pl.argmax(dim=-1) != bl.argmax(dim=-1))
            if step == 0:
                raw_p_base = F.softmax(bl.float(), dim=-1)
                h_b0 = shannon_entropy_nats(raw_p_base)
                d_js0 = js_divergence_nats(raw_p_base, F.softmax(pl.float(), dim=-1))
                for j, orig in enumerate(active_orig):
                    first_base_entropy[orig] = float(h_b0[j].item())
                    first_d_js[orig] = float(d_js0[j].item())
            next_toks = _sample_batch_gpu_rng(probs, active_rngs)

        if step == 0:
            post_prefill = None

        keep_local: List[int] = []
        for j, orig in enumerate(active_orig):
            tid = int(next_toks[j].item())
            if step == 0:
                first_entropy[orig] = float(step_h_post[j].item())
            ent_sums[orig] += float(step_h_post[j].item())
            gate_sums[orig] += float(step_gate[j].item())
            gate_steps[orig] += 1
            if bool(step_disagree[j].item()):
                disagree_steps[orig] += 1

            if tid in eos_ids:
                alive[orig] = False
                stop_reasons[orig] = "eos"
                continue

            gen_ids[orig].append(tid)
            if stop_strings or (method == "led" and led_think_only and in_think_phase[orig]):
                dec_txt = tokenizer.decode(gen_ids[orig], skip_special_tokens=True)
                if method == "led" and led_think_only and in_think_phase[orig] and led_think_end_str in dec_txt:
                    in_think_phase[orig] = False
                for ss in stop_strings:
                    if ss in dec_txt:
                        alive[orig] = False
                        stop_reasons[orig] = f"stop:{repr(ss)}"
                        break
            if alive[orig]:
                keep_local.append(j)

        if not keep_local:
            break

        cur_post = next_toks.to(post_dev).unsqueeze(-1)
        attn_post = torch.cat([attn_post, torch.ones((B_cur, 1), dtype=attn_post.dtype, device=post_dev)], dim=-1)

        keep_ref_next = is_dual and (step + 1) < prefix_steps and ref_past is not None
        if keep_ref_next and method == "tr_prefix_sr" and tr_step0_lock:
            if not any(traj_ref_active_b[active_orig[j]] for j in keep_local):
                ref_past = None
                keep_ref_next = False
        if keep_ref_next:
            ref_toks_in = next_toks
            if step == 0 and tr_any_bpe and tr_bare2sp_b is not None and bool(cfg.get("bpe_align", True)) and not bool(cfg.get("bpe_align_gate_only", False)):
                m_len = len(tr_bare2sp_b)
                ref_toks_in = torch.tensor([
                    int(tr_bare2sp_b[int(t)].item()) if (tr_bpe_needed_b[active_orig[j]] and 0 <= int(t) < m_len) else int(t)
                    for j, t in enumerate(next_toks.tolist())
                ], dtype=torch.long)
            cur_ref = ref_toks_in.to(ref_dev).unsqueeze(-1)
            attn_ref = torch.cat([attn_ref, torch.ones((B_cur, 1), dtype=attn_ref.dtype, device=ref_dev)], dim=-1)
        elif is_dual and (step + 1) == prefix_steps:
            ref_past = None

        # Dynamic active-sequence compaction: immediately drop finished trajectories from KV cache
        if len(keep_local) < B_cur:
            keep_t_post = torch.tensor(keep_local, dtype=torch.long, device=post_dev)
            cur_post = cur_post.index_select(0, keep_t_post)
            attn_post = attn_post.index_select(0, keep_t_post)
            next_pos_post = next_pos_post.index_select(0, keep_t_post)
            post_past = _select_past_key_values(post_past, keep_local)
            if keep_ref_next and ref_past is not None:
                keep_t_ref = torch.tensor(keep_local, dtype=torch.long, device=ref_dev)
                cur_ref = cur_ref.index_select(0, keep_t_ref)
                attn_ref = attn_ref.index_select(0, keep_t_ref)
                next_pos_ref = next_pos_ref.index_select(0, keep_t_ref)
                ref_past = _select_past_key_values(ref_past, keep_local)
            active_orig = [active_orig[j] for j in keep_local]
            active_rngs = [rngs[orig] for orig in active_orig]

    grouped: List[List[Dict[str, Any]]] = [[] for _ in range(m_prompts)]
    for m_idx in range(m_prompts):
        for s_idx in range(n_samples):
            i = m_idx * n_samples + s_idx
            if alive[i]:
                hit_caps[i] = True
                stop_reasons[i] = "max_new_tokens"
            raw_text = tokenizer.decode(gen_ids[i], skip_special_tokens=True)
            trimmed = raw_text
            for ss in stop_strings:
                pos = trimmed.find(ss)
                if pos != -1:
                    trimmed = trimmed[:pos]
            grouped[m_idx].append({
                "seed": int(seeds[s_idx]),
                "text": trimmed,
                "raw_text": raw_text,
                "n_tokens": len(gen_ids[i]),
                "prompt_tokens": prompt_lens[m_idx],
                "hit_cap": hit_caps[i],
                "stop_reason": stop_reasons[i],
                "first_entropy_nats": round(first_entropy[i], 6),
                "first_base_entropy_nats": round(first_base_entropy[i], 6) if first_base_entropy[i] is not None else None,
                "first_d_js_nats": round(first_d_js[i], 6) if first_d_js[i] is not None else None,
                "mean_entropy_nats": round(ent_sums[i] / max(1, gate_steps[i]), 6),
                "mean_gate": round(gate_sums[i] / max(1, gate_steps[i]), 6),
                "disagree_rate": round(disagree_steps[i] / max(1, gate_steps[i]), 6),
                "post_forward_steps": seq_post_steps[i],
                "ref_forward_steps": seq_ref_steps[i],
            })
    return grouped


# ==============================================================================
# Teacher-forced gold probability & rank diagnostic (Contribution 2!)
# ==============================================================================

@torch.no_grad()
def teacher_force_gold_stats(
    model: Any,
    tokenizer: Any,
    prompt: str,
    gold_text: str,
) -> Dict[str, Any]:
    """Compute exact teacher-forced log-probability, first-token rank, and per-token prob of gold_text."""
    dev = _first_device(model)
    p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    # Prefix with leading space if prompt ends with "Answer:" and gold does not start with space
    g_str = (" " + gold_text.strip()) if (prompt.endswith(":") and not gold_text.startswith(" ")) else gold_text.strip()
    full_ids = tokenizer(prompt + g_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
    p_len = int(p_ids.shape[1])
    g_len = int(full_ids.shape[1]) - p_len
    if g_len <= 0:
        return {"gold_tokens": 0, "sum_logprob": float("nan"), "mean_logprob": float("nan"),
                "first_tok_prob": float("nan"), "first_tok_rank": -1, "first_tok_entropy": float("nan")}

    inp = full_ids.to(dev)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0]  # (L_full, V)
    # Logits at position t predict token t+1
    target_logits = logits[p_len - 1 : p_len - 1 + g_len].float()
    target_ids = full_ids[0, p_len : p_len + g_len].to(target_logits.device)
    log_probs = F.log_softmax(target_logits, dim=-1)
    tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    # First gold token rank and entropy
    first_lp_row = log_probs[0]
    first_id = int(target_ids[0].item())
    first_lp = float(first_lp_row[first_id].item())
    first_rank = int((first_lp_row > first_lp_row[first_id]).sum().item()) + 1  # 1-indexed
    first_probs = torch.exp(first_lp_row)
    first_ent = float(shannon_entropy_nats(first_probs).item())

    return {
        "gold_tokens": g_len,
        "sum_logprob": round(float(tok_lps.sum().item()), 6),
        "mean_logprob": round(float(tok_lps.mean().item()), 6),
        "seq_prob": float(math.exp(max(-700.0, float(tok_lps.sum().item())))),
        "first_tok_logprob": round(first_lp, 6),
        "first_tok_prob": float(math.exp(max(-700.0, first_lp))),
        "first_tok_rank": first_rank,
        "first_tok_entropy": round(first_ent, 6),
    }
