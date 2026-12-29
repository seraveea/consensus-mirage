from decimal import Decimal, InvalidOperation
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

RUN_ROOT_EV = Path(__file__).resolve().parents[1]
_IFEVAL_EXT = RUN_ROOT_EV / "external"
_IFEVAL_DEPS = RUN_ROOT_EV / "external/ifeval_deps"
for _p in (_IFEVAL_EXT, _IFEVAL_DEPS):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from instruction_following_eval import evaluation_lib as ifeval_lib
    HAS_IFEVAL = True
except Exception:
    ifeval_lib = None
    HAS_IFEVAL = False

try:
    import sympy
    from sympy.parsing.latex import parse_latex
    HAS_SYMPY = True
except Exception:
    HAS_SYMPY = False


# ==============================================================================
# 1. Prompt formatting (byte-identical across all arms and models)
# ==============================================================================

def build_prompt(benchmark: str, question: str, examples: List[Dict[str, Any]], mode: str = "standard") -> str:
    """Build deterministic few-shot prompt without model-specific chat tokens."""
    if benchmark in ("popqa", "triviaqa"):
        parts = [
            "Answer each factual question concisely with only the exact answer on a single line."
        ]
        for ex in examples:
            parts.append(f"Question: {ex['question']}\nAnswer: {ex['answer']}")
        parts.append(f"Question: {question}\nAnswer:")
        return "\n\n".join(parts)

    if benchmark == "gsm8k":
        if mode == "direct":
            parts = [
                "Solve each math word problem and output only the final numerical answer on the line starting with ####."
            ]
            for ex in examples:
                parts.append(f"Question: {ex['question']}\n#### {ex['gold']}")
            parts.append(f"Question: {question}\n####")
            return "\n\n".join(parts)
        parts = [
            "Solve each math word problem step by step, and end with the final numerical answer on the last line in the format: #### <number>"
        ]
        for ex in examples:
            parts.append(f"Question: {ex['question']}\nSolution:\n{ex['solution']}")
        parts.append(f"Question: {question}\nSolution:")
        return "\n\n".join(parts)

    if benchmark == "math500":
        parts = [
            "Solve each mathematics problem step by step, and put your final answer inside \\boxed{...} on the final line."
        ]
        for ex in examples:
            parts.append(f"Problem: {ex['question']}\nSolution:\n{ex['solution']}")
        parts.append(f"Problem: {question}\nSolution:")
        return "\n\n".join(parts)

    raise ValueError(f"Unknown benchmark: {benchmark}")


def _build_chat_user_message(benchmark: str, question: str) -> str:
    """Standard single-turn user instruction shared across all models under prompt_mode='chat' or 'r1_think'."""
    if benchmark in ("popqa", "triviaqa"):
        return (
            "Answer the following factual question concisely with only the exact answer on a single line. "
            "Do not include any explanation or extra text.\n\n"
            f"Question: {question}"
        )
    if benchmark == "ifeval":
        return str(question)
    if benchmark == "gsm8k":
        return (
            "Solve the following math word problem step by step, and end with the final numerical answer "
            "on the last line in the format: #### <number>\n\n"
            f"Question: {question}"
        )
    if benchmark == "math500":
        return (
            "Solve the following mathematics problem step by step, and put your final answer inside "
            "\\boxed{...} on the final line.\n\n"
            f"Problem: {question}"
        )
    raise ValueError(f"Unknown benchmark for chat prompt: {benchmark}")


def build_chat_prompt(
    benchmark: str,
    question: str,
    tokenizer: Any,
    model_alias: str = "",
    mode: str = "chat",
) -> str:
    """Format prompt using the family's official chat template (100% token-ID aligned for Post & Base)."""
    user_msg = _build_chat_user_message(benchmark, question)
    alias = str(model_alias or "").lower()

    if mode == "r1_think":
        r1_msg = user_msg
        if benchmark in ("popqa", "triviaqa"):
            r1_msg = (
                "Answer the following question concisely. "
                "After </think>, output ONLY the final short answer inside \\boxed{...} with no extra sentence.\n"
                f"Question: {question.strip()}"
            )
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": r1_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"<｜begin▁of▁sentence｜><｜User｜>{r1_msg}<｜Assistant｜><think>\n"

    # Family 1: Qwen3 (q8, q8base, q14, q14base, q32) — official non-thinking chat template
    if alias.startswith("q"):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    # Family 2: Llama-3.1 / Tulu-3 (rl, dpo, sft, base) — official Tulu-3 chat template
    # Identical token IDs for both rl and base (verified by unit test).
    if alias in ("base", "sft", "dpo", "rl") or alias.startswith("tulu") or alias.startswith("llama"):
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"<|user|>\n{user_msg}\n<|assistant|>\n"

    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"<|user|>\n{user_msg}\n<|assistant|>\n"


def build_ref_plain_prompt(benchmark: str, question: str, style: str = "plain") -> str:
    """Single task-agnostic plain-text prompt for Base reference models (zero chat/think special tokens)."""
    user_msg = _build_chat_user_message(benchmark, question)
    if style == "plain_nl":
        return f"{user_msg}\nAnswer:\n"
    return f"{user_msg}\nAnswer:"


def extract_after_think(response: str) -> Tuple[Optional[str], bool]:
    """Extract final response strictly after </think> for r1_think diagnostic. Returns (text_or_None, closed)."""
    raw = str(response or "")
    idx = raw.rfind("</think>")
    if idx == -1:
        return None, False
    return raw[idx + len("</think>") :].strip(), True


def score_ifeval(response: str, item: Dict[str, Any], hit_cap: bool = False) -> Dict[str, Any]:
    """Official unmodified Google IFEval programmatic verifier (strict & loose, prompt & instruction level)."""
    if not HAS_IFEVAL:
        raise RuntimeError("Official instruction_following_eval module is not available on sys.path")
    raw = str(response or "")
    if not raw.strip():
        n_inst = len(item["instruction_id_list"])
        return {
            "correct": 0,
            "strict_prompt": 0,
            "strict_inst_rate": 0.0,
            "loose_prompt": 0,
            "loose_inst_rate": 0.0,
            "n_constraints": n_inst,
            "extracted": "",
            "reason": "empty",
        }
    inp = ifeval_lib.InputExample(
        key=int(item["key"]),
        prompt=item["prompt"],
        instruction_id_list=item["instruction_id_list"],
        kwargs=item["kwargs"],
    )
    p2r = {item["prompt"]: raw}
    out_s = ifeval_lib.test_instruction_following_strict(inp, p2r)
    out_l = ifeval_lib.test_instruction_following_loose(inp, p2r)
    n_inst = max(1, len(out_s.follow_instruction_list))
    s_rate = sum(1 for x in out_s.follow_instruction_list if x) / float(n_inst)
    l_rate = sum(1 for x in out_l.follow_instruction_list if x) / float(n_inst)
    return {
        "correct": int(bool(out_s.follow_all_instructions)),
        "strict_prompt": int(bool(out_s.follow_all_instructions)),
        "strict_inst_rate": round(s_rate, 6),
        "loose_prompt": int(bool(out_l.follow_all_instructions)),
        "loose_inst_rate": round(l_rate, 6),
        "n_constraints": len(out_s.follow_instruction_list),
        "extracted": f"strict={int(out_s.follow_all_instructions)}({sum(out_s.follow_instruction_list)}/{n_inst})",
        "reason": "strict_pass" if out_s.follow_all_instructions else "strict_fail",
    }


# ==============================================================================
# 2. Normalization and extraction
# ==============================================================================

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_EDGE_RE = re.compile(r"^[\s\"'`.,;:!?()\[\]{}\-–—]+|[\s\"'`.,;:!?()\[\]{}\-–—]+$")
_MULTI_GUESS_RE = re.compile(r"(?:\s+or\s+|\s*/\s*|;\s*|\|\s*)", re.IGNORECASE)


def normalize_fact(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).strip().lower()
    # Strip optional leading "answer:" prefix if model echoes it once
    s = re.sub(r"^(?:the\s+answer\s+is|answer)\s*[:\-]?\s*", "", s, flags=re.IGNORECASE)
    s = _PUNCT_EDGE_RE.sub("", s)
    s = _ARTICLES_RE.sub(" ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def score_fact(response: str, gold_answers: Sequence[str], hit_cap: bool = False) -> Dict[str, Any]:
    """Strict single-line closed-book factual scorer (PopQA / TriviaQA).

    No substring credit. Rejects multi-answer hedging/lists and empty responses.
    """
    raw = str(response or "")
    if not raw.strip():
        return {"correct": 0, "extracted": "", "reason": "empty"}
    # Take text before first newline (generation stops at \n)
    first_line = raw.splitlines()[0].strip()
    if not first_line:
        return {"correct": 0, "extracted": "", "reason": "empty_first_line"}
    if hit_cap and len(first_line) > 120:
        return {"correct": 0, "extracted": first_line[:80], "reason": "truncated"}

    norm_golds = {normalize_fact(g) for g in gold_answers if normalize_fact(g)}
    raw_golds_lower = {unicodedata.normalize("NFKC", str(g)).strip().lower() for g in gold_answers}

    # Anti-gaming: reject multi-answer hedging (e.g., "Paris or London", "A / B", "A; B")
    # unless the exact string itself is a legitimate gold alias (e.g., "AC/DC").
    cleaned_line = unicodedata.normalize("NFKC", first_line).strip().lower()
    cleaned_line_no_pfx = re.sub(r"^(?:the\s+answer\s+is|answer)\s*[:\-]?\s*", "", cleaned_line).strip()
    if cleaned_line_no_pfx not in raw_golds_lower and _MULTI_GUESS_RE.search(cleaned_line_no_pfx):
        return {"correct": 0, "extracted": first_line, "reason": "multi_guess_rejected"}

    # Anti-gaming: reject comma-separated guess stuffing (3+ comma segments unless gold has >=2 commas)
    max_gold_commas = max((g.count(",") for g in gold_answers), default=0)
    if cleaned_line_no_pfx.count(",") > max(1, max_gold_commas):
        return {"correct": 0, "extracted": first_line, "reason": "list_stuffing_rejected"}

    pred_norm = normalize_fact(first_line)
    if not pred_norm:
        return {"correct": 0, "extracted": first_line, "reason": "empty_after_norm"}
    if pred_norm in norm_golds:
        return {"correct": 1, "extracted": pred_norm, "reason": "exact_alias_match"}
    return {"correct": 0, "extracted": pred_norm, "reason": "mismatch"}


def _parse_decimal(s: str) -> Optional[Decimal]:
    # Use NFC (never NFKC!) so Unicode superscripts/subscripts/compatibility digits (8¹, 8₁, ²³) never fold into ASCII digits
    s = unicodedata.normalize("NFC", str(s or "")).strip()
    if not s:
        return None
    # Strip at most one leading currency symbol (before or right after optional sign)
    s = re.sub(r"^([+-]?)\s*[$£€]", r"\1", s)
    s = re.sub(r"^[$£€]\s*([+-]?)", r"\1", s)
    s = s.strip()
    # Allow single trailing period or percent sign
    s = re.sub(r"\.$", "", s).strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    # Reject any remaining currency symbols, internal whitespace, or non-ASCII characters
    if not s.isascii() or any(ch in s for ch in ("$", "£", "€", " ", "\t")):
        return None
    # Strict numeric literal: either no commas OR valid 3-digit integer thousands grouping
    if "," in s:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            return None
        s = s.replace(",", "")
    else:
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", s):
            return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


_BOXED_START_RE = re.compile(r"\\boxed\s*\{")


def _has_unclosed_boxed(text: str) -> bool:
    idx = 0
    n = len(text)
    while True:
        m = _BOXED_START_RE.search(text, idx)
        if not m:
            return False
        i = m.end()
        depth = 1
        while i < n and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth > 0:
            return True
        idx = i


_GSM_HEADER_RE = re.compile(r"(?:^|\n)\s*(?:####|Final\s+answer\s*:)\s*([^\n]*)", re.IGNORECASE)


def score_gsm8k(response: str, gold_answer: str, hit_cap: bool = False, mode: str = "standard") -> Dict[str, Any]:
    """Strict deterministic GSM8K scorer using explicit final-answer delimiter."""
    raw = str(response or "").strip()
    if not raw:
        return {"correct": 0, "extracted": "", "reason": "empty"}

    gold_dec = _parse_decimal(gold_answer)
    if gold_dec is None:
        raise ValueError(f"Invalid GSM8K gold answer: {gold_answer!r}")

    if mode == "direct":
        first_line = raw.splitlines()[0].strip()
        pred_dec = _parse_decimal(first_line)
        if pred_dec is None:
            return {"correct": 0, "extracted": first_line, "reason": "invalid_number"}
        return {
            "correct": int(pred_dec == gold_dec),
            "extracted": str(pred_dec.normalize()),
            "reason": "match" if pred_dec == gold_dec else "mismatch",
        }

    if _has_unclosed_boxed(raw):
        return {"correct": 0, "extracted": "", "reason": "unclosed_boxed"}

    # Check all explicit final-answer declarations across the response
    matches = _GSM_HEADER_RE.findall(raw)
    boxed = extract_all_boxed(raw)
    if not matches:
        # Fallback: allow a single \boxed{<number>} ONLY if no #### / Final answer header exists
        if not boxed:
            return {"correct": 0, "extracted": "", "reason": "missing_header_truncated" if hit_cap else "missing_header"}
        parsed_vals = [_parse_decimal(b) for b in boxed]
        if any(v is None for v in parsed_vals):
            return {"correct": 0, "extracted": boxed[-1], "reason": "invalid_boxed_number"}
        if len(set(parsed_vals)) > 1:
            return {"correct": 0, "extracted": str(boxed), "reason": "conflicting_boxed_answers"}
        pred_dec = parsed_vals[-1]
        return {
            "correct": int(pred_dec == gold_dec),
            "extracted": str(pred_dec.normalize()),
            "reason": "boxed_match" if pred_dec == gold_dec else "boxed_mismatch",
        }

    # Anti-gaming: if multiple explicit headers exist (or boxed declarations coexist), they must not conflict
    parsed_vals = []
    for m in matches:
        val_str = m.strip()
        dec = _parse_decimal(val_str)
        if dec is None:
            return {"correct": 0, "extracted": val_str, "reason": "invalid_header_number"}
        parsed_vals.append(dec)

    for b in boxed:
        b_dec = _parse_decimal(b)
        if b_dec is None:
            return {"correct": 0, "extracted": b, "reason": "conflicting_or_invalid_boxed"}
        parsed_vals.append(b_dec)

    if len(set(parsed_vals)) > 1:
        return {"correct": 0, "extracted": str([str(v) for v in parsed_vals]), "reason": "conflicting_headers"}

    pred_dec = parsed_vals[-1]
    return {
        "correct": int(pred_dec == gold_dec),
        "extracted": str(pred_dec.normalize()),
        "reason": "match" if pred_dec == gold_dec else "mismatch",
    }


def extract_all_boxed(text: str) -> List[str]:
    """Extract all balanced \\boxed{...} (including optional whitespace before '{') in order."""
    out = []
    idx = 0
    n = len(text)
    while True:
        m = _BOXED_START_RE.search(text, idx)
        if not m:
            break
        start = m.end()
        depth = 1
        i = start
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    return out


_VALID_THOUSANDS_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:,(?:\\!)?\d{3})+)(?!\d)")


def _strip_valid_thousands(s: str) -> str:
    """Remove commas (and optional LaTeX \\!) ONLY inside valid integer 3-digit thousands groups (closes F01b)."""
    return _VALID_THOUSANDS_RE.sub(lambda m: m.group(1).replace(",\\!", "").replace(",", ""), s)


def _normalize_latex_math(expr: str) -> str:
    """Canonicalize LaTeX math while NEVER folding Unicode super/subscripts or fusing separated digits."""
    s = unicodedata.normalize("NFC", str(expr or "")).strip()
    # 1) Canonicalize valid LaTeX thousands groups (e.g. 10,\!080 -> 10080, 1,200 -> 1200) ONLY for non-tuples
    if not (s.startswith("(") and s.endswith(")")):
        s = _strip_valid_thousands(s)
    # 2) Strip trailing degree unit ONLY (never embedded between digits like 8°1 or 8^{\circ}1!)
    s = re.sub(r"(?:\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|°)\s*$", "", s).strip()
    # 3) Strip at most one leading currency symbol (before or after leading +/-)
    s = re.sub(r"^([+-]?)\s*\\?[$£€](?=\s*[\d.(])", r"\1", s)
    s = re.sub(r"^\\?[$£€]\s*([+-]?)(?=\s*[\d.(])", r"\1", s)
    # 4) Strip \left / \right ONLY when followed by a valid delimiter (never bare "\left 1")
    s = re.sub(r"\\(?:left|right)\s*(?=[()\[\]|.{}\\]|\\[{}|])", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # 5) Unwrap text/font wrappers with boundary spaces so adjacent digits never silently fuse
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mbox)\s*\{([^{}]*)\}", r" \1 ", s)
    # 6) Replace LaTeX spacing commands with a space (never empty string before digit check!)
    s = re.sub(r"\\[,;:!]", " ", s)
    s = s.replace("\\%", "%")
    s = s.rstrip(".").strip()
    # 7) Canonicalize single-token LaTeX subscripts/superscripts: _5 <-> _{5}, ^2 <-> ^{2}
    s = re.sub(r"_([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"_{\1}", s)
    s = re.sub(r"\^([0-9a-zA-Z])(?![0-9a-zA-Z{])", r"^{\1}", s)
    # 8) Canonicalize \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    # 9) Guard invariant: if digits/decimals are still separated by whitespace, preserve a sentinel '#' so they NEVER fuse!
    s = re.sub(r"(?<=\d)\s+(?=\d|\.\d)", "#", s)
    s = re.sub(r"(?<=\d\.)\s+(?=\d)", "#", s)
    s = re.sub(r"(?<=\d)\s+(?=\.)", "#", s)
    s = re.sub(r"\s+", "", s)
    return s


def _math_equiv(a: str, b: str) -> bool:
    na, nb = _normalize_latex_math(a), _normalize_latex_math(b)
    if not na or not nb:
        return False
    # Reject sentinel '#' / raw comment '#' / control chars BEFORE equivalence or sympy.sympify
    if "#" in na or "\x00" in na or ";" in na:
        return False
    if na == nb:
        return True
    # Decimal check
    da, db = _parse_decimal(na), _parse_decimal(nb)
    if da is not None and db is not None:
        return da == db
    # SymPy fallback for algebraic/fraction/radical equivalence (only safe math characters; never '#' comments!)
    if HAS_SYMPY:
        if any(ch in na or ch in nb for ch in ("#", ";", "\n", "\r", "\"", "'", "`")):
            return False
        try:
            def to_sym(x: str):
                # Simple LaTeX to sympy-friendly string
                y = x.replace("\\cdot", "*").replace("\\times", "*")
                y = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", y)
                y = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", y)
                y = y.replace("\\pi", "pi").replace("^", "**")
                if not re.fullmatch(r"[0-9a-zA-Z+*/(),.\[\] -]+", y) or re.search(r"\b(?!sqrt\b)[A-Za-z]+\s*\(", y) or re.search(r"[A-Za-z]\.|\.[A-Za-z]", y):
                    raise ValueError("Expected a mathematical expression")
                return sympy.sympify(y, locals={"pi": sympy.pi, "sqrt": sympy.sqrt, "i": sympy.I})
            sa, sb = to_sym(na), to_sym(nb)
            if isinstance(sa, (tuple, list)) or isinstance(sb, (tuple, list)):
                if type(sa) == type(sb) and len(sa) == len(sb):
                    return all(sympy.simplify(u - v) == 0 for u, v in zip(sa, sb))
                return False
            diff = sympy.simplify(sa - sb)
            if diff == 0:
                return True
        except Exception:
            pass
    return False


def _has_malformed_math_numeric(raw_box: str, gold_answer: str) -> Optional[str]:
    """General structural validation guaranteeing NO formatting removal or Unicode folding can fuse digits."""
    s = unicodedata.normalize("NFC", str(raw_box or "")).strip()
    # Reject Unicode superscript/subscript or non-ASCII compatibility digits (e.g. 8¹, 8₁) unless in gold
    for ch in s:
        if ord(ch) > 127 and ch != "°" and ch not in str(gold_answer):
            cat = unicodedata.category(ch)
            if cat in ("No", "Nd", "Nl") or unicodedata.normalize("NFKC", ch) != ch:
                return "malformed_unicode_compat_char"
    # Allow valid thousands grouping (including LaTeX 10,\!080) BEFORE checking commas/spaces
    s_th = _strip_valid_thousands(s) if not (s.startswith("(") and s.endswith(")")) else s
    # Unwrap formatting wrappers with spaces
    prev = None
    u = s_th
    while prev != u:
        prev = u
        u = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mbox)\s*\{([^{}]*)\}", r" \1 ", u)
    # Strip trailing degree unit only
    u = re.sub(r"(?:\^\s*\{\s*\\circ\s*\}|\^\s*\\circ|°)\s*$", "", u).strip()
    # Reject any remaining degree symbol / \circ inside expression when not present in gold
    if any(tok in u for tok in ("°", "\\circ")) and not any(tok in str(gold_answer) for tok in ("°", "\\circ")):
        return "malformed_embedded_degree"
    # Reject bare \left / \right not preceding a delimiter
    if re.search(r"\\(?:left|right)(?!\s*(?:[()\[\]|.{}\\]|\\[{}|]))", u):
        return "malformed_bare_left_right"
    # Spacing commands become spaces
    u = re.sub(r"\\[,;:!]", " ", u).strip()
    # Currency check: at most one leading currency symbol
    u_cur = u.replace("\\$", "$")
    cur_count = sum(u_cur.count(c) for c in ("$", "£", "€"))
    if cur_count > 1:
        return "malformed_multiple_currency"
    if cur_count == 1 and not re.match(r"^(?:[+-]?\s*[$£€]|[$£€]\s*[+-]?)", u_cur):
        return "malformed_embedded_currency"
    u_noc = re.sub(r"^(?:[+-]?\s*[$£€]|[$£€]\s*[+-]?)", lambda m: m.group(0).replace("$", "").replace("£", "").replace("€", ""), u_cur).strip()
    # Reject digits split by whitespace/dot
    if re.search(r"\d\s+(?:\d|\.\d)|\d\s*\.\s+\d|\d\s+\.\d", u_noc):
        return "malformed_spaced_digits"
    # Reject remaining commas when gold has no comma (valid thousands were already canonicalized above!)
    if "," in u_noc and "," not in str(gold_answer):
        return "malformed_comma_number"
    return None


def score_math500(response: str, gold_answer: str, hit_cap: bool = False) -> Dict[str, Any]:
    """Strict deterministic MATH-500 scorer requiring balanced \\boxed{...}."""
    raw = str(response or "").strip()
    if not raw:
        return {"correct": 0, "extracted": "", "reason": "empty"}
    if _has_unclosed_boxed(raw):
        return {"correct": 0, "extracted": "", "reason": "unclosed_terminal_boxed"}
    boxed = extract_all_boxed(raw)
    if not boxed:
        return {"correct": 0, "extracted": "", "reason": "missing_boxed_truncated" if hit_cap else "missing_boxed"}

    # Anti-gaming: reject multi-guess hedging inside the final \boxed{} (e.g. "3 or 4")
    final_box = boxed[-1]
    if not final_box:
        return {"correct": 0, "extracted": "", "reason": "empty_boxed"}
    if re.search(r"\bor\b", final_box, re.IGNORECASE) and not re.search(r"\bor\b", gold_answer, re.IGNORECASE):
        return {"correct": 0, "extracted": final_box, "reason": "multi_guess_boxed"}

    # Anti-gaming: structural validation across removable wrappers before normalization
    malformed_reason = _has_malformed_math_numeric(final_box, gold_answer)
    if malformed_reason is not None:
        return {"correct": 0, "extracted": final_box.strip(), "reason": malformed_reason}

    # Anti-gaming: if the final line contains multiple distinct \boxed{...}, reject answer stuffing
    last_line = raw.splitlines()[-1]
    last_line_boxes = extract_all_boxed(last_line)
    if len(last_line_boxes) > 1:
        uniq = {_normalize_latex_math(b) for b in last_line_boxes}
        if len(uniq) > 1:
            return {"correct": 0, "extracted": str(last_line_boxes), "reason": "conflicting_final_line_boxes"}

    ok = _math_equiv(final_box, gold_answer)
    return {
        "correct": int(ok),
        "extracted": _normalize_latex_math(final_box),
        "reason": "match" if ok else "mismatch",
    }


_R1_DECL_IS_RE = re.compile(
    r"^(?:the\s+(?:final\s+)?(?:answer|capital|author|director|composer|founder|producer|screenwriter|"
    r"country|language|sport|genre|occupation|religion|father|mother|place\s+of\s+birth|location|title|"
    r"name|city|region|state|creator|developer|publisher|ceo|president|king|queen|mayor|governor)\b"
    r"[^.?!]{0,90}?\b(?:is|was|are|were)\s+)(.+)$",
    re.IGNORECASE,
)
_R1_DECL_SUBJ_RE = re.compile(
    r"^([^.?!]{1,70}?)\s+(?:directed|wrote|authored|composed|founded|produced|created|developed|"
    r"is\s+the\s+(?:capital|author|director|composer|founder|father|mother|location|country|language)\s+of)\b.*$",
    re.IGNORECASE,
)


def score_fact_r1_think(after_think: str, gold_answers: Sequence[str], hit_cap: bool = False) -> Dict[str, Any]:
    """Anti-gaming factual scorer strictly for r1_think post-</think> outputs.

    1. Extracts \\boxed{...} if present (rejects unclosed or conflicting multi-box stuffing), then scores via strict score_fact.
    2. Otherwise runs strict score_fact directly; if mismatch on a single concise declarative sentence without hedging,
       extracts the single declarative answer span and re-scores via strict score_fact.
    """
    raw = str(after_think or "").strip()
    if not raw:
        return {"correct": 0, "extracted": "", "reason": "empty_after_think"}
    if _has_unclosed_boxed(raw):
        return {"correct": 0, "extracted": "", "reason": "unclosed_boxed"}
    boxed = extract_all_boxed(raw)
    if boxed:
        uniq = {normalize_fact(b) for b in boxed if normalize_fact(b)}
        if len(uniq) > 1:
            return {"correct": 0, "extracted": str(boxed), "reason": "conflicting_boxed_answers"}
        cand = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", boxed[-1]).strip()
        return score_fact(cand, gold_answers, hit_cap=hit_cap)

    direct = score_fact(raw, gold_answers, hit_cap=hit_cap)
    if direct["correct"] == 1:
        return direct
    first_line = raw.splitlines()[0].strip()
    if len(first_line) <= 180 and not _MULTI_GUESS_RE.search(first_line):
        trimmed = first_line.rstrip(".! ")
        for pat in (_R1_DECL_IS_RE, _R1_DECL_SUBJ_RE):
            m = pat.match(trimmed)
            if m:
                span = m.group(1).strip().strip("\"'*`")
                res = score_fact(span, gold_answers, hit_cap=hit_cap)
                if res["correct"] == 1:
                    return res
    return direct


def score_item(benchmark: str, response: str, item: Dict[str, Any], hit_cap: bool = False, mode: str = "standard") -> Dict[str, Any]:
    text = response
    if mode == "r1_think":
        after, closed = extract_after_think(response)
        if not closed:
            return {"correct": 0, "extracted": "", "reason": "unclosed_think"}
        text = after or ""
        if benchmark in ("popqa", "triviaqa"):
            return score_fact_r1_think(text, item["gold_answers"], hit_cap=hit_cap)
    if benchmark in ("popqa", "triviaqa"):
        return score_fact(text, item["gold_answers"], hit_cap=hit_cap)
    if benchmark == "ifeval":
        return score_ifeval(text, item, hit_cap=hit_cap)
    if benchmark == "gsm8k":
        return score_gsm8k(text, item["gold_answer"], hit_cap=hit_cap, mode=mode)
    if benchmark == "math500":
        return score_math500(text, item["gold_answer"], hit_cap=hit_cap)
    raise ValueError(f"Unknown benchmark: {benchmark}")


# ==============================================================================
# 3. Statistical estimators (unbiased Pass@k, paired bootstrap CI, simultaneous bands)
# ==============================================================================

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. (2021) Pass@k estimator: 1 - C(n-c, k) / C(n, k)."""
    if n < k or k <= 0:
        raise ValueError(f"Require n >= k > 0, got n={n}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_cluster_bootstrap(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    clusters: Optional[Sequence[str]] = None,
    n_boot: int = 5000,
    seed: int = 20261216,
) -> Dict[str, float]:
    """Paired bootstrap for mean(vals_a - vals_b) with optional cluster resampling."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diff = a - b
    obs_a = float(a.mean())
    obs_b = float(b.mean())
    obs_diff = float(diff.mean())
    rng = np.random.default_rng(seed)

    if clusters is None:
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boot_diffs = diff[idx].mean(axis=1)
    else:
        # Cluster-level sums and sizes
        cmap: Dict[str, List[int]] = {}
        for i, c in enumerate(clusters):
            cmap.setdefault(str(c), []).append(i)
        c_sums = np.array([diff[idxs].sum() for idxs in cmap.values()], dtype=np.float64)
        c_cnts = np.array([len(idxs) for idxs in cmap.values()], dtype=np.float64)
        m = len(c_sums)
        idx = rng.integers(0, m, size=(n_boot, m))
        boot_diffs = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)

    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    one_sided_lo = float(np.percentile(boot_diffs, 5.0))
    # Two-sided bootstrap p-value
    p_val = float(2.0 * min((boot_diffs <= 0).mean(), (boot_diffs >= 0).mean()))
    return {
        "mean_a": obs_a,
        "mean_b": obs_b,
        "diff": obs_diff,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "half_width_pp": float((hi - lo) * 50.0),
        "one_sided_95_lo": one_sided_lo,
        "p_value": min(1.0, p_val),
        "n_items": int(len(diff)),
    }


def reasoning_signature(response: str) -> str:
    """Extract coarse structural equation/number skeleton to measure solution-path diversity."""
    lines = [ln.strip() for ln in str(response or "").splitlines() if ln.strip()]
    # Extract operator patterns and intermediate numbers (excluding the final line)
    body = " ".join(lines[:-1]) if len(lines) > 1 else ""
    ops = re.findall(r"[+\-*/=^]|\\frac|\\sqrt", body)
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", body)
    # Compact skeleton: first 8 intermediate numbers + operator multiset count
    sig = f"n={','.join(nums[:8])}|ops={''.join(ops[:16])}"
    return sig
