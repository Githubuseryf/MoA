# Copyright 2024 Bytedance / OrchMoA
# Custom reward for verl/GRPO on MMGraph-style parquets (candidate_answers repr + <answer> extraction).

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval import cal_f1  # noqa: E402


_ANS = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_ROLE = re.compile(r"<role>(.*?)</role>", re.DOTALL | re.IGNORECASE)


def _extract_answer(solution_str: str) -> str:
    m = list(_ANS.finditer(solution_str or ""))
    if not m:
        return (solution_str or "").strip()
    return m[-1].group(1).strip()


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth,  # noqa: ANN001  — from naive reward: str or repr of list
    extra_info=None,
):
    """
    GRPO reward: token-F1 (max over references), matching MMGraph eval (eval.cal_f1).

    - Expects `ground_truth` to be the string form of a Python list of reference answers
      (same as `reward_model["candidate_answers"]` in build_hf_train_parquet).
    - If `<answer>...</answer>` is present, uses the last match; else uses full string.
    """
    del data_source, extra_info
    if ground_truth is None:
        glist: list = []
    elif isinstance(ground_truth, (list, tuple)):
        glist = list(ground_truth)
    elif isinstance(ground_truth, str):
        s = ground_truth.strip()
        try:
            glist = ast.literal_eval(s) if s.startswith("[") else [ground_truth]
        except (ValueError, SyntaxError):
            glist = [ground_truth]
    else:
        glist = [str(ground_truth)]

    pred = _extract_answer(solution_str)
    return float(cal_f1([glist], [pred]))


def format_bonus(
    data_source: str,
    solution_str: str,
    ground_truth,  # noqa: ANN001
    extra_info=None,
) -> float:
    """
    Optional: small shaping reward for valid Puppeteer-style output (role + answer tags).
    Not used by default; export if you set reward_fn to combine in a wrapper.
    """
    del data_source, ground_truth, extra_info
    has_role = _ROLE.search(solution_str or "") is not None
    has_ans = _ANS.search(solution_str or "") is not None
    if has_role and has_ans:
        return 0.05
    if has_ans:
        return 0.0
    return -0.05
