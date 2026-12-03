"""玩具评测：用用户维护的评测集（eval/）检验玩具权重的风格模仿效果。

评测集不许进训练管线（见 train.py 的防泄漏硬闸）；本模块只读评测集，
产出 eval_report.json。指标：逐条取首个 user 消息为 prompt 生成回复，
与首个 assistant 消息比较，统计完全匹配率与字符重合率。
"""

from __future__ import annotations

import json
from pathlib import Path

from .dataset import dataset_hash, load_jsonl
from .infer import generate, load_weights


def _char_overlap(expected: str, actual: str) -> float:
    """两字符串的字符集合重合率（0~1），衡量风格近似程度。"""
    if not expected:
        return 0.0
    expected_chars = set(expected)
    if not expected_chars:
        return 0.0
    hit = sum(1 for char in set(actual) if char in expected_chars)
    return hit / len(expected_chars)


def evaluate(weights_path: str | Path, eval_dir: str | Path, out_path: str | Path) -> dict:
    weights = load_weights(weights_path)
    eval_dir = Path(eval_dir)
    files = sorted(eval_dir.glob("*.jsonl"))
    if not files:
        raise ValueError(f"评测目录为空：{eval_dir}（eval/ 由用户自己维护）")

    exact = 0
    overlaps = []
    per_item = []
    for file in files:
        for obj in load_jsonl(file):
            prompt = next((m["content"] for m in obj["messages"] if m["role"] == "user"), None)
            expected = next(
                (m["content"] for m in obj["messages"] if m["role"] == "assistant"), None
            )
            if prompt is None or expected is None:
                continue
            actual = generate(weights, prompt)
            overlap = _char_overlap(expected, actual)
            exact += int(actual == expected)
            overlaps.append(overlap)
            per_item.append({"prompt": prompt, "expected": expected, "actual": actual})

    num = len(overlaps)
    report = {
        "num_items": num,
        "exact_match_rate": (exact / num) if num else 0.0,
        "avg_char_overlap": (sum(overlaps) / num) if num else 0.0,
        "eval_files": [str(f) for f in files],
        "eval_hashes": [dataset_hash(f) for f in files],
        "items": per_item,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
