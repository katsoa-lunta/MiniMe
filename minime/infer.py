"""玩具推理：用玩具权重做风格模仿生成（确定性）。

贪心解码 + 最长上下文回退：每一步优先用最长的历史上下文查计数表，
查不到就逐级缩短，直到 1 元；计数并列时取 Unicode 码位最小者——
不引入任何随机性，同样的输入永远产出同样的输出。
"""

from __future__ import annotations

import json
from pathlib import Path

from .train import MAX_ORDER


def load_weights(path: str | Path) -> dict:
    weights = json.loads(Path(path).read_text(encoding="utf-8"))
    if weights.get("model_type") != "char_ngram":
        raise ValueError(f"不支持的玩具权重类型：{weights.get('model_type')!r}")
    return weights


def _best_next(counts: dict[str, int]) -> str | None:
    """取计数最大的字符；并列取码位最小者，保证确定性。"""
    if not counts:
        return None
    best_char = None
    best_count = -1
    for char, count in counts.items():
        if count > best_count or (count == best_count and (best_char is None or char < best_char)):
            best_char = char
            best_count = count
    return best_char


def generate(weights: dict, user_text: str, max_chars: int = 80) -> str:
    """给定用户输入，生成分身回复（确定性贪心解码）。

    从「U: {用户输入}\nA: 」的结尾开始逐字续写，遇到换行
    （一轮对话结束）即停止。
    """
    all_counts = weights["counts"]
    max_order = weights.get("max_order", MAX_ORDER)
    context = f"U: {user_text}\nA: "
    output = []
    for _ in range(max_chars):
        nxt = None
        # 最长上下文优先，逐级回退到 1 元。
        for order in range(min(max_order, len(context)), 0, -1):
            key = context[-order:]
            sub = all_counts.get(str(order), {}).get(key)
            if sub:
                nxt = _best_next(sub)
                break
        if nxt is None or nxt == "\n":
            break
        output.append(nxt)
        context += nxt
    return "".join(output)
