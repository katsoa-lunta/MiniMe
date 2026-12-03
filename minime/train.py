"""玩具训练管线：纯标准库实现的字符级 bigram 计数模型。

存在意义是离线、无 GPU、无真实模型环境下跑通
「数据集 → 训练 → 玩具权重 → 推理生成」全流程，确定性、秒级完成。
真实训练后端（unsloth / llama-factory QLoRA）为可选增强路径，默认不启用。

可复现性硬约定：train_report.json 必须落盘随机种子、基座模型版本、
LoRA 配置、数据集哈希四样，缺一样训练拒绝启动。

防泄漏硬闸：评测集（eval/）由用户自己维护、不许进训练管线；
启动时校验评测集哈希不在训练数据里，违例拒绝启动。
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from .dataset import (
    conversation_hashes,
    dataset_hash,
    load_jsonl,
)

REQUIRED_REPORT_FIELDS = ("seed", "base_model_version", "lora_config", "dataset_hash")

# 玩具模型的 n-gram 最高阶数。阶数越高越"记得住"训练对，
# 但玩具权重也会越大——8 阶对秒级冒烟的规模是合理取舍
# （足以区分"喝奶茶吗"与"睡午觉吗"这类同尾问题）。
MAX_ORDER = 8

# 渲染训练文本时的角色前缀。bigram 依赖这些前缀学会
# 「U: …\nA: …」的轮次结构，推理时才能接在 A: 后面续写。
ROLE_PREFIX = {"system": "S", "user": "U", "assistant": "A"}


class TrainConfigError(ValueError):
    """可复现性四要素缺失时抛出，训练拒绝启动。"""


class LeakGuardError(RuntimeError):
    """评测集哈希出现在训练数据里时抛出（防泄漏硬闸）。"""


def render_conversation(obj: dict) -> str:
    """把 ShareGPT 会话渲染为训练用纯文本。"""
    lines = [f"{ROLE_PREFIX[m['role']]}: {m['content']}" for m in obj["messages"]]
    return "\n".join(lines) + "\n"


def check_leak_guard(train_conversations: list[dict], eval_dir: str | Path | None) -> int:
    """防泄漏硬闸：任一评测集会话哈希出现在训练数据里就拒绝启动。

    返回检查过的评测会话条数。
    """
    if eval_dir is None:
        return 0
    eval_path = Path(eval_dir)
    if not eval_path.is_dir():
        return 0
    eval_conversations: list[dict] = []
    for file in sorted(eval_path.glob("*.jsonl")):
        eval_conversations.extend(load_jsonl(file))
    eval_hashes = conversation_hashes(eval_conversations)
    train_hashes = conversation_hashes(train_conversations)
    overlap = eval_hashes & train_hashes
    if overlap:
        raise LeakGuardError(
            f"防泄漏硬闸：评测集有 {len(overlap)} 条会话出现在训练数据里，拒绝启动训练。"
            "评测集（eval/）不许进训练管线。"
        )
    return len(eval_conversations)


def train(
    dataset_path: str | Path,
    seed: int | None,
    base_model_version: str | None,
    lora_config: dict | None,
    out_dir: str | Path,
    eval_dir: str | Path | None = None,
) -> dict:
    """训练玩具权重并落盘 train_report.json，返回报告。

    seed / base_model_version / lora_config 任一缺失（None）即拒绝启动；
    数据集哈希由本函数计算，天然不会缺。
    """
    missing = []
    if seed is None:
        missing.append("seed")
    if base_model_version is None:
        missing.append("base_model_version")
    if lora_config is None:
        missing.append("lora_config")
    if missing:
        raise TrainConfigError(
            f"可复现性要素缺失：{', '.join(missing)}。"
            "train_report.json 必须落盘随机种子、基座模型版本、LoRA 配置、数据集哈希四样。"
        )

    dataset_path = Path(dataset_path)
    conversations = load_jsonl(dataset_path)
    if not conversations:
        raise TrainConfigError("数据集为空，拒绝启动训练")

    eval_count = check_leak_guard(conversations, eval_dir)

    # 字符级 n-gram（最高 MAX_ORDER 阶），计数与输入顺序无关
    # （加法交换律），所以无论 seed 如何洗牌，计数结果完全一致——这是
    # 本玩具管线确定性的来源。seed 仍记录在案，因为真实后端下 seed
    # 会影响数据顺序与初始化，接口上不许缺。
    # 长上下文是"记忆"训练对的关键：比如「去\nA: 」这种 5 元上下文
    # 只出现在某一条训练对后面，贪心解码就能逐字复现风格化回复。
    # 建模方式：对文本里每个位置 i，用其左侧最多 MAX_ORDER 个字符
    # 作为 key，位置 i 的字符作为计数目标。
    counts: dict[int, dict[str, Counter[str]]] = {order: {} for order in range(1, MAX_ORDER + 1)}
    for obj in conversations:
        text = render_conversation(obj)
        for i, char in enumerate(text):
            for order in range(1, min(MAX_ORDER, i) + 1):
                context = text[i - order : i]
                counts[order].setdefault(context, Counter())[char] += 1

    weights = {
        "model_type": "char_ngram",
        "format_version": 1,
        "max_order": MAX_ORDER,
        "counts": {
            str(order): {
                context: dict(sorted(counter.items())) for context, counter in sorted(sub.items())
            }
            for order, sub in counts.items()
        },
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights.json"
    weights_path.write_text(json.dumps(weights, ensure_ascii=False), encoding="utf-8")

    report = {
        "seed": seed,
        "base_model_version": base_model_version,
        "lora_config": lora_config,
        "dataset_hash": dataset_hash(dataset_path),
        "num_conversations": len(conversations),
        "num_contexts": sum(len(sub) for sub in counts.values()),
        "eval_conversations_checked": eval_count,
        "backend": "toy-char-ngram",
        "note": "玩具权重：由合成语料训练，仅用于验证管线，不包含任何真实信息。",
    }
    report_path = out_dir / "train_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_real_backend_training(*_args: object, **_kwargs: object) -> None:
    """真实训练后端（unsloth / llama-factory QLoRA）的占位接口。

    默认不启用：仅当显式设置 MINIME_TESTS_ALLOW_TRAIN=1 时才允许进入，
    且需要额外安装训练栈依赖（见 README.md「真实训练后端」）。
    """
    if os.environ.get("MINIME_TESTS_ALLOW_TRAIN") != "1":
        raise PermissionError(
            "真实训练后端已被护栏禁用：默认无条件禁止真实训练，"
            "即使本机有 GPU。显式设置 MINIME_TESTS_ALLOW_TRAIN=1 才放行"
            "（几分钟级玩具任务，CI 不跑这条路径）。"
        )
    raise NotImplementedError(
        "真实训练后端为可选增强路径：请安装 unsloth / llama-factory 后"
        "参考 README.md 的 QLoRA 指引自行接入。"
    )
