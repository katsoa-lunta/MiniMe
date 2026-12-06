"""训练入口：默认玩具 n-gram，可选 LLaMA-Factory QLoRA 真实后端。

可复现性硬约定：train_report.json 必须落盘随机种子、基座模型版本、
LoRA 配置、数据集哈希四样，缺一样训练拒绝启动。

防泄漏硬闸：评测集（eval/）由用户自己维护、不许进训练管线；
启动时校验评测集哈希不在训练数据里，违例拒绝启动。两个后端共用此入口。
"""

from __future__ import annotations

import json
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

# 渲染训练文本时的角色前缀。n-gram 依赖这些前缀学会
# 「U: …\nA: …」的轮次结构，推理时才能接在 A: 后面续写。
ROLE_PREFIX = {"system": "S", "user": "U", "assistant": "A"}


class TrainConfigError(ValueError):
    """可复现性四要素缺失或训练参数非法时抛出，训练拒绝启动。"""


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


def _prepare_training_request(
    dataset_path: str | Path | None,
    seed: int | None,
    base_model_version: str | None,
    lora_config: dict | None,
    eval_dir: str | Path | None,
) -> tuple[Path, list[dict], int, int, str, dict]:
    """所有后端共用的启动前硬闸；通过前不得转换语料或启动外部进程。"""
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
    if dataset_path is None:
        raise TrainConfigError("缺少 dataset_path，拒绝启动训练")

    resolved_dataset = Path(dataset_path)
    conversations = load_jsonl(resolved_dataset)
    if not conversations:
        raise TrainConfigError("数据集为空，拒绝启动训练")
    eval_count = check_leak_guard(conversations, eval_dir)
    return (
        resolved_dataset,
        conversations,
        eval_count,
        seed,
        base_model_version,
        lora_config,
    )


def _train_toy(
    *,
    dataset_path: Path,
    conversations: list[dict],
    eval_count: int,
    seed: int,
    base_model_version: str,
    lora_config: dict,
    out_dir: str | Path | None,
) -> dict:
    if out_dir is None:
        raise TrainConfigError("玩具后端需要显式指定 --out；真实后端可省略并使用用户数据目录")

    # 字符级 n-gram（最高 MAX_ORDER 阶），计数与输入顺序无关
    # （加法交换律），所以无论 seed 如何洗牌，计数结果完全一致——这是
    # 本玩具管线确定性的来源。seed 仍记录在案，因为真实后端下 seed
    # 会影响数据顺序与初始化，接口上不许缺。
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
    resolved_out = Path(out_dir)
    resolved_out.mkdir(parents=True, exist_ok=True)
    weights_path = resolved_out / "weights.json"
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
    report_path = resolved_out / "train_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def train(
    dataset_path: str | Path,
    seed: int | None,
    base_model_version: str | None,
    lora_config: dict | None,
    out_dir: str | Path | None = None,
    eval_dir: str | Path | None = None,
    backend: str = "toy",
    **backend_options: object,
) -> dict:
    """训练并落盘 train_report.json；backend=toy 保持纯标准库离线行为。"""
    if backend == "llamafactory":
        return run_real_backend_training(
            dataset_path=dataset_path,
            seed=seed,
            base_model_version=base_model_version,
            lora_config=lora_config,
            out_dir=out_dir,
            eval_dir=eval_dir,
            **backend_options,
        )
    if backend != "toy":
        raise TrainConfigError(f"未知训练后端：{backend!r}，可选 toy / llamafactory")
    prepared = _prepare_training_request(
        dataset_path, seed, base_model_version, lora_config, eval_dir
    )
    resolved_dataset, conversations, eval_count, valid_seed, valid_base, valid_lora = prepared
    return _train_toy(
        dataset_path=resolved_dataset,
        conversations=conversations,
        eval_count=eval_count,
        seed=valid_seed,
        base_model_version=valid_base,
        lora_config=valid_lora,
        out_dir=out_dir,
    )


def run_real_backend_training(
    dataset_path: str | Path | None = None,
    seed: int | None = None,
    base_model_version: str | None = None,
    lora_config: dict | None = None,
    out_dir: str | Path | None = None,
    eval_dir: str | Path | None = None,
    **backend_options: object,
) -> dict:
    """运行 LLaMA-Factory；护栏、四要素、泄漏校验全部先于外部训练进程。"""
    from .llamafactory import require_real_training_allowed, run_llamafactory_training

    require_real_training_allowed()
    prepared = _prepare_training_request(
        dataset_path, seed, base_model_version, lora_config, eval_dir
    )
    resolved_dataset, conversations, eval_count, valid_seed, valid_base, valid_lora = prepared
    return run_llamafactory_training(
        dataset_path=resolved_dataset,
        conversations=conversations,
        eval_count=eval_count,
        seed=valid_seed,
        base_model_version=valid_base,
        lora_config=valid_lora,
        out_dir=out_dir,
        **backend_options,
    )
