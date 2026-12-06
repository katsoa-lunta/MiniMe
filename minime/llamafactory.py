"""LLaMA-Factory 真实训练后端的数据、配置与进程编排。

核心包仍然只依赖标准库；只有显式选择真实后端且打开训练护栏后，才会调用
外部 ``llamafactory-cli``。语料转换副本、配置、adapter 与报告全部落在仓库外。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .dataset import dataset_hash, load_jsonl

ENV_ALLOW_TRAIN = "MINIME_TESTS_ALLOW_TRAIN"
DEFAULT_CUTOFF_LEN = 1024
DEFAULT_LEARNING_RATE = 1e-4
CPU_SMOKE_MAX_STEPS = 2


class RealBackendError(RuntimeError):
    """真实训练或 GGUF 导出工具链不可用时抛出。"""


def default_user_data_dir() -> Path:
    """返回仓库外的用户数据目录；MINIME_DATA_DIR 可显式覆盖。"""
    override = os.environ.get("MINIME_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "MiniMe"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "MiniMe"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "minime"


def new_default_run_dir() -> Path:
    """每次真实训练使用独立目录，避免覆盖上一份私有 adapter。"""
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return default_user_data_dir() / "runs" / timestamp


def repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def ensure_external_output(path: str | Path) -> Path:
    """拒绝把语料副本或真实权重写进仓库，即使 .gitignore 已覆盖也不例外。"""
    resolved = Path(path).expanduser().resolve()
    root = repository_root()
    if resolved == root or root in resolved.parents:
        raise RealBackendError(
            f"真实训练/导出产物必须放在仓库外：{resolved}。"
            "请省略 --out 使用用户数据目录，或通过 MINIME_DATA_DIR 指定私有目录。"
        )
    return resolved


def require_real_training_allowed() -> None:
    """真实训练的第二道显式确认；默认环境（含 CI）一律拒绝。"""
    if os.environ.get(ENV_ALLOW_TRAIN) != "1":
        raise PermissionError(
            "真实训练后端已被护栏禁用：默认无条件禁止真实训练，即使本机有 GPU。"
            "确认这是本机私有任务后，显式设置 MINIME_TESTS_ALLOW_TRAIN=1 才放行。"
        )


def detect_hardware(torch_module: Any = None, which: Any = None) -> dict[str, Any]:
    """检测 *训练进程实际可用的* CUDA，而不把仅有驱动误认为可训练。"""
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[no-redef]
        except (ImportError, OSError):
            torch_module = None

    finder = which or shutil.which
    nvidia_smi_available = finder("nvidia-smi") is not None
    cuda_available = False
    bf16_supported = False
    gpu_name = None
    if torch_module is not None:
        try:
            cuda_available = bool(torch_module.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch_module.cuda.get_device_name(0))
                bf16_supported = bool(torch_module.cuda.is_bf16_supported())
        except (AttributeError, RuntimeError):
            # 损坏/不完整的 torch 安装必须走明确的 CPU 提示，而不是猜有 GPU。
            cuda_available = False
            gpu_name = None

    if cuda_available:
        message = f"检测到 CUDA GPU：{gpu_name or '未知型号'}；真实后端默认使用 4bit QLoRA。"
    elif nvidia_smi_available:
        message = (
            "检测到 NVIDIA 驱动工具，但当前 torch 无法使用 CUDA；"
            "只能玩具规模冒烟（CPU LoRA，最多 2 步）。"
        )
    else:
        message = "未检测到可用 CUDA GPU：只能玩具规模冒烟（CPU LoRA，最多 2 步）。"
    return {
        "torch_available": torch_module is not None,
        "cuda_available": cuda_available,
        "bf16_supported": bf16_supported,
        "gpu_name": gpu_name,
        "nvidia_smi_available": nvidia_smi_available,
        "device": "cuda" if cuda_available else "cpu",
        "message": message,
    }


def convert_sharegpt_dataset(
    dataset_path: str | Path,
    conversion_dir: str | Path,
    dataset_name: str = "minime_train",
) -> dict:
    """把项目 JSONL 转成 LLaMA-Factory 的 ShareGPT JSON 与 dataset_info.json。"""
    conversations = load_jsonl(dataset_path)
    if not conversations:
        raise ValueError("数据集为空，拒绝生成真实训练配置")
    conversion_path = ensure_external_output(conversion_dir)
    conversion_path.mkdir(parents=True, exist_ok=True)

    # LLaMA-Factory 的 JSON 数据集使用数组；内容仍逐条经过项目 schema 校验，
    # 不做任何文本改写，保证原始 dataset_hash 能追溯到本次训练语料。
    train_path = conversion_path / "train.json"
    train_path.write_text(
        json.dumps(conversations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    info = {
        dataset_name: {
            "file_name": train_path.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        }
    }
    info_path = conversion_path / "dataset_info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "dataset_name": dataset_name,
        "dataset_dir": str(conversion_path),
        "train_file": str(train_path),
        "dataset_info": str(info_path),
        "num_conversations": len(conversations),
    }


def build_training_config(
    *,
    base_model_version: str,
    lora_config: dict,
    seed: int,
    dataset_dir: str | Path,
    out_dir: str | Path,
    hardware: dict[str, Any],
    max_steps: int | None = None,
    learning_rate: float | None = None,
    cutoff_len: int = DEFAULT_CUTOFF_LEN,
    template: str = "qwen",
    quantization_bit: int | None = 4,
    dataset_name: str = "minime_train",
) -> dict:
    """生成 LLaMA-Factory SFT 配置；CPU 自动降级为两步以内 LoRA 冒烟。"""
    rank = int(lora_config.get("rank", 8))
    alpha = int(lora_config.get("alpha", rank * 2))
    dropout = float(lora_config.get("dropout", 0.05))
    targets = lora_config.get("target_modules", ["q_proj", "v_proj"])
    if isinstance(targets, list):
        targets = ",".join(str(item) for item in targets)
    rate = float(learning_rate or lora_config.get("learning_rate", DEFAULT_LEARNING_RATE))
    if rank <= 0 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("LoRA rank/alpha 必须为正数，dropout 必须在 [0, 1) 内")
    if not str(targets).strip():
        raise ValueError("LoRA target_modules 不能为空")
    if rate <= 0 or cutoff_len < 16:
        raise ValueError("learning_rate 必须为正数，cutoff_len 至少为 16")
    if max_steps is not None and max_steps == 0:
        raise ValueError("max_steps 不能为 0；GPU 不限步数请使用 -1")

    cuda = bool(hardware["cuda_available"])
    if cuda:
        effective_max_steps = -1 if max_steps is None else max_steps
        epochs = 3.0
    else:
        # CPU 只验证真实框架接线：强行限制在两步内，避免用户误把小数据冒烟当成真训。
        effective_max_steps = CPU_SMOKE_MAX_STEPS if max_steps is None else min(max_steps, 2)
        if effective_max_steps < 0:
            effective_max_steps = CPU_SMOKE_MAX_STEPS
        epochs = 1.0

    config = {
        "model_name_or_path": base_model_version,
        "trust_remote_code": True,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "dataset": dataset_name,
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "template": template,
        # 1024 token 是显存与多轮上下文的折中；7B/8GB 不应直接拉到 4096。
        "cutoff_len": cutoff_len,
        "max_samples": None,
        "overwrite_cache": True,
        "preprocessing_num_workers": 1,
        # rank 8 + q/v 投影优先控制显存；小样本风格迁移不需要一开始全层插入。
        "lora_rank": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "lora_target": str(targets),
        # LoRA 常用 1e-4； toy n-gram 的 rank 只是复现字段，真实后端才真正消费它。
        "learning_rate": rate,
        "num_train_epochs": epochs,
        "max_steps": effective_max_steps,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8 if cuda else 1,
        "gradient_checkpointing": cuda,
        "seed": seed,
        "logging_steps": 1,
        "save_steps": 100,
        "save_total_limit": 1,
        "output_dir": str(Path(out_dir).resolve() / "adapter"),
        "overwrite_output_dir": False,
        # 禁止 W&B 等外部上报：真实语料、loss 与权重都不得离开本机。
        "report_to": "none",
        "plot_loss": False,
        "fp16": cuda and not hardware.get("bf16_supported", False),
        "bf16": cuda and bool(hardware.get("bf16_supported", False)),
    }
    if cuda and quantization_bit is not None:
        if quantization_bit not in {4, 8}:
            raise ValueError("QLoRA quantization_bit 只支持 4 或 8")
        # 4bit 是 8GB 显存跑 7B 的关键；CPU bitsandbytes 不可移植，故仅 CUDA 启用。
        config["quantization_bit"] = quantization_bit
        config["quantization_method"] = "bitsandbytes"
    return config


def write_yaml_compatible_json(config: dict, path: str | Path) -> Path:
    """JSON 是 YAML 子集，无需为核心包增加 PyYAML 依赖。"""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return config_path


def require_llamafactory_cli() -> str:
    executable = shutil.which("llamafactory-cli")
    if not executable:
        raise RealBackendError(
            "未找到 llamafactory-cli。请用 Python 3.12 环境执行 "
            'pip install -e ".[train]"，并确认该环境的 Scripts/bin 已加入 PATH。'
        )
    return executable


def _run_checked(command: list[str], *, env: dict[str, str], timeout_seconds: int) -> None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            env=env,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise RealBackendError(
            f"外部训练/导出超过 {timeout_seconds} 秒，已终止：{command[0]}"
        ) from exc
    except OSError as exc:
        raise RealBackendError(f"无法启动外部工具 {command[0]}：{exc}") from exc
    if completed.returncode != 0:
        raise RealBackendError(
            f"外部工具失败（退出码 {completed.returncode}）：{command[0]}。"
            "请查看上方 LLaMA-Factory/llama.cpp 日志；真实产物仍只保存在本机。"
        )


def run_llamafactory_training(
    *,
    dataset_path: str | Path,
    conversations: list[dict],
    eval_count: int,
    seed: int,
    base_model_version: str,
    lora_config: dict,
    out_dir: str | Path | None,
    max_steps: int | None = None,
    learning_rate: float | None = None,
    cutoff_len: int = DEFAULT_CUTOFF_LEN,
    template: str = "qwen",
    quantization_bit: int | None = 4,
    timeout_seconds: int = 1800,
) -> dict:
    """执行真实训练；调用方已先通过四要素与评测集泄漏硬闸。"""
    require_real_training_allowed()
    run_dir = ensure_external_output(out_dir or new_default_run_dir())
    hardware = detect_hardware()
    print(hardware["message"])
    executable = require_llamafactory_cli()

    converted = convert_sharegpt_dataset(dataset_path, run_dir / "llamafactory_data")
    config = build_training_config(
        base_model_version=base_model_version,
        lora_config=lora_config,
        seed=seed,
        dataset_dir=converted["dataset_dir"],
        out_dir=run_dir,
        hardware=hardware,
        max_steps=max_steps,
        learning_rate=learning_rate,
        cutoff_len=cutoff_len,
        template=template,
        quantization_bit=quantization_bit,
    )
    config_path = write_yaml_compatible_json(config, run_dir / "train_config.yaml")
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    _run_checked([executable, "train", str(config_path)], env=env, timeout_seconds=timeout_seconds)

    adapter_dir = run_dir / "adapter"
    if not (adapter_dir / "adapter_config.json").is_file():
        raise RealBackendError(
            f"LLaMA-Factory 已退出但未找到 adapter_config.json：{adapter_dir}，拒绝伪报训练成功。"
        )
    report = {
        "seed": seed,
        "base_model_version": base_model_version,
        "lora_config": lora_config,
        "dataset_hash": dataset_hash(dataset_path),
        "num_conversations": len(conversations),
        "eval_conversations_checked": eval_count,
        "backend": "llamafactory-qlora"
        if hardware["cuda_available"]
        else "llamafactory-lora-cpu-smoke",
        "adapter_dir": str(adapter_dir),
        "config_path": str(config_path),
        "hardware": hardware,
        "note": "真实 adapter 与语料转换副本均在仓库外；默认永不出本机、不入库。",
    }
    report_path = run_dir / "train_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
