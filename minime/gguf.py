"""真实 adapter → 合并模型 → GGUF → 可选量化的本地导出链路。

LLaMA-Factory 负责 merge LoRA；llama.cpp 负责 HF→GGUF 与量化。两者都是用户
显式安装的本地外部工具，本模块只生成配置、编排命令并校验真实产物。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from .llamafactory import (
    RealBackendError,
    _run_checked,
    default_user_data_dir,
    ensure_external_output,
    require_llamafactory_cli,
    write_yaml_compatible_json,
)


def build_merge_config(
    *, adapter_path: str | Path, base_model_version: str, merge_dir: str | Path, template: str
) -> dict:
    """生成 LLaMA-Factory merge 配置；CPU merge 避免再占一份 CUDA 显存。"""
    return {
        "model_name_or_path": base_model_version,
        "adapter_name_or_path": str(Path(adapter_path).resolve()),
        "template": template,
        "finetuning_type": "lora",
        "trust_remote_code": True,
        "export_dir": str(Path(merge_dir).resolve()),
        "export_size": 2,
        "export_device": "cpu",
        "export_legacy_format": False,
    }


def _candidates(names: list[str]) -> list[str]:
    if os.name != "nt":
        return names
    return [name + suffix for name in names for suffix in ("", ".exe")]


def find_llama_cpp_file(llama_cpp_dir: str | Path, relative_candidates: list[str]) -> Path:
    root = Path(llama_cpp_dir).expanduser().resolve()
    for relative in relative_candidates:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    raise RealBackendError(
        f"在 {root} 未找到 {relative_candidates[0]}。请先按 README 编译/安装 llama.cpp，"
        "并通过 --llama-cpp-dir 指向其源码根目录。"
    )


def find_converter(llama_cpp_dir: str | Path) -> Path:
    return find_llama_cpp_file(llama_cpp_dir, ["convert_hf_to_gguf.py", "convert-hf-to-gguf.py"])


def find_quantizer(llama_cpp_dir: str | Path) -> Path:
    names = _candidates(
        [
            "build/bin/llama-quantize",
            "build/bin/Release/llama-quantize",
            "bin/llama-quantize",
            "llama-quantize",
        ]
    )
    root = Path(llama_cpp_dir).expanduser().resolve()
    for relative in names:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    on_path = shutil.which("llama-quantize")
    if on_path:
        return Path(on_path)
    raise RealBackendError(
        f"在 {root} 或 PATH 未找到 llama-quantize。请先编译 llama.cpp；"
        "如只需 F16，可使用 --quantization f16 跳过量化器。"
    )


def find_llama_cli(llama_cpp_dir: str | Path) -> Path:
    names = _candidates(
        [
            "build/bin/llama-cli",
            "build/bin/Release/llama-cli",
            "bin/llama-cli",
            "llama-cli",
        ]
    )
    root = Path(llama_cpp_dir).expanduser().resolve()
    for relative in names:
        candidate = root / relative
        if candidate.is_file():
            return candidate
    on_path = shutil.which("llama-cli")
    if on_path:
        return Path(on_path)
    raise RealBackendError(f"在 {root} 或 PATH 未找到 llama-cli，请先编译 llama.cpp。")


def build_convert_command(
    *,
    python_executable: str | Path,
    converter: str | Path,
    merge_dir: str | Path,
    outfile: str | Path,
) -> list[str]:
    return [
        str(python_executable),
        str(converter),
        str(Path(merge_dir).resolve()),
        "--outfile",
        str(Path(outfile).resolve()),
        "--outtype",
        "f16",
    ]


def build_quantize_command(
    *, quantizer: str | Path, source: str | Path, outfile: str | Path, quantization: str
) -> list[str]:
    return [
        str(quantizer),
        str(Path(source).resolve()),
        str(Path(outfile).resolve()),
        quantization.upper(),
    ]


def export_gguf(
    *,
    adapter_path: str | Path,
    base_model_version: str,
    out_path: str | Path,
    llama_cpp_dir: str | Path,
    merge_dir: str | Path | None = None,
    template: str = "qwen",
    quantization: str = "Q4_K_M",
    python_executable: str | Path | None = None,
    timeout_seconds: int = 1800,
) -> dict:
    """执行 merge → convert → quantize，返回只含路径与配置的报告。"""
    adapter = Path(adapter_path).expanduser().resolve()
    if not (adapter / "adapter_config.json").is_file():
        raise RealBackendError(f"真实 adapter 无效或缺少 adapter_config.json：{adapter}")
    output = ensure_external_output(out_path)
    if output.suffix.lower() != ".gguf":
        raise RealBackendError("--out 必须是 .gguf 文件路径，且必须位于仓库外")
    output.parent.mkdir(parents=True, exist_ok=True)

    merged = ensure_external_output(
        merge_dir or default_user_data_dir() / "exports" / f"{output.stem}-merged"
    )
    merge_config = build_merge_config(
        adapter_path=adapter,
        base_model_version=base_model_version,
        merge_dir=merged,
        template=template,
    )
    merge_config_path = write_yaml_compatible_json(
        merge_config, output.parent / f"{output.stem}_merge.yaml"
    )

    executable = require_llamafactory_cli()
    converter = find_converter(llama_cpp_dir)
    quant = quantization.upper()
    skip_quantization = quant in {"F16", "NONE"}
    quantizer = None if skip_quantization else find_quantizer(llama_cpp_dir)
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    _run_checked(
        [executable, "export", str(merge_config_path)], env=env, timeout_seconds=timeout_seconds
    )
    if not (merged / "config.json").is_file():
        raise RealBackendError(f"merge 后未找到模型 config.json：{merged}，停止 GGUF 转换")

    f16_path = output if skip_quantization else output.parent / f"{output.stem}_f16.gguf"
    convert_command = build_convert_command(
        python_executable=python_executable or sys.executable,
        converter=converter,
        merge_dir=merged,
        outfile=f16_path,
    )
    _run_checked(convert_command, env=env, timeout_seconds=timeout_seconds)
    if not f16_path.is_file():
        raise RealBackendError(f"转换命令结束但未生成 GGUF：{f16_path}")

    commands = [convert_command]
    if not skip_quantization:
        assert quantizer is not None
        quantize_command = build_quantize_command(
            quantizer=quantizer, source=f16_path, outfile=output, quantization=quant
        )
        _run_checked(quantize_command, env=env, timeout_seconds=timeout_seconds)
        commands.append(quantize_command)
        if not output.is_file():
            raise RealBackendError(f"量化命令结束但未生成目标 GGUF：{output}")

    report = {
        "backend": "llama.cpp",
        "base_model_version": base_model_version,
        "adapter_dir": str(adapter),
        "merged_dir": str(merged),
        "gguf_path": str(output),
        "quantization": "F16" if skip_quantization else quant,
        "commands": commands,
        "note": "合并模型、F16 中间产物和量化 GGUF 都是私有权重，默认永不出本机、不入库。",
    }
    report_path = output.parent / f"{output.stem}_export_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
