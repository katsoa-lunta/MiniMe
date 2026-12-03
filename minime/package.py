"""导出打包：把允许分享的产物复制到导出目录，并校验不夹带语料/评测集。

红线：
- 拒绝打包 data/、datasets/、eval/ 目录下的任何产物；
- 拒绝打包 .jsonl 文件（语料与评测集的载体）；
- 对打包的文本产物做泄露模式扫描（手机号/邮箱/身份证等），命中即拒绝。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .sanitize import _RULES

FORBIDDEN_DIR_PARTS = {"data", "datasets", "eval"}
FORBIDDEN_SUFFIXES = {".jsonl"}


class PackageRefusedError(RuntimeError):
    """导出打包被红线拒绝时抛出。"""


def _check_single(src: Path) -> None:
    parts = set(src.parts)
    forbidden_parts = parts & FORBIDDEN_DIR_PARTS
    if forbidden_parts:
        raise PackageRefusedError(
            f"拒绝打包 {src}：路径位于 {sorted(forbidden_parts)} 目录下，"
            "导出物不许夹带语料/评测集。"
        )
    if src.suffix in FORBIDDEN_SUFFIXES:
        raise PackageRefusedError(f"拒绝打包 {src}：.jsonl 是语料/评测集专用格式，不许进入导出物。")
    # 只扫描文本类产物；二进制（如玩具权重 JSON 也算文本）按 UTF-8 尝试，
    # 解码失败即视为二进制跳过——玩具权重本身不含真实信息。
    try:
        text = src.read_text(encoding="utf-8")
    except (UnicodeDecodeError, IsADirectoryError):
        return
    for category, pattern in _RULES:
        if pattern.search(text):
            raise PackageRefusedError(f"拒绝打包 {src}：内容命中泄露模式「{category}」。")


def package_export(sources: list[str | Path], out_dir: str | Path) -> dict:
    """校验并复制导出物到 out_dir，返回打包报告。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    packaged = []
    for source in sources:
        src = Path(source)
        if not src.is_file():
            raise PackageRefusedError(f"拒绝打包 {src}：不是普通文件或不存在。")
        _check_single(src)
        dest = out_dir / src.name
        shutil.copyfile(src, dest)
        packaged.append(src.name)
    report = {
        "packaged_files": packaged,
        "out_dir": str(out_dir),
        "note": "导出打包校验通过：未夹带语料、评测集或命中泄露模式的内容。",
    }
    report_path = out_dir / "package_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
