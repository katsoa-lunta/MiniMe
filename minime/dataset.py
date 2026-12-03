"""ShareGPT 风格 JSONL 的读写与哈希工具。

所有中间产物也走这里落盘：写入即校验，保证每一步产物都可独立 diff 和抽查。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .schema import validate_conversation


def canonical_conversation(obj: dict) -> str:
    """会话的规范化字符串（键排序、不转义中文），用于哈希与 diff。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def conversation_hash(obj: dict) -> str:
    """单条会话的内容哈希（SHA256）。"""
    return hashlib.sha256(canonical_conversation(obj).encode("utf-8")).hexdigest()


def load_jsonl(path: str | Path, validate: bool = True) -> list[dict]:
    """读取 JSONL 数据集；默认逐条校验格式。"""
    conversations = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if validate:
                try:
                    validate_conversation(obj)
                except Exception as exc:
                    raise ValueError(f"{file_path}:{line_no} 格式非法：{exc}") from exc
            conversations.append(obj)
    return conversations


def write_jsonl(conversations: list[dict], path: str | Path) -> None:
    """写入 JSONL 数据集；写入前逐条校验，写出的每一行都符合 schema。"""
    for obj in conversations:
        validate_conversation(obj)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for obj in conversations:
            handle.write(canonical_conversation(obj) + "\n")


def dataset_hash(path: str | Path) -> str:
    """数据集文件级哈希（SHA256，字节级），用于可复现性记录。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def conversation_hashes(conversations: list[dict]) -> set[str]:
    """一批会话的内容哈希集合，用于防泄漏比对。"""
    return {conversation_hash(obj) for obj in conversations}
