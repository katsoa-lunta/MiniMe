"""ShareGPT 风格 JSONL 的格式校验。

本项目最重要的约定：任何清洗器、过滤器、增强器的输入输出（含中间产物）
都必须是这个格式，这样每一步都能独立 diff 和抽查。
"""

from __future__ import annotations

# 只允许这三种角色，多余角色一律视为脏数据，拒绝放行。
ALLOWED_ROLES = ("system", "user", "assistant")


class SchemaError(ValueError):
    """数据集不符合 ShareGPT 风格 JSONL 约定时抛出。"""


def validate_conversation(obj: object) -> None:
    """校验单条会话，不合法则抛出 SchemaError。

    约定：
    - 顶层只有 "messages" 一个键（允许多余键缺失，不允许额外键混入，
      防止清洗器顺手把原始导出的元数据带进数据集）；
    - messages 为非空列表；
    - 每条消息恰好含 role/content 两键；
    - role ∈ {system, user, assistant}，content 为非空字符串。
    """
    if not isinstance(obj, dict):
        raise SchemaError(f"会话必须是 dict，实际为 {type(obj).__name__}")
    extra_keys = set(obj) - {"messages"}
    if extra_keys:
        raise SchemaError(f"会话含有多余键：{sorted(extra_keys)}")
    messages = obj.get("messages")
    if not isinstance(messages, list) or not messages:
        raise SchemaError("messages 必须是非空列表")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise SchemaError(f"messages[{index}] 必须是 dict")
        if set(message) != {"role", "content"}:
            raise SchemaError(f"messages[{index}] 必须恰好含 role/content 两键")
        if message["role"] not in ALLOWED_ROLES:
            raise SchemaError(f"messages[{index}] 的 role 非法：{message['role']!r}")
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise SchemaError(f"messages[{index}] 的 content 必须是非空字符串")
