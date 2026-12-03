"""聊天导出清洗管线：原始导出（编造格式）→ ShareGPT 风格 JSONL。

原始导出格式（合成的演示格式，仅示例）::

    {
      "exported_at": "2026-01-01T00:00:00",
      "sessions": [
        {
          "session_id": "s1",
          "messages": [
            {"sender": "我", "time": "10:00", "text": "……"},
            {"sender": "朋友A", "time": "10:01", "text": "……"}
          ]
        }
      ]
    }

清洗流程：发送者映射为角色（self_name → assistant，其余 → user）→
按会话聚合 → 每条文本过 sanitize 红线 → 产出 ShareGPT JSONL +
sanitize_report.json（计数报告，不许静默吞数据）。
"""

from __future__ import annotations

import json
from pathlib import Path

from .dataset import write_jsonl
from .sanitize import SanitizeReport, sanitize_text


def clean_raw_export(
    raw_path: str | Path,
    out_path: str | Path,
    self_name: str,
    names: list[str] | None = None,
) -> tuple[SanitizeReport, int]:
    """清洗原始导出为 ShareGPT JSONL。

    返回 (计数报告, 会话条数)；同时在 out_path 旁落盘 sanitize_report.json。
    """
    raw_path = Path(raw_path)
    out_path = Path(out_path)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("sessions"), list):
        raise ValueError("原始导出必须是含 sessions 列表的 JSON 对象")

    report = SanitizeReport(
        name_list_loaded=bool(names),
        name_count=len(names or []),
    )
    conversations = []
    for session in raw["sessions"]:
        messages = session.get("messages")
        if not isinstance(messages, list) or not messages:
            continue
        cleaned_messages = []
        for message in messages:
            sender = message.get("sender", "")
            role = "assistant" if sender == self_name else "user"
            text = message.get("text", "")
            if not isinstance(text, str) or not text.strip():
                # 空消息没有信息价值，但要在报告里留下痕迹，不算静默吞数据。
                report.counts.setdefault("空消息跳过", 0)
                report.counts["空消息跳过"] += 1
                continue
            cleaned = sanitize_text(text, names=names, report=report)
            if cleaned.strip():
                cleaned_messages.append({"role": role, "content": cleaned})
        if cleaned_messages:
            conversations.append({"messages": cleaned_messages})

    write_jsonl(conversations, out_path)
    report_path = out_path.parent / (out_path.stem + "_sanitize_report.json")
    report_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report, len(conversations)
