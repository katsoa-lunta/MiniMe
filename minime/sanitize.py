"""清洗红线（等同安全闸）。

默认剔除：手机号、邮箱、身份证样式、支付账号、详细地址、真实姓名直呼。
每剔除一类必须有计数报告，不许静默吞数据。

真实姓名词表为外部配置（默认从 ``~/.config/minime/names.txt`` 或
环境变量 ``MINIME_NAME_LIST`` 指定的文件读取），词表本身不入库。
改动本文件的清洗规则时，必须在 tests/test_sanitize.py 补对抗用例。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# 占位符统一用中文，避免清洗产物里残留任何原始字符片段。
PLACEHOLDERS = {
    "手机号": "[手机号]",
    "邮箱": "[邮箱]",
    "身份证": "[身份证]",
    "支付账号": "[支付账号]",
    "地址": "[地址]",
    "姓名": "[姓名]",
}

# 顺序即正义：先匹配长数字串（身份证、支付账号），再匹配手机号，
# 否则 16 位卡号里会"吞"掉一个假手机号，计数报告就不准了。
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # 身份证：15 位旧号或 18 位新号；两侧加数字边界，
    # 防止从 16 位银行卡号中间截出一段假身份证。
    ("身份证", re.compile(r"(?<!\d)(?:\d{17}[\dXx]|\d{15})(?!\d)")),
    # 支付账号：16~19 位连续数字（银行卡/支付账户常见长度）。
    ("支付账号", re.compile(r"(?<!\d)\d{16,19}(?!\d)")),
    # 手机号：大陆 11 位移动号码段。
    ("手机号", re.compile(r"1[3-9]\d{9}")),
    ("邮箱", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    # 详细地址：含行政区层级（省/市/区/县/镇/村）且带路/街/号/栋/室等
    # 落点描述才判定——只出现"北京"不算详细地址，避免误伤普通地名；
    # 落点之后的门牌号段一路贪婪吃到标点为止，保证"几栋几单元几室"不残留。
    (
        "地址",
        re.compile(
            r"(?:[\u4e00-\u9fff]{1,6}(?:省|市|区|县|镇|村)){1,3}"
            r"[\u4e00-\u9fff\d]*?"
            r"(?:路|街|巷|号|栋|号楼|单元|室)[\u4e00-\u9fff\d]*"
        ),
    ),
)

DEFAULT_NAME_LIST_PATH = Path.home() / ".config" / "minime" / "names.txt"


def load_name_list(path: str | None = None) -> list[str]:
    """加载真实姓名词表（词表本身不入库）。

    优先级：显式 path > 环境变量 MINIME_NAME_LIST > 默认配置路径。
    文件不存在时返回空词表（即不做姓名剔除），绝不静默失败。
    """
    chosen = path or os.environ.get("MINIME_NAME_LIST") or str(DEFAULT_NAME_LIST_PATH)
    name_path = Path(chosen)
    if not name_path.exists():
        return []
    names = []
    for line in name_path.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        # 过短的词（<2 字）极易误伤日常用语，直接拒绝接受。
        if name and len(name) >= 2:
            names.append(name)
    return names


@dataclass
class SanitizeReport:
    """清洗计数报告：每剔除一类都计数，不许静默吞数据。"""

    scanned: int = 0
    counts: dict[str, int] = field(default_factory=lambda: dict.fromkeys(PLACEHOLDERS, 0))
    name_list_loaded: bool = False
    name_count: int = 0

    @property
    def total_redactions(self) -> int:
        return sum(self.counts.values())

    def to_dict(self) -> dict:
        return {
            "scanned_messages": self.scanned,
            "total_redactions": self.total_redactions,
            "counts_by_category": dict(self.counts),
            "name_list_loaded": self.name_list_loaded,
            "name_entries": self.name_count,
        }


def sanitize_text(
    text: str,
    names: list[str] | None = None,
    report: SanitizeReport | None = None,
) -> str:
    """清洗单条文本，返回清洗后的文本；计数累计到 report（如提供）。"""
    if report is not None:
        report.scanned += 1
    cleaned = text
    for category, pattern in _RULES:
        cleaned, n = pattern.subn(PLACEHOLDERS[category], cleaned)
        if n and report is not None:
            report.counts[category] += n
    if names:
        for name in names:
            occurrences = cleaned.count(name)
            if occurrences:
                cleaned = cleaned.replace(name, PLACEHOLDERS["姓名"])
                if report is not None:
                    report.counts["姓名"] += occurrences
    return cleaned
