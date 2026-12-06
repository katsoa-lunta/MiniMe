"""Regenerate docs/demo.png from the checked-in synthetic fixtures.

Requires Pillow (``python -m pip install Pillow``). The toy pipeline is executed
for real in a temporary directory inside tools/; only the rendered PNG is kept.
No network, real chats, real weights, or real generation samples are used.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minime.export import clean_raw_export  # noqa: E402
from minime.infer import generate, load_weights  # noqa: E402
from minime.train import train  # noqa: E402

OUTPUT = ROOT / "docs" / "demo.png"
RAW_FIXTURE = ROOT / "tests" / "fixtures" / "raw_export_synthetic.json"
PROMPT = "周末去爬山不？"


def run_synthetic_pipeline(work_dir: Path) -> dict:
    """Run clean -> toy train -> generate and return only synthetic demo values."""
    cleaned = work_dir / "cleaned.jsonl"
    sanitize_report, conversation_count = clean_raw_export(
        RAW_FIXTURE,
        cleaned,
        self_name="我",
    )
    run_dir = work_dir / "run"
    train_report = train(
        dataset_path=cleaned,
        seed=42,
        base_model_version="toy-base-v0",
        lora_config={"rank": 8, "alpha": 16},
        out_dir=run_dir,
    )
    response = generate(load_weights(run_dir / "weights.json"), PROMPT)
    if not response:
        raise RuntimeError("The synthetic toy pipeline generated an empty response")
    return {
        "conversations": conversation_count,
        "sanitize": sanitize_report.to_dict(),
        "train": train_report,
        "prompt": PROMPT,
        "response": response,
    }


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        try:
            return ImageFont.truetype(str(path), size=size)
        except OSError:
            continue
    raise RuntimeError(f"No usable font found; tried: {', '.join(candidates)}")


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    """Prefer fixed-pitch fonts, with a CJK fallback for the synthetic Chinese reply."""
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    mono = [
        os.environ.get("MINIME_DEMO_MONO_FONT", ""),
        str(windows / "consola.ttf"),
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
    ]
    bold = [
        os.environ.get("MINIME_DEMO_MONO_BOLD_FONT", ""),
        str(windows / "consolab.ttf"),
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
    ]
    cjk = [
        os.environ.get("MINIME_DEMO_CJK_FONT", ""),
        "/usr/share/fonts/opentype/noto/NotoSansMonoCJK-Regular.ttc",
        str(windows / "NotoSansSC-VF.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        str(windows / "msyh.ttc"),
        str(windows / "simsunb.ttf"),
    ]
    return {
        "body": _load_font(mono, 25),
        "bold": _load_font(bold, 25),
        "small": _load_font(mono, 20),
        "title": _load_font(bold, 23),
        "cjk": _load_font(cjk, 25),
    }


def render_demo(result: dict, output: Path) -> None:
    """Render actual pipeline results as a dark, terminal-style PNG."""
    fonts = load_fonts()
    image = Image.new("RGB", (1800, 1120), "#0d1117")
    draw = ImageDraw.Draw(image)

    # macOS-inspired terminal chrome; the content remains a real local CLI run.
    draw.rounded_rectangle(
        (24, 24, 1776, 1096),
        radius=24,
        fill="#0d1117",
        outline="#30363d",
        width=2,
    )
    draw.rounded_rectangle((25, 25, 1775, 93), radius=23, fill="#161b22")
    draw.rectangle((25, 70, 1775, 93), fill="#161b22")
    draw.line((25, 93, 1775, 93), fill="#30363d", width=2)
    for x, color in ((60, "#ff5f57"), (94, "#febc2e"), (128, "#28c840")):
        draw.ellipse((x - 10, 49, x + 10, 69), fill=color)
    draw.text(
        (900, 58),
        "minime — local digital-twin pipeline",
        font=fonts["title"],
        fill="#c9d1d9",
        anchor="mm",
    )
    draw.text(
        (1718, 59),
        "SYNTHETIC DATA ONLY",
        font=fonts["small"],
        fill="#7ee787",
        anchor="rm",
    )

    def needs_cjk(char: str) -> bool:
        codepoint = ord(char)
        return (
            0x2E80 <= codepoint <= 0x9FFF
            or 0x3000 <= codepoint <= 0x303F
            or 0xFF00 <= codepoint <= 0xFFEF
        )

    def mixed_text(x: int, y: int, text: str, color: str) -> None:
        """Keep ASCII fixed-pitch while using a real CJK glyph font where needed."""
        cursor = float(x)
        for char in text:
            font = fonts["cjk"] if needs_cjk(char) else fonts["body"]
            draw.text((cursor, y), char, font=font, fill=color)
            cursor += draw.textlength(char, font=font)

    def rich_line(x: int, y: int, parts: list[tuple[str, str]]) -> None:
        cursor = x
        for text, color in parts:
            mixed_text(cursor, y, text, color)
            cursor += int(sum(draw.textlength(char, font=fonts["body"]) for char in text))

    def heading(y: int, number: str, title: str, color: str) -> None:
        draw.text((72, y), number, font=fonts["small"], fill=color)
        draw.text((122, y - 3), title, font=fonts["bold"], fill="#f0f6fc")
        draw.line((72, y + 38, 1728, y + 38), fill="#21262d", width=2)

    sanitize = result["sanitize"]
    counts = sanitize["counts_by_category"]
    report = result["train"]

    heading(126, "01", "CLEAN / PRIVACY SANITIZE GATE", "#7ee787")
    clean_command = (
        "minime clean --raw raw_export_synthetic.json --out cleaned.jsonl --self-name 我"
    )
    rich_line(72, 184, [("$ ", "#7ee787"), (clean_command, "#e6edf3")])
    clean_status = (
        f"{result['conversations']} synthetic conversations  |  "
        f"{sanitize['scanned_messages']} messages scanned"
    )
    rich_line(72, 226, [("OK  ", "#7ee787"), (clean_status, "#c9d1d9")])
    draw.text(
        (72, 268),
        "LEAK PATTERNS INTERCEPTED — counted, never silently dropped",
        font=fonts["body"],
        fill="#f2cc60",
    )
    draw.text(
        (72, 310),
        f"phone {counts['手机号']}    email {counts['邮箱']}    "
        f"national_id {counts['身份证']}    payment_account {counts['支付账号']}    "
        f"address {counts['地址']}    real_name {counts['姓名']}",
        font=fonts["body"],
        fill="#79c0ff",
    )
    draw.text(
        (1430, 268),
        f"total_redactions = {sanitize['total_redactions']}",
        font=fonts["small"],
        fill="#ffa657",
    )

    heading(382, "02", "TRAIN / REPRODUCIBILITY CONTRACT", "#79c0ff")
    train_command = "minime train --backend toy --dataset cleaned.jsonl --seed 42 ..."
    rich_line(72, 440, [("$ ", "#7ee787"), (train_command, "#e6edf3")])
    rich_line(
        72,
        482,
        [
            ("OK  ", "#7ee787"),
            ("train_report.json written  |  backend=toy-char-ngram", "#c9d1d9"),
        ],
    )
    draw.text((94, 528), "seed", font=fonts["body"], fill="#79c0ff")
    draw.text((380, 528), str(report["seed"]), font=fonts["body"], fill="#e6edf3")
    draw.text((94, 568), "base_model_version", font=fonts["body"], fill="#79c0ff")
    draw.text(
        (380, 568),
        report["base_model_version"],
        font=fonts["body"],
        fill="#e6edf3",
    )
    draw.text((94, 608), "lora_config", font=fonts["body"], fill="#79c0ff")
    draw.text(
        (380, 608),
        json.dumps(report["lora_config"], separators=(", ", ": ")),
        font=fonts["body"],
        fill="#e6edf3",
    )
    draw.text((94, 648), "dataset_hash", font=fonts["body"], fill="#79c0ff")
    draw.text(
        (380, 648),
        report["dataset_hash"],
        font=fonts["body"],
        fill="#e6edf3",
    )
    rich_line(
        72,
        700,
        [
            ("OK  ", "#7ee787"),
            ("4/4 required fields present  |  missing any one refuses training", "#7ee787"),
        ],
    )

    heading(772, "03", "GENERATE / DETERMINISTIC TOY OUTPUT", "#d2a8ff")
    generate_command = f'minime generate --weights weights.json --prompt "{result["prompt"]}"'
    rich_line(72, 830, [("$ ", "#7ee787"), (generate_command, "#e6edf3")])
    rich_line(94, 882, [("prompt  ", "#79c0ff"), (result["prompt"], "#c9d1d9")])
    rich_line(94, 926, [("MiniMe  ", "#d2a8ff"), (result["response"], "#f0f6fc")])
    rich_line(
        72,
        978,
        [
            ("OK  ", "#7ee787"),
            (
                "greedy decoding  |  toy weights  |  no network  |  synthetic corpus only",
                "#8b949e",
            ),
        ],
    )

    draw.line((56, 1034, 1744, 1034), fill="#30363d", width=2)
    draw.text((72, 1062), "LOCAL ONLY", font=fonts["small"], fill="#7ee787")
    draw.text(
        (290, 1062),
        "chats + weights + generated samples stay on your machine",
        font=fonts["small"],
        fill="#8b949e",
    )
    draw.text(
        (1728, 1062),
        "docs/demo.png",
        font=fonts["small"],
        fill="#6e7681",
        anchor="ra",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", optimize=True)


def main() -> None:
    tools_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix=".demo-", dir=tools_dir) as temporary:
        result = run_synthetic_pipeline(Path(temporary))
    render_demo(result, OUTPUT)
    print(f"Wrote {OUTPUT} from the real synthetic toy pipeline")
    print(f"Toy response: {result['response']}")


if __name__ == "__main__":
    main()
