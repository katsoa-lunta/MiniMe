"""玩具推理：用玩具权重做风格模仿生成（确定性）。

贪心解码 + 最长上下文回退：每一步优先用最长的历史上下文查计数表，
查不到就逐级缩短，直到 1 元；计数并列时取 Unicode 码位最小者——
不引入任何随机性，同样的输入永远产出同样的输出。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .train import MAX_ORDER


def load_weights(path: str | Path) -> dict:
    weights = json.loads(Path(path).read_text(encoding="utf-8"))
    if weights.get("model_type") != "char_ngram":
        raise ValueError(f"不支持的玩具权重类型：{weights.get('model_type')!r}")
    return weights


def _best_next(counts: dict[str, int]) -> str | None:
    """取计数最大的字符；并列取码位最小者，保证确定性。"""
    if not counts:
        return None
    best_char = None
    best_count = -1
    for char, count in counts.items():
        if count > best_count or (count == best_count and (best_char is None or char < best_char)):
            best_char = char
            best_count = count
    return best_char


def generate(weights: dict, user_text: str, max_chars: int = 80) -> str:
    """给定用户输入，生成分身回复（确定性贪心解码）。

    从「U: {用户输入}\nA: 」的结尾开始逐字续写，遇到换行
    （一轮对话结束）即停止。
    """
    all_counts = weights["counts"]
    max_order = weights.get("max_order", MAX_ORDER)
    context = f"U: {user_text}\nA: "
    output = []
    for _ in range(max_chars):
        nxt = None
        # 最长上下文优先，逐级回退到 1 元。
        for order in range(min(max_order, len(context)), 0, -1):
            key = context[-order:]
            sub = all_counts.get(str(order), {}).get(key)
            if sub:
                nxt = _best_next(sub)
                break
        if nxt is None or nxt == "\n":
            break
        output.append(nxt)
        context += nxt
    return "".join(output)


def run_gguf_inference(
    *,
    model_path: str | Path,
    prompt: str,
    llama_cpp_dir: str | Path,
    max_tokens: int = 128,
    temperature: float = 0.7,
    timeout_seconds: int = 300,
) -> list[str]:
    """用本机 llama.cpp 对合并后的 GGUF 做单轮对话推理。

    llama.cpp 不直接加载 LoRA adapter；先经 ``minime export`` 合并并转成 GGUF。
    玩具 ``generate`` 仍只读 weights.json，两条推理路径互不混淆。
    """
    from .gguf import find_llama_cli
    from .llamafactory import RealBackendError, ensure_external_output

    model = ensure_external_output(model_path)
    if not model.is_file() or model.suffix.lower() != ".gguf":
        raise RealBackendError(f"GGUF 模型不存在或扩展名非法：{model}")
    if not prompt.strip() or max_tokens <= 0 or temperature < 0:
        raise RealBackendError("prompt 不能为空，max_tokens 必须为正数，temperature 不能为负数")
    llama_cli = find_llama_cli(llama_cpp_dir)
    command = [
        str(llama_cli),
        "-m",
        str(model),
        "-cnv",
        "--single-turn",
        "-p",
        prompt,
        "-n",
        str(max_tokens),
        "--temp",
        str(temperature),
    ]
    try:
        completed = subprocess.run(command, check=False, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        raise RealBackendError(f"llama.cpp 推理超过 {timeout_seconds} 秒，已终止") from exc
    except OSError as exc:
        raise RealBackendError(f"无法启动 llama-cli：{exc}") from exc
    if completed.returncode != 0:
        raise RealBackendError(f"llama-cli 推理失败（退出码 {completed.returncode}）")
    return command
