"""命令行入口：清洗 / 双后端训练 / 评测 / 生成 / GGUF 导出与推理 / 打包。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import evaluate
from .export import clean_raw_export
from .gguf import export_gguf
from .infer import generate, load_weights, run_gguf_inference
from .llamafactory import DEFAULT_CUTOFF_LEN, RealBackendError
from .package import PackageRefusedError, package_export
from .sanitize import load_name_list
from .train import LeakGuardError, TrainConfigError, train


def _load_lora_config(value: str) -> dict:
    """--lora-config 接受 JSON 字符串或指向 JSON 文件的路径。"""
    path = Path(value)
    if path.is_file():
        parsed = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(
                f"--lora-config 既不是 JSON 字符串也不是文件路径：{exc}"
            ) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("--lora-config 必须是 JSON 对象")
    return parsed


def _cmd_clean(args: argparse.Namespace) -> int:
    names = load_name_list(args.name_list)
    report, count = clean_raw_export(args.raw, args.out, self_name=args.self_name, names=names)
    summary = report.to_dict()
    print(f"清洗完成：{count} 条会话 → {args.out}")
    print(f"剔除计数：{json.dumps(summary['counts_by_category'], ensure_ascii=False)}")
    print(f"计数报告已落盘：{Path(args.out).stem}_sanitize_report.json")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    backend_options = {}
    if args.backend == "llamafactory":
        backend_options = {
            "max_steps": args.max_steps,
            "learning_rate": args.learning_rate,
            "cutoff_len": args.cutoff_len,
            "template": args.template,
            "quantization_bit": args.quantization_bit,
            "timeout_seconds": args.timeout_seconds,
        }
    try:
        report = train(
            dataset_path=args.dataset,
            seed=args.seed,
            base_model_version=args.base_model,
            lora_config=args.lora_config,
            out_dir=args.out,
            eval_dir=args.eval_dir,
            backend=args.backend,
            **backend_options,
        )
    except (TrainConfigError, LeakGuardError, RealBackendError, PermissionError, ValueError) as exc:
        print(f"训练拒绝启动：{exc}", file=sys.stderr)
        return 2
    print(f"训练完成：{report['num_conversations']} 条会话，产物已写入仓库外/指定私有目录")
    if args.backend == "toy":
        print(f"玩具权重与报告：{args.out}")
    else:
        print(f"真实 adapter：{report['adapter_dir']}")
        print("隐私提醒：adapter、训练配置和语料转换副本均不得入库或外发。")
    print(f"数据集哈希：{report['dataset_hash']}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    report = evaluate(args.weights, args.eval_dir, args.out)
    print(
        f"评测完成：{report['num_items']} 条，完全匹配率 {report['exact_match_rate']:.2%}，"
        f"字符重合率 {report['avg_char_overlap']:.2%}"
    )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    weights = load_weights(args.weights)
    print(generate(weights, args.prompt, max_chars=args.max_chars))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    try:
        report = export_gguf(
            adapter_path=args.adapter,
            base_model_version=args.base_model,
            out_path=args.out,
            llama_cpp_dir=args.llama_cpp_dir,
            merge_dir=args.merge_dir,
            template=args.template,
            quantization=args.quantization,
            timeout_seconds=args.timeout_seconds,
        )
    except (RealBackendError, ValueError) as exc:
        print(f"GGUF 导出失败：{exc}", file=sys.stderr)
        return 2
    print(f"GGUF 导出完成：{report['gguf_path']}")
    print("合并模型、F16 中间产物与 GGUF 都是私有权重，不得入库或外发。")
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    try:
        run_gguf_inference(
            model_path=args.gguf,
            prompt=args.prompt,
            llama_cpp_dir=args.llama_cpp_dir,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout_seconds=args.timeout_seconds,
        )
    except RealBackendError as exc:
        print(f"真实模型推理失败：{exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_package(args: argparse.Namespace) -> int:
    try:
        report = package_export(args.files, args.out)
    except PackageRefusedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"打包完成：{len(report['packaged_files'])} 个文件 → {args.out}")
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    from .web import serve

    serve(args.weights, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minime",
        description="MiniMe：单机自用的数字分身微调本地工具（玩具管线默认离线可跑）。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    clean = sub.add_parser("clean", help="清洗原始聊天导出为 ShareGPT JSONL")
    clean.add_argument("--raw", required=True, help="原始导出 JSON 文件")
    clean.add_argument("--out", required=True, help="输出 ShareGPT JSONL 路径")
    clean.add_argument("--self-name", required=True, help="导出中代表自己的发送者名")
    clean.add_argument("--name-list", default=None, help="真实姓名词表路径（不入库）")
    clean.set_defaults(func=_cmd_clean)

    train_parser = sub.add_parser("train", help="训练玩具权重或 LLaMA-Factory 真实 adapter")
    train_parser.add_argument("--backend", choices=["toy", "llamafactory"], default="toy")
    train_parser.add_argument("--dataset", required=True, help="ShareGPT JSONL 数据集")
    train_parser.add_argument("--seed", type=int, default=None, help="随机种子（必填）")
    train_parser.add_argument("--base-model", default=None, help="基座模型版本/路径（必填）")
    train_parser.add_argument(
        "--lora-config", type=_load_lora_config, default=None, help="LoRA 配置 JSON/文件（必填）"
    )
    train_parser.add_argument(
        "--out",
        default=None,
        help="toy 必填；llamafactory 可省略，默认写系统用户数据目录且禁止仓库内路径",
    )
    train_parser.add_argument("--eval-dir", default=None, help="评测集目录（防泄漏校验）")
    train_parser.add_argument(
        "--max-steps", type=int, default=None, help="真实后端最大步数；CPU 强制≤2"
    )
    train_parser.add_argument("--learning-rate", type=float, default=None, help="真实后端学习率")
    train_parser.add_argument(
        "--cutoff-len", type=int, default=DEFAULT_CUTOFF_LEN, help="真实后端上下文截断长度"
    )
    train_parser.add_argument("--template", default="qwen", help="真实后端聊天模板（默认 qwen）")
    train_parser.add_argument(
        "--quantization-bit", type=int, choices=[4, 8], default=4, help="CUDA QLoRA 量化位数"
    )
    train_parser.add_argument(
        "--timeout-seconds", type=int, default=1800, help="真实外部训练硬时限（默认 1800 秒）"
    )
    train_parser.set_defaults(func=_cmd_train)

    eval_parser = sub.add_parser("eval", help="用 eval/ 评测集检验玩具权重")
    eval_parser.add_argument("--weights", required=True, help="玩具权重路径")
    eval_parser.add_argument("--eval-dir", required=True, help="评测集目录")
    eval_parser.add_argument("--out", required=True, help="eval_report.json 输出路径")
    eval_parser.set_defaults(func=_cmd_eval)

    gen = sub.add_parser("generate", help="用玩具权重做风格模仿生成（确定性）")
    gen.add_argument("--weights", required=True, help="玩具权重路径")
    gen.add_argument("--prompt", required=True, help="用户输入")
    gen.add_argument("--max-chars", type=int, default=80, help="最大生成字符数")
    gen.set_defaults(func=_cmd_generate)

    export_parser = sub.add_parser("export", help="真实 adapter 合并并导出/量化为 GGUF")
    export_parser.add_argument("--adapter", required=True, help="LLaMA-Factory adapter 目录")
    export_parser.add_argument("--base-model", required=True, help="原基座模型版本/本地路径")
    export_parser.add_argument("--out", required=True, help="仓库外目标 .gguf 文件")
    export_parser.add_argument("--llama-cpp-dir", required=True, help="llama.cpp 源码根目录")
    export_parser.add_argument("--merge-dir", default=None, help="合并模型目录（默认用户数据目录）")
    export_parser.add_argument("--template", default="qwen", help="训练时使用的聊天模板")
    export_parser.add_argument(
        "--quantization", default="Q4_K_M", help="llama-quantize 类型；f16 表示不量化"
    )
    export_parser.add_argument(
        "--timeout-seconds", type=int, default=1800, help="每步外部命令硬时限"
    )
    export_parser.set_defaults(func=_cmd_export)

    infer_parser = sub.add_parser("infer", help="用本机 llama.cpp 对 GGUF 做单轮对话推理")
    infer_parser.add_argument("--gguf", required=True, help="仓库外已合并的 GGUF 模型")
    infer_parser.add_argument("--prompt", required=True, help="单轮用户输入")
    infer_parser.add_argument("--llama-cpp-dir", required=True, help="llama.cpp 源码根目录")
    infer_parser.add_argument("--max-tokens", type=int, default=128, help="最大生成 token 数")
    infer_parser.add_argument("--temperature", type=float, default=0.7, help="采样温度")
    infer_parser.add_argument("--timeout-seconds", type=int, default=300, help="推理硬时限")
    infer_parser.set_defaults(func=_cmd_infer)

    pkg = sub.add_parser("package", help="导出打包（校验不夹带语料/评测集）")
    pkg.add_argument("--out", required=True, help="导出目录")
    pkg.add_argument("files", nargs="+", help="要打包的文件")
    pkg.set_defaults(func=_cmd_package)

    web = sub.add_parser("web", help="极简本地 Web 界面（仅绑 127.0.0.1）")
    web.add_argument("--weights", required=True, help="玩具权重路径")
    web.add_argument("--port", type=int, default=8765, help="监听端口")
    web.set_defaults(func=_cmd_web)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
