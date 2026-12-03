"""命令行入口：清洗 / 训练 / 评测 / 生成 / 打包 / 本地 Web 界面。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluate import evaluate
from .export import clean_raw_export
from .infer import generate, load_weights
from .package import PackageRefusedError, package_export
from .sanitize import load_name_list
from .train import LeakGuardError, TrainConfigError, train


def _load_lora_config(value: str) -> dict:
    """--lora-config 接受 JSON 字符串或指向 JSON 文件的路径。"""
    path = Path(value)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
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
    try:
        report = train(
            dataset_path=args.dataset,
            seed=args.seed,
            base_model_version=args.base_model,
            lora_config=args.lora_config,
            out_dir=args.out,
            eval_dir=args.eval_dir,
        )
    except (TrainConfigError, LeakGuardError) as exc:
        print(f"训练拒绝启动：{exc}", file=sys.stderr)
        return 2
    print(f"训练完成：{report['num_conversations']} 条会话，权重与报告已写入 {args.out}")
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

    train_parser = sub.add_parser("train", help="训练玩具权重（默认玩具管线）")
    train_parser.add_argument("--dataset", required=True, help="ShareGPT JSONL 数据集")
    train_parser.add_argument("--seed", type=int, default=None, help="随机种子（必填）")
    train_parser.add_argument("--base-model", default=None, help="基座模型版本（必填）")
    train_parser.add_argument(
        "--lora-config", type=_load_lora_config, default=None, help="LoRA 配置 JSON/文件（必填）"
    )
    train_parser.add_argument("--out", required=True, help="输出目录（权重与报告）")
    train_parser.add_argument("--eval-dir", default=None, help="评测集目录（防泄漏校验）")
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
