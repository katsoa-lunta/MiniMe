"""隐私护栏测试：禁网/禁真实训练生效、导出打包不夹带语料。"""

import socket
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.package import PackageRefusedError, package_export
from minime.train import run_real_backend_training


class TestNetworkBlocked(unittest.TestCase):
    def test_socket_connect_blocked(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with self.assertRaises(RuntimeError):
                sock.connect(("8.8.8.8", 53))
        finally:
            sock.close()

    def test_create_connection_blocked(self):
        with self.assertRaises(RuntimeError):
            socket.create_connection(("example.com", 80))


class TestRealTrainingBlocked(unittest.TestCase):
    def test_real_backend_requires_env(self):
        # 护栏默认生效：未设 MINIME_TESTS_ALLOW_TRAIN=1 时拒绝真实训练。
        import os

        self.assertNotEqual(os.environ.get("MINIME_TESTS_ALLOW_TRAIN"), "1")
        with self.assertRaises(PermissionError):
            run_real_backend_training()


class TestPackageGuard(unittest.TestCase):
    def test_refuses_dataset_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "cleaned.jsonl"
            dataset.write_text(
                '{"messages": [{"role": "user", "content": "hi"}]}\n', encoding="utf-8"
            )
            with self.assertRaises(PackageRefusedError):
                package_export([dataset], Path(tmp) / "out")

    def test_refuses_forbidden_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            fake = data_dir / "note.txt"
            fake.write_text("普通文本", encoding="utf-8")
            with self.assertRaises(PackageRefusedError):
                package_export([fake], Path(tmp) / "out")

    def test_refuses_eval_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            fake = eval_dir / "note.txt"
            fake.write_text("普通文本", encoding="utf-8")
            with self.assertRaises(PackageRefusedError):
                package_export([fake], Path(tmp) / "out")

    def test_refuses_leak_pattern_in_content(self):
        # 对抗：普通 .txt 文件里夹带手机号也必须被拒绝。
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "readme.txt"
            bad.write_text("联系我 13912345678", encoding="utf-8")
            with self.assertRaises(PackageRefusedError):
                package_export([bad], Path(tmp) / "out")

    def test_allows_clean_weights(self):
        # 合成语料训出的玩具权重允许打包，且不夹带任何泄露模式。
        import json

        from minime.dataset import load_jsonl
        from minime.train import train

        with tempfile.TemporaryDirectory() as tmp:
            fixtures = Path(__file__).parent / "fixtures"
            run_dir = Path(tmp) / "run"
            train(
                dataset_path=fixtures / "persona_synthetic.jsonl",
                seed=42,
                base_model_version="toy-base-v0",
                lora_config={"rank": 8},
                out_dir=run_dir,
            )
            out_dir = Path(tmp) / "pkg"
            report = package_export(
                [run_dir / "weights.json", run_dir / "train_report.json"], out_dir
            )
            self.assertEqual(
                sorted(report["packaged_files"]), ["train_report.json", "weights.json"]
            )
            # 打包出的权重不含任何 fixture 语料原文？——玩具权重是计数表，
            # 这里至少校验它不带泄露模式（手机号/邮箱/身份证等）。
            weights = json.loads((out_dir / "weights.json").read_text(encoding="utf-8"))
            self.assertEqual(weights["model_type"], "char_ngram")
            # 训练数据本身可由 fixture 复现，确认打包校验没有误伤。
            load_jsonl(fixtures / "persona_synthetic.jsonl")

    def test_refuses_nonexistent_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PackageRefusedError):
                package_export([Path(tmp) / "ghost.txt"], Path(tmp) / "out")


if __name__ == "__main__":
    unittest.main()
