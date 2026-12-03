"""端到端冒烟：清洗 → 玩具训练 → 推理 → 评测，秒级完成（离线、无 GPU）。"""

import json
import tempfile
import time
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.cli import main as cli_main
from minime.evaluate import evaluate
from minime.export import clean_raw_export
from minime.infer import generate, load_weights
from minime.train import train

FIXTURES = Path(__file__).parent / "fixtures"
DATASET = FIXTURES / "persona_synthetic.jsonl"


class TestEndToEndSmoke(unittest.TestCase):
    def test_clean_train_generate(self):
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            # 1. 清洗：合成原始导出 → ShareGPT JSONL。
            cleaned = Path(tmp) / "cleaned.jsonl"
            _, count = clean_raw_export(
                FIXTURES / "raw_export_synthetic.json", cleaned, self_name="我"
            )
            self.assertEqual(count, 2)

            # 2. 玩具训练：合成人设数据集 → 玩具权重。
            run_dir = Path(tmp) / "run"
            train(
                dataset_path=DATASET,
                seed=42,
                base_model_version="toy-base-v0",
                lora_config={"rank": 8, "alpha": 16},
                out_dir=run_dir,
            )
            weights_path = run_dir / "weights.json"
            self.assertTrue(weights_path.exists())
            self.assertTrue((run_dir / "train_report.json").exists())

            # 3. 玩具推理：风格模仿生成，确定性。
            weights = load_weights(weights_path)
            reply1 = generate(weights, "周末干嘛去")
            reply2 = generate(weights, "周末干嘛去")
            self.assertEqual(reply1, reply2)
            self.assertEqual(reply1, "爬山啊，山是我的充电桩")

            # 4. 评测：eval/ 与训练集不相交时给出指标。
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            eval_item = {
                "messages": [
                    {"role": "user", "content": "喝奶茶吗"},
                    {"role": "assistant", "content": "喝，三分糖是我的底线"},
                ]
            }
            (eval_dir / "eval.jsonl").write_text(
                json.dumps(eval_item, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            report = evaluate(weights_path, eval_dir, Path(tmp) / "eval_report.json")
            self.assertEqual(report["num_items"], 1)
            self.assertEqual(report["exact_match_rate"], 1.0)

        # 端到端必须秒级完成。
        self.assertLess(time.monotonic() - start, 30)

    def test_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            code = cli_main(
                [
                    "train",
                    "--dataset",
                    str(DATASET),
                    "--seed",
                    "42",
                    "--base-model",
                    "toy-base-v0",
                    "--lora-config",
                    '{"rank": 8}',
                    "--out",
                    str(run_dir),
                ]
            )
            self.assertEqual(code, 0)
            code = cli_main(
                [
                    "generate",
                    "--weights",
                    str(run_dir / "weights.json"),
                    "--prompt",
                    "周末干嘛去",
                ]
            )
            self.assertEqual(code, 0)
            # CLI 缺少可复现性要素时拒绝启动（退出码 2）。
            code = cli_main(
                [
                    "train",
                    "--dataset",
                    str(DATASET),
                    "--base-model",
                    "toy-base-v0",
                    "--lora-config",
                    '{"rank": 8}',
                    "--out",
                    str(Path(tmp) / "run2"),
                ]
            )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
