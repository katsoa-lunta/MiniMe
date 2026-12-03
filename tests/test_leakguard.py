"""防泄漏硬闸测试：评测集哈希出现在训练数据里时拒绝启动。"""

import shutil
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.dataset import write_jsonl
from minime.train import LeakGuardError, train

FIXTURES = Path(__file__).parent / "fixtures"
DATASET = FIXTURES / "persona_synthetic.jsonl"
LORA = {"rank": 8, "alpha": 16}


def _kwargs(**overrides):
    base = {
        "dataset_path": DATASET,
        "seed": 42,
        "base_model_version": "toy-base-v0",
        "lora_config": LORA,
    }
    base.update(overrides)
    return base


class TestLeakGuard(unittest.TestCase):
    def test_eval_hash_in_training_data_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            # 把训练数据里的一条会话放进评测集——硬闸必须拒绝。
            leaked = {
                "messages": [
                    {"role": "user", "content": "周末干嘛去"},
                    {"role": "assistant", "content": "爬山啊，山是我的充电桩"},
                ]
            }
            write_jsonl([leaked], eval_dir / "eval.jsonl")
            out_dir = Path(tmp) / "out"
            with self.assertRaises(LeakGuardError):
                train(**_kwargs(out_dir=out_dir, eval_dir=eval_dir))
            # 拒绝启动时不许产出权重。
            self.assertFalse((out_dir / "weights.json").exists())

    def test_disjoint_eval_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            disjoint = {
                "messages": [
                    {"role": "user", "content": "喜欢吃辣吗"},
                    {"role": "assistant", "content": "微辣，辣椒是我的提神药"},
                ]
            }
            write_jsonl([disjoint], eval_dir / "eval.jsonl")
            report = train(**_kwargs(out_dir=Path(tmp) / "out", eval_dir=eval_dir))
            self.assertEqual(report["eval_conversations_checked"], 1)

    def test_no_eval_dir_still_trains(self):
        # 没配评测目录时不影响训练，但报告如实记录检查了 0 条。
        with tempfile.TemporaryDirectory() as tmp:
            report = train(**_kwargs(out_dir=tmp, eval_dir=None))
            self.assertEqual(report["eval_conversations_checked"], 0)

    def test_empty_eval_dir_still_trains(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            report = train(**_kwargs(out_dir=Path(tmp) / "out", eval_dir=eval_dir))
            self.assertEqual(report["eval_conversations_checked"], 0)

    def test_guard_checks_all_eval_files(self):
        # 泄漏藏在第二个评测文件里也要被抓到。
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            ok = {
                "messages": [
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                ]
            }
            write_jsonl([ok], eval_dir / "a.jsonl")
            shutil.copyfile(DATASET, eval_dir / "b.jsonl")
            with self.assertRaises(LeakGuardError):
                train(**_kwargs(out_dir=Path(tmp) / "out", eval_dir=eval_dir))


if __name__ == "__main__":
    unittest.main()
