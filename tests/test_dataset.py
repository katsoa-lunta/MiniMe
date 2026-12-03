"""数据集格式测试：ShareGPT JSONL 校验（含中间产物）。"""

import json
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.dataset import conversation_hash, load_jsonl, write_jsonl
from minime.schema import SchemaError, validate_conversation

FIXTURES = Path(__file__).parent / "fixtures"


def _conv(role_content_pairs):
    return {"messages": [{"role": r, "content": c} for r, c in role_content_pairs]}


class TestSchema(unittest.TestCase):
    def test_valid_conversation(self):
        validate_conversation(_conv([("user", "你好"), ("assistant", "你好呀")]))

    def test_extra_top_key_rejected(self):
        # 多余顶层键 = 清洗器把原始导出元数据混进来了，必须拒绝。
        obj = _conv([("user", "hi")])
        obj["session_id"] = "x"
        with self.assertRaises(SchemaError):
            validate_conversation(obj)

    def test_bad_role_rejected(self):
        with self.assertRaises(SchemaError):
            validate_conversation(_conv([("robot", "hi")]))

    def test_empty_content_rejected(self):
        with self.assertRaises(SchemaError):
            validate_conversation(_conv([("user", "  ")]))

    def test_empty_messages_rejected(self):
        with self.assertRaises(SchemaError):
            validate_conversation({"messages": []})


class TestJsonlIO(unittest.TestCase):
    def test_fixture_dataset_is_valid(self):
        conversations = load_jsonl(FIXTURES / "persona_synthetic.jsonl")
        self.assertGreaterEqual(len(conversations), 10)
        for obj in conversations:
            validate_conversation(obj)

    def test_write_validates_and_roundtrip(self):
        conversations = [
            _conv([("user", "a"), ("assistant", "b")]),
            _conv([("system", "s"), ("user", "c"), ("assistant", "d")]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            write_jsonl(conversations, path)
            self.assertEqual(load_jsonl(path), conversations)

    def test_write_refuses_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.jsonl"
            with self.assertRaises(SchemaError):
                write_jsonl([_conv([("bad", "x")])], path)

    def test_intermediate_product_is_sharegpt_jsonl(self):
        # 中间产物也是 ShareGPT JSONL：清洗管线的产物可直接被训练侧读取。
        from minime.export import clean_raw_export

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cleaned.jsonl"
            clean_raw_export(FIXTURES / "raw_export_synthetic.json", out, self_name="我")
            conversations = load_jsonl(out)
            self.assertEqual(len(conversations), 2)

    def test_conversation_hash_stable(self):
        obj = _conv([("user", "你好")])
        self.assertEqual(conversation_hash(obj), conversation_hash(obj))

    def test_load_error_mentions_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps(_conv([("robot", "x")])) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_jsonl(path)
            self.assertIn("格式非法", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
