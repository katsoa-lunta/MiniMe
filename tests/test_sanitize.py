"""清洗红线的对抗用例：每类泄露模式 + 计数报告断言。

任何清洗规则改动都必须在这里补新的对抗用例，否则不许合并。
"""

import json
import tempfile
import unittest
from pathlib import Path

import _bootstrap  # noqa: F401  测试护栏：禁网/禁真实训练

from minime.export import clean_raw_export
from minime.sanitize import SanitizeReport, load_name_list, sanitize_text

FIXTURES = Path(__file__).parent / "fixtures"


class TestSanitizePatterns(unittest.TestCase):
    """每类泄露模式的对抗用例：断言文本被替换且计数准确。"""

    def _sanitize(self, text, names=None):
        report = SanitizeReport(name_list_loaded=bool(names), name_count=len(names or []))
        cleaned = sanitize_text(text, names=names, report=report)
        return cleaned, report

    def test_phone(self):
        cleaned, report = self._sanitize("我的新号码是13912345678，打这个就行")
        self.assertNotIn("13912345678", cleaned)
        self.assertIn("[手机号]", cleaned)
        self.assertEqual(report.counts["手机号"], 1)

    def test_phone_not_overmatched(self):
        # 对抗：普通数字组合（不足 11 位）不应误报手机号。
        cleaned, report = self._sanitize("一共 139 块钱，转你 12 次")
        self.assertEqual(cleaned, "一共 139 块钱，转你 12 次")
        self.assertEqual(report.counts["手机号"], 0)

    def test_email(self):
        cleaned, report = self._sanitize("讲义发 zhangsan@example.com 就行")
        self.assertNotIn("zhangsan@example.com", cleaned)
        self.assertEqual(report.counts["邮箱"], 1)

    def test_id_card_18(self):
        cleaned, report = self._sanitize("身份证号 110101199001011234 别外传")
        self.assertNotIn("110101199001011234", cleaned)
        self.assertEqual(report.counts["身份证"], 1)

    def test_id_card_15(self):
        cleaned, report = self._sanitize("老证件号 110101900101123")
        self.assertNotIn("110101900101123", cleaned)
        self.assertEqual(report.counts["身份证"], 1)

    def test_payment_account_not_eaten_by_id_card(self):
        # 对抗：16 位银行卡号不得被身份证规则吞掉半截，必须整体算支付账号。
        cleaned, report = self._sanitize("报销打 6222021234567890 这张卡")
        self.assertNotIn("6222021234567890", cleaned)
        self.assertEqual(report.counts["支付账号"], 1)
        self.assertEqual(report.counts["身份证"], 0)

    def test_payment_account_19(self):
        cleaned, report = self._sanitize("卡号 6222021234567890123")
        self.assertNotIn("6222021234567890123", cleaned)
        self.assertEqual(report.counts["支付账号"], 1)

    def test_address(self):
        cleaned, report = self._sanitize("我家住在杭州市西湖区文三路100号2栋3单元502室，到了打电话")
        self.assertNotIn("杭州市西湖区", cleaned)
        self.assertNotIn("502室", cleaned)
        self.assertEqual(report.counts["地址"], 1)
        self.assertIn("到了打电话", cleaned)

    def test_address_plain_city_not_flagged(self):
        # 对抗：只提城市名、无落点门牌，不算详细地址。
        cleaned, report = self._sanitize("我在北京待过几年")
        self.assertEqual(cleaned, "我在北京待过几年")
        self.assertEqual(report.counts["地址"], 0)

    def test_real_names_from_wordlist(self):
        cleaned, report = self._sanitize(
            "谭涞恩说代码要加注释，张伟也同意", names=["谭涞恩", "张伟"]
        )
        self.assertNotIn("谭涞恩", cleaned)
        self.assertNotIn("张伟", cleaned)
        self.assertEqual(report.counts["姓名"], 2)

    def test_wordlist_loaded_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            wordlist = Path(tmp) / "names.txt"
            wordlist.write_text("谭涞恩\n\n张\n", encoding="utf-8")
            names = load_name_list(str(wordlist))
            # 不足 2 字的词被拒绝接受，避免误伤日常用语。
            self.assertEqual(names, ["谭涞恩"])

    def test_missing_wordlist_returns_empty(self):
        self.assertEqual(load_name_list("/nonexistent/names.txt"), [])

    def test_scanned_count_and_no_silent_swallow(self):
        report = SanitizeReport()
        sanitize_text("第一条", report=report)
        sanitize_text("第二条 13800001234", report=report)
        self.assertEqual(report.scanned, 2)
        self.assertEqual(report.total_redactions, 1)


class TestCleanPipelineReport(unittest.TestCase):
    """端到端清洗管线：合成原始导出 → ShareGPT JSONL + 计数报告落盘。"""

    def test_clean_raw_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cleaned.jsonl"
            report, count = clean_raw_export(
                FIXTURES / "raw_export_synthetic.json", out, self_name="我"
            )
            self.assertEqual(count, 2)
            lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            # 角色映射：self_name → assistant，其余 → user。
            self.assertEqual(lines[0]["messages"][1]["role"], "assistant")
            self.assertEqual(lines[0]["messages"][0]["role"], "user")
            # 所有泄露模式都被剔除。
            all_text = json.dumps(lines, ensure_ascii=False)
            for leaked in (
                "13912345678",
                "zhangsan@example.com",
                "杭州市西湖区",
                "6222021234567890123",
                "110101199001011234",
            ):
                self.assertNotIn(leaked, all_text)
            # 计数报告：每类都有计数，不许静默吞数据。
            self.assertEqual(report.counts["手机号"], 1)
            self.assertEqual(report.counts["邮箱"], 1)
            self.assertEqual(report.counts["地址"], 1)
            self.assertEqual(report.counts["支付账号"], 1)
            self.assertEqual(report.counts["身份证"], 1)
            # 报告落盘，可供抽查。
            report_path = Path(tmp) / "cleaned_sanitize_report.json"
            self.assertTrue(report_path.exists())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_redactions"], 5)


if __name__ == "__main__":
    unittest.main()
