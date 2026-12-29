import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jarvis.voice import cap_chatterbox_text, synthesize_with_chatterbox


class TestChatterboxSpokenCap(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        txt = "أنا جاهز يا أحمد. قول لي أساعدك في إيه؟"
        out, trunc = cap_chatterbox_text(txt, max_chars=180)
        self.assertEqual(out, txt)
        self.assertFalse(trunc)

    def test_arabic_multi_sentence_caps_on_boundary(self) -> None:
        s1 = "المبلغ ده فعلاً ضخم جداً ومحتاج خطة واضحة."
        s2 = "أول خطوة إنك تحدد أولويات الصرف وتعمل صندوق طوارئ."
        s3 = "بعد كده قسم الباقي على استثمار طويل الأجل ومشروع عملي وتطوير مهاراتك التقنية بشكل مستمر طوال السنة الجاية عشان تضمن عائد ثابت ومتزن بدون مخاطرة عالية."
        full = f"{s1} {s2} {s3}"
        out, trunc = cap_chatterbox_text(full, max_chars=180)
        self.assertTrue(trunc)
        self.assertLessEqual(len(out), 180)
        self.assertEqual(out, f"{s1} {s2}")

    def test_decimals_not_split_and_newlines_respected(self) -> None:
        txt = (
            "النسخة 1.5 فيها تحسينات كبيرة في السرعة وبتشتغل على 127.0.0.1 محلياً.\n"
            "ثاني نقطة مهمة إنك تخلي الردود الصوتية قصيرة عشان الصوت يطلع صافي ومفيش تقطيع.\n"
            "ثالث نقطة طويلة جداً جداً بتكمل بعد المائة وثمانين حرفاً علشان نختبر الفصل عند نهاية السطر من غير ما نقطع جملة في النص."
        )
        out, trunc = cap_chatterbox_text(txt, max_chars=180)
        self.assertTrue(trunc)
        self.assertLessEqual(len(out), 180)
        self.assertIn("1.5", out)
        self.assertIn("127.0.0.1", out)
        self.assertTrue(out.endswith("تقطيع."))

    def test_long_single_sentence_breaks_at_clause_or_word(self) -> None:
        txt = (
            "المبلغ ده فعلاً ضخم وبيحتاج تخطيط هادي وذكي من البداية، "
            "ولو عايز تستغل الـ\u202f$1\u202fترليون بطريقة عملية يبقى لازم تحدد أهداف واضحة وتبدأ بخطوات صغيرة قابلة للقياس، "
            "وكمان تراجع النتائج كل شهر عشان تتأكد إن كل حاجة ماشية في الاتجاه الصح بدون أي هدر."
        )
        out, trunc = cap_chatterbox_text(txt, max_chars=180)
        self.assertTrue(trunc)
        self.assertLessEqual(len(out), 180)
        self.assertNotIn("\u202f", out)
        self.assertFalse(out.endswith("،"))
        self.assertNotEqual(out, txt)

    def test_zero_max_chars_disables_cap(self) -> None:
        txt = "ألف " * 80
        out, trunc = cap_chatterbox_text(txt, max_chars=0)
        self.assertEqual(out, txt)
        self.assertFalse(trunc)

    def test_synthesize_with_chatterbox_sends_capped_text(self) -> None:
        sent: list[dict] = []

        class _FakeResp:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *args) -> bool:
                return False

        def _fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/health"):
                return _FakeResp(json.dumps({"loaded": True}).encode("utf-8"))
            sent.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp(b"RIFF" + b"\x00" * 128)

        long_reply = (
            "المبلغ ده كبير ومحتاج خطة واضحة. "
            "ابدأ بتحديد أولوياتك الأساسية الأول. "
            + ("وتفاصيل إضافية طويلة جداً بتكمل للآخر عشان نختبر القص الآمن. " * 6)
        )
        cfg = {"voice": {"chatterbox_url": "http://127.0.0.1:8001", "chatterbox_max_chars": 180}}
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "out.wav"
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                res = synthesize_with_chatterbox(long_reply, wav, cfg)
            self.assertTrue(res["ok"])
            self.assertTrue(res["truncated"])
            self.assertLessEqual(len(sent[0]["text"]), 180)
            self.assertEqual(res["spoken_chars"], len(sent[0]["text"]))
            self.assertEqual(res["input_chars"], len(long_reply))
            self.assertTrue(wav.is_file())


if __name__ == "__main__":
    unittest.main()
