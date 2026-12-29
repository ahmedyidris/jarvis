import unittest

from jarvis import voice as voice_mod


class TestChatterboxCapAndPrep(unittest.TestCase):
    def test_voice_system_prompt_ar_routing(self):
        self.assertIsNotNone(voice_mod.get_voice_system_prompt(language="ar"))
        self.assertIsNotNone(voice_mod.get_voice_system_prompt(language="auto", voice="ahmed-clone-ar"))
        self.assertIsNone(voice_mod.get_voice_system_prompt(language="en", voice="bm_george"))

    def test_strips_lists_units_and_enforces_180_cap(self):
        raw = (
            "1. **ملخص**: نسبة التحسن 25% وحرارة 30°C، [المصدر](https://example.com) "
            + ("عشان التجربة تكون واضحة جدًا في القاهرة. " * 12)
        )
        spoken, meta = voice_mod.prepare_chatterbox_spoken_text(raw, language="ar", max_chars=180)
        self.assertLessEqual(len(spoken), 180)
        self.assertLessEqual(meta["spoken_chars"], 180)
        self.assertTrue(meta["truncated"])
        self.assertNotIn("https://", spoken)
        self.assertNotIn("**", spoken)
        self.assertIn("في المية", spoken)
        self.assertIn("درجة مئوية", spoken)

    def test_short_text_not_truncated(self):
        spoken, meta = voice_mod.prepare_chatterbox_spoken_text("تمام، جاهز دلوقتي.", language="ar", max_chars=180)
        self.assertEqual(spoken, "تمام، جاهز دلوقتي.")
        self.assertEqual(meta["spoken_chars"], len(spoken))
        self.assertFalse(meta["truncated"])


if __name__ == "__main__":
    unittest.main()
