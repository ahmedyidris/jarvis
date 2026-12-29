import unittest

from jarvis.voice import _matches_task_hint


class TestTaskHintMatching(unittest.TestCase):
    def test_mid_sentence_arabic_nouns_and_verbs_do_not_enqueue(self) -> None:
        samples = (
            "اشرح في 5 جمل واضحة بالعامية المصرية إزاي أرتب يومي لو عندي شغل كامل ومشروع برمجة جانبي وتمرين رياضي في البيت.",
            "هو أنا ليه مش قادر أتذكر تفاصيل المشروع؟",
            "شغلنا الجديد ماشي كويس الحمد لله",
            "لو عايز اعمل خطة أسبوعية أبدأ منين؟",
        )
        for q in samples:
            with self.subTest(q=q):
                self.assertFalse(_matches_task_hint(q.lower()))

    def test_start_of_command_arabic_imperatives_enqueue(self) -> None:
        samples = (
            "شغل فحص النظام",
            "شغّل التقرير اليومي",
            "يا جارفيس، شغل الفحص",
            "jarvis, لو سمحت لخص الأخبار",
            "اعمل مسودة رد",
            "افحص الملفات",
            "تذكر إني مسافر بكرة",
            "احفظ الملاحظة دي",
        )
        for q in samples:
            with self.subTest(q=q):
                self.assertTrue(_matches_task_hint(q.lower()))

    def test_phrase_and_english_hints_unchanged(self) -> None:
        for q in ("run paper trading", "remember to buy coffee", "عايز نسخ احتياطي", "هات ملخص اليوم"):
            with self.subTest(q=q):
                self.assertTrue(_matches_task_hint(q.lower()))


if __name__ == "__main__":
    unittest.main()
