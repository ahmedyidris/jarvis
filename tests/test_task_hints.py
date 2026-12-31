import unittest

from jarvis.voice import _matches_task_hint, classify_query


class TestTaskHintMatching(unittest.TestCase):
    def test_mid_sentence_arabic_nouns_and_verbs_do_not_enqueue(self) -> None:
        samples = (
            "اشرح في 5 جمل واضحة بالعامية المصرية إزاي أرتب يومي لو عندي شغل كامل ومشروع برمجة جانبي وتمرين رياضي في البيت.",
            "هو أنا ليه مش قادر أتذكر تفاصيل المشروع؟",
            "شغلنا الجديد ماشي كويس الحمد لله",
            "لو عايز اعمل خطة أسبوعية أبدأ منين؟",
            "إيه اللي إحنا فيه دلوقتي؟",
            "امتى هتخلص؟",
            "إيه رأيك في المشروع؟",
            "مين اللي عمل كده؟",
            "فهمني الحكاية ببساطة",
        )
        for q in samples:
            with self.subTest(q=q):
                self.assertEqual(classify_query(q), "model")
                self.assertFalse(_matches_task_hint(q.lower()))

    def test_start_of_command_arabic_imperatives_enqueue(self) -> None:
        samples = (
            "شغل فحص النظام",
            "شغّل التقرير اليومي",
            "يا جارفيس، شغل الفحص",
            "jarvis, لو سمحت لخص الأخبار",
            "اعمل مسودة رد",
            "تذكر إني مسافر بكرة",
            "احفظ الملاحظة دي",
        )
        for q in samples:
            with self.subTest(q=q):
                self.assertEqual(classify_query(q), "task")
                self.assertTrue(_matches_task_hint(q.lower()))
        self.assertEqual(classify_query("افحص الملفات"), "diagnose")

    def test_explicit_start_imperatives_and_info_skills(self) -> None:
        for q in ("run paper trading", "remember to buy coffee", "queue digest", "draft outreach"):
            with self.subTest(q=q):
                self.assertEqual(classify_query(q), "task")
                self.assertTrue(_matches_task_hint(q.lower()))
        for q in ("عايز نسخ احتياطي", "هات ملخص اليوم"):
            with self.subTest(q=q):
                self.assertEqual(classify_query(q), "model")
        for q in ("diagnose", "check health", "system health", "افحص الجهاز"):
            with self.subTest(q=q):
                self.assertEqual(classify_query(q), "diagnose")
        for q in ("what is the weather in Cairo?", "list clips", "الطقس النهاردة"):
            with self.subTest(q=q):
                self.assertEqual(classify_query(q), "info")


if __name__ == "__main__":
    unittest.main()
