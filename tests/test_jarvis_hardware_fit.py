from __future__ import annotations
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from jarvis import hardware_fit


class HardwareFitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_hwfit_"))
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_classify_fit_tiers(self):
        # thresholds: perfect <= 60%, good <= 80%, marginal <= 95%, too_tight > 95%
        self.assertEqual(hardware_fit.classify_fit(2000, 8000), "perfect")   # 25%
        self.assertEqual(hardware_fit.classify_fit(4800, 8000), "perfect")   # 60% boundary
        self.assertEqual(hardware_fit.classify_fit(5000, 8000), "good")      # 62.5%
        self.assertEqual(hardware_fit.classify_fit(6400, 8000), "good")      # 80% boundary
        self.assertEqual(hardware_fit.classify_fit(7000, 8000), "marginal")  # 87.5%
        self.assertEqual(hardware_fit.classify_fit(7600, 8000), "marginal")  # 95% boundary
        self.assertEqual(hardware_fit.classify_fit(7800, 8000), "too_tight") # 97.5%
        self.assertEqual(hardware_fit.classify_fit(9000, 8000), "too_tight") # 112.5%

    def test_estimate_runtime_weights_only(self):
        # 2700 MB weights, 4B params, 4K context
        # KV: 4.0 * 1 * 300 = 1200 MB; compute: max(256, 135) = 256; python: 350
        # Total: 2700 + 1200 + 256 + 350 = 4506
        est = hardware_fit.estimate_runtime_mb(2700, context_tokens=4096, params_b=4.0)
        self.assertGreater(est, 2700)
        self.assertLess(est, 2700 + 2000)  # sanity upper bound is now valid

    def test_estimate_runtime_scales_with_context(self):
        low = hardware_fit.estimate_runtime_mb(2700, context_tokens=2048, params_b=4.0)
        high = hardware_fit.estimate_runtime_mb(2700, context_tokens=8192, params_b=4.0)
        self.assertLess(low, high)

    def test_recommend_filters_uncensored_by_default(self):
        hw = {"ram_total_mb": 8192, "ram_available_mb": 8000, "disk_free_gb": 100}
        catalog = {"models": [
            {"id": "regular", "name": "Regular", "params_b": 4.0, "categories": ["chat"], "quants": {"Q4_K_M": {"size_mb": 2700}}, "license": "MIT", "uncensored": False},
            {"id": "uncensored", "name": "Uncensored", "params_b": 4.0, "categories": ["chat"], "quants": {"Q4_K_M": {"size_mb": 2700}}, "license": "MIT", "uncensored": True},
        ]}
        results = hardware_fit.recommend(hw, catalog, include_uncensored=False)
        self.assertEqual([r["model_id"] for r in results], ["regular"])

    def test_recommend_includes_uncensored_when_requested(self):
        hw = {"ram_total_mb": 8192, "ram_available_mb": 8000, "disk_free_gb": 100}
        catalog = {"models": [
            {"id": "regular", "name": "Regular", "params_b": 4.0, "categories": ["chat"], "quants": {"Q4_K_M": {"size_mb": 2700}}, "license": "MIT", "uncensored": False},
            {"id": "uncensored", "name": "Uncensored", "params_b": 4.0, "categories": ["chat"], "quants": {"Q4_K_M": {"size_mb": 2700}}, "license": "MIT", "uncensored": True},
        ]}
        results = hardware_fit.recommend(hw, catalog, include_uncensored=True)
        self.assertEqual(len(results), 2)

    def test_recommend_prefers_larger_quant_at_same_tier(self):
        # Need both quants in "perfect" tier (<= 60% of available) so larger wins.
        # Q4_K_M: 2700 + 1200 + 256 + 350 = 4506 MB
        # Q5_K_M: 3100 + 1200 + 256 + 350 = 4906 MB
        # At 10000 MB available: 45% and 49% — both perfect. Q5_K_M wins.
        hw = {"ram_total_mb": 12288, "ram_available_mb": 10000, "disk_free_gb": 100}
        catalog = {"models": [{
            "id": "dual", "name": "Dual", "params_b": 4.0, "categories": ["chat"],
            "quants": {"Q4_K_M": {"size_mb": 2700}, "Q5_K_M": {"size_mb": 3100}},
            "license": "MIT",
        }]}
        results = hardware_fit.recommend(hw, catalog)
        self.assertEqual(results[0]["quant"], "Q5_K_M")

    def test_smaller_quant_wins_when_larger_is_different_tier(self):
        # At 8000 MB: Q4_K_M=4506 (56%, perfect), Q5_K_M=4906 (61%, good)
        # Perfect beats good, so smaller quant wins despite worse quality
        hw = {"ram_total_mb": 8192, "ram_available_mb": 8000, "disk_free_gb": 100}
        catalog = {"models": [{
            "id": "dual", "name": "Dual", "params_b": 4.0, "categories": ["chat"],
            "quants": {"Q4_K_M": {"size_mb": 2700}, "Q5_K_M": {"size_mb": 3100}},
            "license": "MIT",
        }]}
        results = hardware_fit.recommend(hw, catalog)
        self.assertEqual(results[0]["quant"], "Q4_K_M")

    def test_recommend_skips_too_tight(self):
        hw = {"ram_total_mb": 4096, "ram_available_mb": 3500, "disk_free_gb": 50}
        catalog = {"models": [
            {"id": "big", "name": "Big 27B", "params_b": 27.0, "categories": ["chat"], "quants": {"Q4_K_M": {"size_mb": 16500}}, "license": "MIT", "min_ram_mb": 24576},
        ]}
        results = hardware_fit.recommend(hw, catalog)
        self.assertEqual(results, [])

    def test_load_catalog_missing_returns_empty(self):
        cfg = {"paths": {"data_dir": str(self.tmp / "data")}, "_resolved_paths": {"data_dir": self.tmp / "data"}}
        catalog = hardware_fit.load_catalog(cfg)
        self.assertEqual(catalog, {"models": []})


if __name__ == "__main__":
    unittest.main()

    def test_recommend_with_fallback_reduces_context(self):
        # At 4096: Phi-4-mini (3.8B, 2500 MB) = 4246 MB, avail 4356 = 97.5% too_tight
        # At 2048: same = 3676 MB, 84% good
        hw = {"ram_total_mb": 8192, "ram_available_mb": 4356, "disk_free_gb": 7.3}
        catalog = {"models": [{
            "id": "phi-4-mini", "name": "Phi-4 Mini", "params_b": 3.8,
            "categories": ["chat"], "quants": {"Q4_K_M": {"size_mb": 2500}},
            "license": "MIT", "min_ram_mb": 4096,
        }]}
        result = hardware_fit.recommend_with_fallback(hw, catalog)
        self.assertTrue(result["was_reduced"])
        self.assertLess(result["context_tokens"], 4096)
        self.assertEqual(len(result["results"]), 1)
        self.assertIn(result["results"][0]["fit"], ("good", "marginal"))

    def test_explain_no_fit_returns_actionable_text(self):
        hw = {"ram_total_mb": 2048, "ram_available_mb": 1800, "disk_free_gb": 5}
        catalog = {"models": []}
        text = hardware_fit.explain_no_fit(hw, catalog)
        self.assertIn("Available RAM", text)
        self.assertIn("uncensored", text)
        self.assertIn("cloud", text.lower())

