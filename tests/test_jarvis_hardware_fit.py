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
        self.assertEqual(hardware_fit.classify_fit(2000, 8000), "perfect")
        self.assertEqual(hardware_fit.classify_fit(7000, 8000), "good")
        self.assertEqual(hardware_fit.classify_fit(7800, 8000), "marginal")
        self.assertEqual(hardware_fit.classify_fit(9000, 8000), "too_tight")

    def test_estimate_runtime_weights_only(self):
        # 2700 MB weights + overhead should be well above 2700
        est = hardware_fit.estimate_runtime_mb(2700, context_tokens=4096, params_b=4.0)
        self.assertGreater(est, 2700)
        self.assertLess(est, 2700 + 2000)  # sanity upper bound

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
        # 8000 MB available, both fit "perfect" (well below 60% threshold is 4800).
        # 2700 MB weights → required ~3600 MB; 3100 MB weights → required ~4000 MB.
        # Both should be perfect; larger (3100) wins.
        hw = {"ram_total_mb": 8192, "ram_available_mb": 8000, "disk_free_gb": 100}
        catalog = {"models": [{
            "id": "dual", "name": "Dual", "params_b": 4.0, "categories": ["chat"],
            "quants": {"Q4_K_M": {"size_mb": 2700}, "Q5_K_M": {"size_mb": 3100}},
            "license": "MIT",
        }]}
        results = hardware_fit.recommend(hw, catalog)
        self.assertEqual(results[0]["quant"], "Q5_K_M")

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
