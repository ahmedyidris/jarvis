from __future__ import annotations
import json
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from jarvis import fde
from jarvis.config import load_config


class FdeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="jarvis_fde_"))
        (self.tmp / "data").mkdir(parents=True, exist_ok=True)
        self.cfg = {
            "paths": {"data_dir": str(self.tmp / "data"), "jarvis_home": str(self.tmp)},
            "_resolved_paths": {"data_dir": self.tmp / "data", "jarvis_home": self.tmp},
        }
        events = {"events": [
            {"id": "near", "name": "Near Event", "date_start": "2027-04-19", "url": "x"},
            {"id": "far", "name": "Far Event", "date_start": "2027-12-01"},
        ]}
        gates = {"gates": [
            {"id": "block", "name": "Blocking Gate", "status": "not_started", "blocking": ["near"], "action": "Do it"},
            {"id": "done_g", "name": "Done Gate", "status": "done", "blocking": [], "action": ""},
        ]}
        (self.tmp / "data" / "fde_events.json").write_text(json.dumps(events), encoding="utf-8")
        (self.tmp / "data" / "fde_gates.json").write_text(json.dumps(gates), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_load_events_sorted(self):
        events = fde.load_events(self.cfg)
        self.assertEqual([e["id"] for e in events], ["near", "far"])

    def test_days_until(self):
        self.assertEqual(fde.days_until({"date_start": "2027-04-19"}, today=date(2027, 4, 1)), 18)
        self.assertEqual(fde.days_until({"date_start": "2027-04-19"}, today=date(2027, 4, 20)), -1)
        self.assertIsNone(fde.days_until({"date_start": "invalid"}))

    def test_blocking_gates_for_event(self):
        blockers = fde.blocking_gates_for({"id": "near"}, fde.load_gates(self.cfg))
        self.assertEqual([b["id"] for b in blockers], ["block"])

    def test_next_prioritizes_near_blocked_event(self):
        a = fde.next_action(fde.load_events(self.cfg), fde.load_gates(self.cfg), today=date(2027, 4, 1))
        self.assertEqual(a["priority"], 2)
        self.assertEqual(a["gate_id"], "block")

    def test_next_prioritizes_register_when_unblocked(self):
        gates = fde.load_gates(self.cfg)
        gates[0]["status"] = "done"
        a = fde.next_action(fde.load_events(self.cfg), gates, today=date(2027, 4, 1))
        self.assertEqual(a["priority"], 1)
        self.assertEqual(a["event_id"], "near")

    def test_format_status_line(self):
        line = fde.format_fde_status(self.cfg, today=date(2027, 4, 1))
        self.assertTrue(line.startswith("FDE:"))
        self.assertIn("Near Event", line)


if __name__ == "__main__":
    unittest.main()
