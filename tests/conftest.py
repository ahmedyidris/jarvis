import json, os, tempfile
from pathlib import Path

_src = Path(__file__).resolve().parent.parent / "config.json"
if _src.is_file() and "JARVIS_CONFIG" not in os.environ:
    _cfg = json.loads(_src.read_text(encoding="utf-8"))
    _cfg.setdefault("paths", {})["jarvis_home"] = str(_src.parent)
    _cfg.setdefault("brain", {})["ollama_enabled"] = False
    _cfg["brain"]["ollama_model"] = ""
    _tmp = Path(tempfile.gettempdir()) / f"jarvis_pytest_cfg_{os.getpid()}.json"
    _tmp.write_text(json.dumps(_cfg), encoding="utf-8")
    os.environ["JARVIS_CONFIG"] = str(_tmp)
