import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_desktop_tauri_v2_hardware_probe_and_autostart_wired():
    cargo = (ROOT / "desktop/src-tauri/Cargo.toml").read_text(encoding="utf-8")
    assert "jarvis-desktop" in cargo
    assert "serde_json" in cargo

    conf = json.loads((ROOT / "desktop/src-tauri/tauri.conf.json").read_text(encoding="utf-8"))
    assert conf["identifier"] == "ai.jarvis.companion"
    assert conf["build"]["frontendDist"] == "../ui"

    main_rs = (ROOT / "desktop/src-tauri/src/main.rs").read_text(encoding="utf-8")
    for sym in ("probe_system", "start_local_engine", "detect_ram_mb", "select_profile"):
        assert sym in main_rs

    ui_html = (ROOT / "desktop/ui/index.html").read_text(encoding="utf-8")
    assert "probe_system" in ui_html
    assert "start_local_engine" in ui_html


def test_tauri_desktop_workflow_covers_os_matrix():
    wf = (ROOT / ".github/workflows/tauri-desktop.yml").read_text(encoding="utf-8")
    for runner in ("ubuntu-24.04", "windows-2022", "macos-15"):
        assert runner in wf
    assert "tauri-apps/cli@2" in wf
    assert "upload-artifact@v6" in wf
