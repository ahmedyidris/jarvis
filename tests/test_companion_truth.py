from pathlib import Path

from jarvis.companion_state import load_companion_state


def test_default_providers_are_not_connected():
    st = load_companion_state(Path("/nonexistent/companion_state.json"))
    providers = st.get("providers") or []
    assert len(providers) >= 3
    for p in providers:
        assert p.get("connected") is False
        assert p.get("backup_enabled") is False


def test_desktop_ui_never_forces_connected_or_fakes_backup():
    html = Path("desktop/ui/index.html").read_text(encoding="utf-8")
    assert "p.connected || true" not in html
    assert "jarvis_tasks_dock" in html
    assert "jarvis_tasks_closed" in html
    assert "OAuth not configured yet" in html
