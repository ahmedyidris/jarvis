from pathlib import Path

from jarvis import companion_state as cs


def test_ui_language_persists_in_config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    res = cs.set_ui_prefs(language="ar")
    assert res["ok"] is True and res["language"] == "ar"
    loaded = cs.load_ui_prefs()
    assert loaded["language"] == "ar"
    # stored in the real config file path, not localStorage
    cfg_file = tmp_path / "jarvis" / "companion_state.json"
    assert cfg_file.is_file()
    assert '"language": "ar"' in cfg_file.read_text(encoding="utf-8")
    # switch back
    cs.set_ui_prefs(language="en")
    assert cs.load_ui_prefs()["language"] == "en"


def test_ui_tasks_rail_state_persists(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cs.set_ui_prefs(tasks_dock="start", tasks_closed=True)
    loaded = cs.load_ui_prefs()
    assert loaded["tasks_dock"] == "start"
    assert loaded["tasks_closed"] is True


def test_index_html_applies_rtl_for_ar_and_has_timeout():
    html = Path("desktop/ui/index.html").read_text(encoding="utf-8")
    assert "document.documentElement.dir = isAr ? \"rtl\" : \"ltr\"" in html
    assert "AbortController" in html
    assert "/api/ui_prefs" in html
    assert "syncLangFromConfig" in html
    # one language control only
    assert html.count('id="langSelect"') == 1
