import json

import pytest

from core.app_builder import ExpoAppBuilder, template_spec, validate_spec


def test_template_is_valid_with_no_warnings_about_structure():
    report = validate_spec(template_spec())
    assert report["valid"], report["errors"]


@pytest.mark.parametrize("change, expected", [
    ({"slug": "Bad Slug"}, "slug"),
    ({"platforms": ["windows"]}, "platforms"),
    ({"platforms": []}, "platforms"),
    ({"theme": {"primary": "blue"}}, "theme.primary"),
    ({"screens": []}, "screens"),
    ({"screens": [{"id": "home", "title": ""}]}, "title"),
    ({"name": ""}, "name"),
])
def test_invalid_specs_are_refused(change, expected):
    spec = {**template_spec(), **change}
    report = validate_spec(spec)
    assert not report["valid"]
    assert any(expected in error for error in report["errors"])


def test_duplicate_screen_ids_are_refused():
    spec = template_spec()
    spec["screens"] = [{"id": "home", "title": "A"}, {"id": "home", "title": "B"}]
    assert not validate_spec(spec)["valid"]


def test_build_writes_expo_project(tmp_path):
    result = ExpoAppBuilder([str(tmp_path)]).build(template_spec(), tmp_path / "client-app")
    out = tmp_path / "client-app"
    assert set(result["files"]) == {"package.json", "app.json", "App.js", "README.md", "app-manifest.json"}
    package = json.loads((out / "package.json").read_text())
    assert package["dependencies"]["expo"].startswith("~")
    assert package["main"] == "node_modules/expo/AppEntry.js"
    app = json.loads((out / "app.json").read_text())["expo"]
    assert app["slug"] == "example-app" and app["platforms"] == ["android", "ios"]
    assert "export default function App()" in (out / "App.js").read_text()


def test_user_text_is_embedded_as_json_string_not_code(tmp_path):
    spec = template_spec()
    spec["screens"][0]["text"] = 'Quote " and </script> and `${evil}`'
    ExpoAppBuilder([str(tmp_path)]).build(spec, tmp_path / "x-app")
    js = (tmp_path / "x-app" / "App.js").read_text()
    assert json.dumps('Quote " and </script> and `${evil}`', ensure_ascii=False) in js


def test_existing_folder_is_never_overwritten(tmp_path):
    existing = tmp_path / "taken"
    existing.mkdir()
    (existing / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="already exists"):
        ExpoAppBuilder([str(tmp_path)]).build(template_spec(), existing)
    assert (existing / "keep.txt").read_text() == "mine"


def test_output_outside_allowlist_is_refused(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    with pytest.raises(ValueError, match="allowlist"):
        ExpoAppBuilder([str(allowed)]).build(template_spec(), tmp_path / "elsewhere")


def test_invalid_spec_writes_nothing(tmp_path):
    spec = {**template_spec(), "slug": "NO"}
    with pytest.raises(ValueError):
        ExpoAppBuilder([str(tmp_path)]).build(spec, tmp_path / "app")
    assert not (tmp_path / "app").exists()
