"""Expo mobile app scaffold generator for freelance projects.

Writes a runnable Expo (React Native) project from a JSON spec. It never overwrites an existing folder, only writes
under an allowlisted project root, and makes no network calls. Versions in the generated package.json are pinned here
and must be checked with `npx expo install --check` in the generated folder before a client handover.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

SLUG = re.compile(r"^[a-z][a-z0-9-]{1,40}$")
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
PLATFORMS = {"ios", "android"}
MAX_SCREENS = 6

# Pinned for the generated project (Expo SDK 52). Verify with `npx expo install --check` before handover.
PACKAGES = {
    "expo": "~52.0.0",
    "expo-status-bar": "~2.0.0",
    "react": "18.3.1",
    "react-native": "0.76.5",
}


def template_spec() -> dict:
    return {
        "name": "Example App",
        "slug": "example-app",
        "version": "1.0.0",
        "client": "",
        "brief": "",
        "platforms": ["ios", "android"],
        "theme": {"primary": "#0d6efd", "background": "#ffffff", "text": "#111111"},
        "screens": [
            {"id": "home", "title": "Home", "text": "Welcome to the app."},
            {"id": "about", "title": "About", "text": "Replace this text with the client's content."},
        ],
    }


def load_spec(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("app spec must be a JSON object")
    return data


def validate_spec(spec: dict) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    name = spec.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 60:
        errors.append("name must be 1-60 characters")
    slug = spec.get("slug")
    if not isinstance(slug, str) or not SLUG.match(slug):
        errors.append("slug must be lowercase letters, digits and hyphens, 2-41 characters, starting with a letter")
    if not isinstance(spec.get("version", ""), str):
        errors.append("version must be a string such as 1.0.0")
    platforms = spec.get("platforms", [])
    if not isinstance(platforms, list) or not platforms or not set(platforms) <= PLATFORMS:
        errors.append("platforms must be a non-empty list of ios and/or android")
    theme = spec.get("theme", {})
    if not isinstance(theme, dict):
        errors.append("theme must be an object")
    else:
        for key in ("primary", "background", "text"):
            value = theme.get(key)
            if value is not None and not (isinstance(value, str) and HEX.match(value)):
                errors.append(f"theme.{key} must be a #rrggbb colour")
    screens = spec.get("screens")
    if not isinstance(screens, list) or not 1 <= len(screens) <= MAX_SCREENS:
        errors.append(f"screens must be a list of 1-{MAX_SCREENS} items")
        screens = []
    ids = set()
    for index, screen in enumerate(screens):
        if not isinstance(screen, dict):
            errors.append(f"screens[{index}] must be an object")
            continue
        sid = screen.get("id")
        if not isinstance(sid, str) or not re.match(r"^[a-z][a-z0-9_]{0,30}$", sid) or sid in ids:
            errors.append(f"screens[{index}].id must be a unique lowercase word")
        ids.add(sid)
        if not isinstance(screen.get("title"), str) or not screen.get("title", "").strip():
            errors.append(f"screens[{index}].title is required")
        if not isinstance(screen.get("text", ""), str):
            errors.append(f"screens[{index}].text must be text")
    if not spec.get("client"):
        warnings.append("client is blank: fill it before handover")
    if spec.get("brief") in (None, ""):
        warnings.append("brief is blank: the app text is placeholder")
    return {"valid": not errors, "errors": errors, "warnings": warnings}


def _js(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _app_js(spec: dict) -> str:
    theme = {"primary": "#0d6efd", "background": "#ffffff", "text": "#111111", **(spec.get("theme") or {})}
    screens = [{"id": s["id"], "title": s["title"], "text": s.get("text", "")} for s in spec["screens"]]
    return f"""import React, {{ useState }} from 'react';
import {{ SafeAreaView, ScrollView, StyleSheet, Text, TouchableOpacity, View }} from 'react-native';
import {{ StatusBar }} from 'expo-status-bar';

const APP_NAME = {_js(spec["name"])};
const THEME = {_js(theme)};
const SCREENS = {_js(screens)};

export default function App() {{
  const [active, setActive] = useState(SCREENS[0].id);
  const screen = SCREENS.find((s) => s.id === active) || SCREENS[0];

  return (
    <SafeAreaView style={{[styles.root, {{ backgroundColor: THEME.background }}]}}>
      <StatusBar style="auto" />
      <View style={{styles.header}}>
        <Text style={{[styles.title, {{ color: THEME.primary }}]}}>{{APP_NAME}}</Text>
      </View>
      <ScrollView contentContainerStyle={{styles.body}}>
        <Text style={{[styles.heading, {{ color: THEME.text }}]}}>{{screen.title}}</Text>
        <Text style={{[styles.text, {{ color: THEME.text }}]}}>{{screen.text}}</Text>
      </ScrollView>
      <View style={{styles.nav}}>
        {{SCREENS.map((s) => (
          <TouchableOpacity key={{s.id}} onPress={{() => setActive(s.id)}} style={{styles.navItem}}>
            <Text style={{[styles.navText, {{ color: s.id === active ? THEME.primary : THEME.text }}]}}>{{s.title}}</Text>
          </TouchableOpacity>
        ))}}
      </View>
    </SafeAreaView>
  );
}}

const styles = StyleSheet.create({{
  root: {{ flex: 1 }},
  header: {{ padding: 16, borderBottomWidth: StyleSheet.hairlineWidth, borderBottomColor: '#ddd' }},
  title: {{ fontSize: 20, fontWeight: '700' }},
  body: {{ padding: 20 }},
  heading: {{ fontSize: 24, fontWeight: '600', marginBottom: 12 }},
  text: {{ fontSize: 16, lineHeight: 22 }},
  nav: {{ flexDirection: 'row', justifyContent: 'space-around', borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: '#ddd', paddingVertical: 12 }},
  navItem: {{ paddingHorizontal: 8 }},
  navText: {{ fontSize: 14, fontWeight: '500' }},
}});
"""


def _files(spec: dict) -> dict[str, str]:
    slug = spec["slug"]
    app_json = {
        "expo": {
            "name": spec["name"], "slug": slug, "version": spec.get("version", "1.0.0"),
            "orientation": "portrait", "userInterfaceStyle": "automatic",
            "platforms": sorted(spec["platforms"]),
            "splash": {"backgroundColor": (spec.get("theme") or {}).get("background", "#ffffff")},
            "ios": {"supportsTablet": False, "bundleIdentifier": f"app.{slug.replace('-', '')}"},
            "android": {"package": f"app.{slug.replace('-', '')}"},
        }
    }
    package = {
        "name": slug, "version": spec.get("version", "1.0.0"), "main": "node_modules/expo/AppEntry.js",
        "scripts": {"start": "expo start", "android": "expo start --android", "ios": "expo start --ios"},
        "dependencies": PACKAGES,
        "private": True,
    }
    readme = (
        f"# {spec['name']}\n\n"
        f"Client: {spec.get('client') or '(to fill)'}\n\n"
        f"Brief: {spec.get('brief') or '(to fill)'}\n\n"
        "Generated by Jarvis as an Expo starter. Run `npm install`, then `npx expo start`. "
        "Before handover, run `npx expo install --check` to align package versions.\n"
    )
    return {
        "package.json": json.dumps(package, indent=2, ensure_ascii=False) + "\n",
        "app.json": json.dumps(app_json, indent=2, ensure_ascii=False) + "\n",
        "App.js": _app_js(spec),
        "README.md": readme,
        "app-manifest.json": json.dumps({"generator": "jarvis-app-builder", "slug": slug}, indent=2) + "\n",
    }


def _inside(path: Path, roots: list[Path]) -> bool:
    return any(path == root or root in path.parents for root in roots)


class ExpoAppBuilder:
    def __init__(self, roots: list[str]):
        self.roots = [Path(root).resolve() for root in roots]
        if not self.roots:
            raise ValueError("app_builder needs at least one project root")

    def build(self, spec: dict, output: Path) -> dict:
        report = validate_spec(spec)
        if not report["valid"]:
            raise ValueError("; ".join(report["errors"]))
        target = Path(output).resolve()
        if not _inside(target, self.roots):
            raise ValueError("output is outside the project allowlist")
        if target.exists():
            raise ValueError("output folder already exists: choose a new folder")
        target.mkdir(parents=True)
        try:
            written = []
            for name, text in _files(spec).items():
                (target / name).write_text(text, encoding="utf-8")
                written.append(name)
        except OSError:
            shutil.rmtree(target, ignore_errors=True)
            raise
        return {"path": str(target), "files": written, "warnings": report["warnings"]}
