"""Gemeinsame Testhilfen.

Seit der Generator mindestens einen erkannten Trigger aus der Bibliothek verlangt,
legt dieser Fixture für Tests, die nicht selbst Trigger wählen, eine minimale
Triggerbibliothek an und wählt daraus einen Eintrag.
"""
import json
import time

import pytest

from asmrai.app import App

_LIBRARY = [{"name": "tapping_glass", "kind": "tapping", "label": "tapping", "share": 1.0, "segments": 5,
             "examples": [], "recipe": {"kind": "tapping", "material": "glass", "centroid": 2500.0,
                                        "onset_rate": 2.5, "rate_cv": 0.4, "decay_ms": 60.0,
                                        "resonance_hz": 3000.0, "level_db": -30.0}}]


@pytest.fixture(autouse=True)
def default_trigger_library(monkeypatch):
    original = App.create_session

    def create_session(self, data):
        if not data.get("trigger_names") and not data.get("_no_library"):
            if not self.db.one("SELECT 1 AS x FROM creators WHERE slug='test-library'"):
                self.db.execute("INSERT INTO creators(slug,name,source_dir,created) VALUES(?,?,?,?)",
                                ("test-library", "Test Library", "", time.time()))
                cid = self.db.one("SELECT id FROM creators WHERE slug='test-library'")["id"]
                self.db.execute("INSERT OR REPLACE INTO profiles(creator_id,data,updated) VALUES(?,?,?)",
                                (cid, json.dumps({"trigger_library": _LIBRARY}), time.time()))
            data = {**data, "trigger_names": ["tapping_glass"]}
        return original(self, data)

    monkeypatch.setattr(App, "create_session", create_session)
