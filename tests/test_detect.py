import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asmrai import detect, media, triggers  # noqa: E402
from asmrai.synth import dsp  # noqa: E402
from test_triggers import make  # noqa: E402

SR = detect.SR


def tone(kind, seconds, seed):
    x = dsp.make_trigger(kind, seconds, {"centroid": 2500.0, "onset_rate": 3.0, "material": "glass", "decay_ms": 60.0}, seed)
    x = np.pad(x, (0, max(0, int(seconds * dsp.SR) - len(x))))[: int(seconds * dsp.SR)]
    x = dsp.resample(x, dsp.SR, SR)[: int(seconds * SR)]
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-9) * 0.05).astype(np.float32)


def scene():
    """0-30 s nur Tapping, 30-60 s nur Atem, 60-90 s beides gleichzeitig (links), rechts nur Atem."""
    tap, breath = tone("tapping", 30, 1), tone("breath", 30, 2)
    left = np.concatenate([tap, breath, tone("tapping", 30, 3) + tone("breath", 30, 4)])
    right = np.concatenate([tone("tapping", 30, 5), tone("breath", 30, 6), tone("breath", 30, 7)])
    return np.stack([left, right], axis=1)


def test_mixed_triggers_are_found_per_ear(tmp_path, monkeypatch):
    cfg, app = make(tmp_path); src = tmp_path / "v"; src.mkdir(); (src / "a.mp4").write_bytes(b"x")
    creator = app.add_creator("C", str(src)); video = app.db.one("SELECT id FROM videos")["id"]
    audio = scene()
    monkeypatch.setattr(media, "stream_audio", lambda config, path, sr, chunk_seconds=60.0: iter([audio[i:i + int(chunk_seconds * sr)] for i in range(0, len(audio), int(chunk_seconds * sr))]))
    for start, end, label, ear in ((2, 28, "tapping", "both"), (32, 58, "breath", "both"), (62, 74, "tapping", "left"), (62, 74, "breath", "left")):
        app.add_mark(video, {"start": start, "end": end, "label": label, "ear": ear})
    result = detect.run(cfg, app.db, creator["id"])
    assert set(result["labels"]) == {"tapping", "breath"} and result["mixed_minutes"] > 0
    found = app.db.query("SELECT * FROM trigger_detections")
    mixed_left = {d["label"] for d in found if d["ear"] == "left" and d["start"] < 88 and d["end"] > 78}
    right_late = {d["label"] for d in found if d["ear"] == "right" and d["start"] < 88 and d["end"] > 78}
    assert mixed_left == {"tapping", "breath"} and right_late == {"breath"}       # nicht markierter Teil der Mischung
    library = triggers.build_library(app.db, creator["id"])
    assert {e["name"] for e in library} == {"tapping", "breath"} and all(triggers.is_generatable_library_entry(e) for e in library)
    assert library[0]["evidence"]["status"] == "marked" and library[0]["examples"]


def test_marks_are_validated_and_few_examples_are_rejected(tmp_path):
    cfg, app = make(tmp_path); src = tmp_path / "v"; src.mkdir(); (src / "a.mp4").write_bytes(b"x")
    creator = app.add_creator("C", str(src)); video = app.db.one("SELECT id FROM videos")["id"]
    for bad in ({"start": 5, "end": 4, "label": "tapping"}, {"start": 0, "end": 5, "label": "nonsense"}, {"start": 0, "end": 500, "label": "tapping"}):
        with pytest.raises(ValueError): app.add_mark(video, bad)
    with pytest.raises(ValueError, match="markiert"): detect.run(cfg, app.db, creator["id"])
    state = app.add_mark(video, {"start": 0, "end": 5, "label": "tapping"})
    assert state["counts"] == {"tapping": 1} and app.delete_mark(state["marks"][0]["id"])["marks"] == []
