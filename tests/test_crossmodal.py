import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asmrai import crossmodal, triggers  # noqa: E402
from test_triggers import add_events, make  # noqa: E402


def frames(*triggers_per_frame, spacing=10.0):
    return [{"frame_index": i, "t": spacing * (i + 0.5), "triggers": list(t)} for i, t in enumerate(triggers_per_frame)]


def test_event_kinds_use_frames_near_the_segment():
    f = frames(["tapping"], ["ear_licking"], ["brushing"])
    assert crossmodal.event_kinds(f, 8.0, 12.0) == ["tapping", "ear_licking"] or "ear_licking" in crossmodal.event_kinds(f, 8.0, 12.0)
    assert crossmodal.event_kinds(f, 24.0, 26.0) == ["brushing"]
    assert crossmodal.event_kinds([], 0, 5) == []


def members(kinds, covered=True):
    return [{"vision_frames": 2 if covered else 0, "vision_kinds": list(k)} for k in kinds]


def test_fusion_agree_conflict_and_corrections():
    agree = crossmodal.fuse_cluster("tapping", "tapping", "tapping_wood", members([["tapping"]] * 3))
    assert agree["evidence"]["status"] == "agree" and agree["kind"] is None
    # Ton sicher (Tapping), Bild zeigt Pinsel -> nur markieren, nicht ueberstimmen
    conflict = crossmodal.fuse_cluster("tapping", "tapping", "tapping_wood", members([["brushing"]] * 3))
    assert conflict["evidence"]["status"] == "conflict" and conflict["kind"] is None
    # Ohr-Lecken kann der Ton nicht unterscheiden -> Bild gewinnt, auch gegen Tapping
    licking = crossmodal.fuse_cluster("tapping", "tapping", "tapping_glass", members([["ear_licking"]] * 3))
    assert licking["kind"] == "ear_licking" and licking["evidence"]["status"] == "corrected_by_vision"
    # mehrdeutige Tonklasse folgt dem Bild
    assert crossmodal.fuse_cluster("texture", "crinkle", "rustle", members([["scratching"]] * 3))["kind"] == "scratching"
    # zu wenig Bildabdeckung / uneindeutig -> Ton bleibt
    assert crossmodal.fuse_cluster("texture", "crinkle", "rustle", members([["scratching"]], covered=True))["evidence"]["status"] == "audio_only"
    assert crossmodal.fuse_cluster("texture", "crinkle", "rustle", members([["scratching"], ["brushing"], [], []]))["evidence"]["status"] == "undecided"


def test_library_is_corrected_by_vision_and_keeps_evidence(tmp_path):
    cfg, app = make(tmp_path); src = tmp_path / "v"; src.mkdir(); (src / "a.mp4").write_bytes(b"x")
    creator = app.add_creator("C", str(src)); video = app.db.one("SELECT id FROM videos")["id"]
    add_events(app, creator["id"], video, "glass", 14)
    rows = app.db.query("SELECT id,desc FROM trigger_events")
    for row in rows:
        desc = json.loads(row["desc"]); desc.update(vision_frames=2, vision_kinds=["ear_licking"])
        app.db.execute("UPDATE trigger_events SET desc=? WHERE id=?", (json.dumps(desc), row["id"]))
    library = triggers.build_library(app.db, creator["id"])
    assert library and library[0]["name"] == "ear_licking" and library[0]["recipe"]["kind"] == "ear_licking"
    assert library[0]["evidence"]["status"] == "corrected_by_vision" and library[0]["evidence"]["vision"] == {"ear_licking": 1.0}
    assert triggers.is_generatable_library_entry(library[0])


def test_approved_user_labels_replace_automatic_vision_labels(tmp_path):
    cfg, app = make(tmp_path); src = tmp_path / "v"; src.mkdir(); (src / "a.mp4").write_bytes(b"x")
    app.add_creator("C", str(src)); video = app.db.one("SELECT id FROM videos")["id"]
    (cfg.work / str(video)).mkdir(parents=True)
    (cfg.work / str(video) / "vision.json").write_text(json.dumps({"frames": frames(["tapping"], ["tapping"])}), encoding="utf-8")
    app.db.execute("INSERT INTO vision_labels(video_id,frame_index,frame_time,labels,approved,created,updated) VALUES(?,?,?,?,?,?,?)",
                   (video, 1, 15.0, json.dumps({"triggers": ["brushing"]}), 1, 0, 0))
    loaded = crossmodal.load_frames(cfg, app.db, video)
    assert [f["triggers"] for f in loaded] == [["tapping"], ["brushing"]]
