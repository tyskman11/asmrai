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
    licking = crossmodal.fuse_cluster("tapping", "tapping", "tapping_glass", members([["ear_licking"]] * 3), True)
    assert licking["kind"] == "ear_licking" and licking["evidence"]["status"] == "corrected_by_vision"
    # mehrdeutige Tonklasse folgt dem Bild
    assert crossmodal.fuse_cluster("texture", "crinkle", "rustle", members([["scratching"]] * 3), True)["kind"] == "scratching"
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
    assert triggers.build_library(app.db, creator["id"])[0]["recipe"]["kind"] == "tapping"      # Standard: Bild ueberstimmt den Ton nicht
    cfg.raw.setdefault("vision", {})["override"] = True
    library = triggers.build_library(app.db, creator["id"], config=cfg)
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


def test_vision_client_uses_authenticated_analyze_api(tmp_path, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from asmrai import vision
    from asmrai.config import Config
    seen = {"auth": [], "busy": 1}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, code, payload):
            data = json.dumps(payload).encode(); self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            seen["auth"].append(self.headers.get("Authorization"))
            if self.path == "/api/status": return self._send(200, {"ready": True, "status": "ok"})
            self._send(200, {"state": "done", "model": "m", "answer": "```json\n{\"triggers\": [\"tapping\"], \"props\": [\"box\"], \"framing\": \"close_up\", \"lighting\": \"dim\", \"setting\": \"room\"}\n```"})
        def do_POST(self):
            seen["auth"].append(self.headers.get("Authorization")); self.rfile.read(int(self.headers["Content-Length"]))
            if seen["busy"]:
                seen["busy"] -= 1; return self._send(429, {"error": "busy"})      # Dienst ist beschaeftigt -> Client versucht es erneut
            self._send(202, {"job": "j1", "state": "running", "result_url": "/api/result/j1"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler); threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("VISION_API_KEY", "test-key")
        monkeypatch.setattr(vision.time, "sleep", lambda s: None)
        cfg = Config({"vision": {"base_url": f"http://127.0.0.1:{server.server_address[1]}", "timeout_seconds": 20}, "paths": {"data": str(tmp_path)}})
        assert vision.require_service(cfg).startswith("http://127.0.0.1")
        label = vision.clean_label(vision._post(cfg, "m", b"\xff\xd8\xff jpeg"))
        assert label["triggers"] == ["tapping"] and label["props"] == ["box"] and label["framing"] == "close_up"
        assert set(seen["auth"]) == {"Bearer test-key"}
    finally:
        server.shutdown()


def _library_with_events(tmp_path):
    cfg, app = make(tmp_path); src = tmp_path / "v"; src.mkdir(); (src / "a.mp4").write_bytes(b"x")
    creator = app.add_creator("C", str(src)); video = app.db.one("SELECT id FROM videos")["id"]
    add_events(app, creator["id"], video, "glass", 14)
    return cfg, app, creator, video


def test_vision_runs_only_on_trigger_examples_and_corrects_the_library(tmp_path, monkeypatch):
    from asmrai import media, vision
    cfg, app, creator, video = _library_with_events(tmp_path)
    app.db.execute("INSERT OR REPLACE INTO profiles(creator_id,data,updated) VALUES(?,?,?)",
                   (creator["id"], json.dumps({"trigger_library": triggers.build_library(app.db, creator["id"])}), 0))
    library = triggers.build_library(app.db, creator["id"])
    points = vision.example_points(library)
    assert 1 <= len(points) <= 5 * len(library) and all(v == video for v, _ in points)      # nur Beispiele, nicht das ganze Video
    calls = []
    monkeypatch.setattr(media, "extract_frame", lambda config, path, t, out, width=320: (out.parent.mkdir(parents=True, exist_ok=True), out.write_bytes(b"jpg"), True)[-1])
    monkeypatch.setattr(vision, "_post", lambda config, model, image: calls.append(1) or {"triggers": ["ear_licking"], "props": ["microphone"], "framing": "close_up", "lighting": "dim", "setting": "room"})
    result = vision.analyze_examples(cfg, app.db, creator["id"], "m")
    assert result["labelled"] == len(points) and len(calls) == len(points)
    assert vision.analyze_examples(cfg, app.db, creator["id"], "m")["labelled"] == 0 and len(calls) == len(points)      # Fortschritt bleibt erhalten
    cfg.raw.setdefault("vision", {})["override"] = True
    corrected = triggers.build_library(app.db, creator["id"], config=cfg)
    assert corrected[0]["name"] == "ear_licking" and corrected[0]["evidence"]["status"] == "corrected_by_vision"
    assert corrected[0]["evidence"]["covered"] >= 2


def test_vision_examples_job_is_registered_and_default_video_vision_is_off(tmp_path):
    cfg, app, creator, video = _library_with_events(tmp_path)
    assert "vision_examples" in app.jobs.handlers and app.start_vision_examples(creator["id"])
    import inspect
    from asmrai import pipeline
    assert 'options.get("vision", False)' in inspect.getsource(pipeline.process_video)


def test_vision_client_has_no_time_limit_by_default(monkeypatch):
    from asmrai import vision
    from asmrai.config import Config
    assert float(Config({"vision": {"timeout_seconds": 0}}).get("vision", "timeout_seconds", 0) or 0) == 0
    src = __import__("inspect").getsource(vision._post)
    assert "deadline = time.monotonic() + limit if limit > 0 else None" in src
