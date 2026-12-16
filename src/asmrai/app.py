"""Anwendungskern: Konfiguration, Datenbank, Job-Handler und Fachoperationen (von WebUI und CLI gemeinsam genutzt)."""
from __future__ import annotations

import base64
import json
import logging
import random
import shutil
import subprocess
import time
from pathlib import Path

from . import assets, creator_gen, generate, looks, pipeline, portrait, video
from .synth import blend
from .config import ROOT, Config
from .db import Database, dumps
from .jobs import JobManager
from .profile import build_profile, fuse_profiles, get_fusion, get_profile, save_fusion
from .synth import voice as voices


class App:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config.load()
        self.db = Database(self.config.db_path)
        rebased = self.db.rebase_paths(ROOT)
        if rebased: logging.getLogger("asmrai").info("%d gespeicherte Pfade auf den aktuellen Projektordner umgestellt (%s)", rebased, ROOT)
        # Bis 0.1.3 wurde ein nicht konfiguriertes, optionales Vision-Modell
        # fälschlich als Video-Fehler gespeichert. Alte Einträge migrieren,
        # damit vollständig analysierte Creator nicht als fehlerhaft erscheinen.
        if not self.config.get("vision", "model"):
            self.db.execute("UPDATE stages SET state='skipped', detail='kein Vision-Modell konfiguriert (optional)' "
                            "WHERE stage='vision' AND state='error' AND detail LIKE 'kein Vision-Modell konfiguriert%'")
        self.normalized_trigger_libraries = self._normalize_saved_trigger_libraries()
        self.jobs = JobManager(self.db)
        self.watcher = None   # wird von web.serve gesetzt
        self.jobs.register("process", lambda ctx, p: pipeline.process_creator(self.config, self.db, ctx, p))
        self.jobs.register("profile", self._rebuild_profile_job)
        self.jobs.register("vision_examples", self._vision_examples_job)
        self.jobs.register("detect", self._detect_job)
        self.jobs.register("audio", lambda ctx, p: generate.render_audio(self.config, self.db, p["session_id"], ctx))
        self.jobs.register("assets", lambda ctx, p: assets.run_action(self.config, self.db, ctx, p))
        self.jobs.register("trigger_train", self._train_trigger_job)
        self.jobs.register("looks", self._import_looks_job)
        self.jobs.register("voice_blend", self._voice_blend_job)
        self.jobs.register("fusion", self._fusion_job)
        self.jobs.register("portrait", lambda ctx, p: portrait.render_portrait(self, ctx, p))
        self.jobs.register("video", lambda ctx, p: video.render_video(self.config, self.db, p["session_id"], ctx, p.get("mode", "ambient"), p))
        self.jobs.register("vision_dataset", self._vision_dataset_job)
        try:                                                                         # alte Ablageorte -> ai_models/<modell>/
            self.storage_moved = {"models": looks.migrate_to_models(self.config, self.db), **looks.migrate_storage(self.config, self.db)}
        except Exception as error: self.storage_moved = {}; logging.getLogger("asmrai").error("Migration der Personen-Dateien fehlgeschlagen: %s", error, exc_info=True)
        self.resumed_jobs = self.jobs.resume()

    def _normalize_saved_trigger_libraries(self) -> int:
        """Migrate every existing creator library, not only the open tab.

        Older profiles may retain duplicate confirmed names or a semantic name
        paired with the former coarse tapping recipe.  Apply the same merge
        and semantic recipe repair to all persisted profiles at startup.
        """
        from .triggers import normalize_saved_library
        changed = 0
        for row in self.db.query("SELECT creator_id,data FROM profiles"):
            profile = json.loads(row["data"])
            library = profile.get("trigger_library") or []
            if not library: continue
            normalized = normalize_saved_library(self.db, int(row["creator_id"]), library)
            if dumps(normalized) == dumps(library): continue
            profile["trigger_library"] = normalized
            self.db.execute("UPDATE profiles SET data=?,updated=? WHERE creator_id=?", (dumps(profile), time.time(), row["creator_id"]))
            changed += 1
        if changed: logging.getLogger("asmrai").info("%d gespeicherte Triggerbibliothek(en) normalisiert", changed)
        return changed

    def _rebuild_profile_job(self, ctx, params: dict) -> None:
        creator_id = int(params["creator_id"])
        ctx.log("Stilwerte und Triggerbibliothek werden aus den vorhandenen Analysemerkmalen neu berechnet …")
        build_profile(self.db, creator_id)
        ctx.progress(1.0, "Profil und Triggerbibliothek aktualisiert.")

    def _vision_examples_job(self, ctx, params: dict) -> None:
        """Bild/Ton-Abgleich: Vision-Modell beschriftet nur die Trigger-Beispiele; danach wird die Bibliothek mit dem Bildbefund neu gebaut."""
        from . import vision
        creator_id = int(params["creator_id"]); model = self.config.get("vision", "model")
        if not model: raise ValueError("Kein Vision-Modell konfiguriert (config.yaml vision.model).")
        vision.require_service(self.config)
        ctx.log("Vision beschriftet die Original-Beispiele der Triggerbibliothek (ohne Zeitlimit, CPU) ...")
        result = vision.analyze_examples(self.config, self.db, creator_id, model, ctx)
        ctx.log(f"{result['labelled']} neue Bilder beschriftet, {result['failed']} fehlgeschlagen ({result['points']} Beispiele). Bibliothek wird mit dem Bildbefund neu berechnet ...")
        build_profile(self.db, creator_id)
        ctx.progress(1.0, "Bild/Ton-Abgleich abgeschlossen.")

    def start_vision_examples(self, creator_id: int) -> int:
        creator = self.db.one("SELECT name FROM creators WHERE id=?", (creator_id,))
        if not creator: raise ValueError("Creator nicht gefunden.")
        return self.jobs.submit("vision_examples", f"Bild/Ton-Abgleich: {creator['name']}", {"creator_id": creator_id})

    def _detect_job(self, ctx, params: dict) -> None:
        from . import detect
        creator_id = int(params["creator_id"]); result = detect.run(self.config, self.db, creator_id, ctx)
        minutes = ", ".join(f"{k} {v} min" for k, v in result["minutes"].items()) or "keine Treffer"
        ctx.log(f"Erkannt: {minutes}; gleichzeitig mehrere Trigger: {result['mixed_minutes']} min. Bibliothek wird neu berechnet ...")
        build_profile(self.db, creator_id); ctx.progress(1.0, "Erkennung abgeschlossen.")

    def start_detect(self, creator_id: int) -> int:
        creator = self.db.one("SELECT name FROM creators WHERE id=?", (creator_id,))
        if not creator: raise ValueError("Creator nicht gefunden.")
        return self.jobs.submit("detect", f"Trigger aus Beispielen erkennen: {creator['name']}", {"creator_id": creator_id})

    def marks(self, video_id: int) -> dict:
        from . import detect
        return {"labels": list(detect.LABELS), "marks": self.db.query("SELECT * FROM trigger_marks WHERE video_id=? ORDER BY start", (video_id,)),
                "detections": self.db.query("SELECT start,end,label,ear,score FROM trigger_detections WHERE video_id=? ORDER BY start LIMIT 500", (video_id,)),
                "counts": {r["label"]: r["n"] for r in self.db.query("SELECT label,COUNT(*) AS n FROM trigger_marks GROUP BY label")}}

    def add_mark(self, video_id: int, data: dict) -> dict:
        from . import detect
        if not self.db.one("SELECT 1 AS x FROM videos WHERE id=?", (video_id,)): raise ValueError("Video nicht gefunden.")
        label, ear = str(data.get("label", "")), str(data.get("ear", "both"))
        start, end = float(data.get("start")), float(data.get("end"))
        if label not in detect.LABELS or ear not in detect.EARS: raise ValueError("Unbekannter Trigger oder Ohr.")
        if not (0 <= start < end <= start + 120): raise ValueError("Bereich ungueltig: Ende nach Start, hoechstens 120 s.")
        self.db.execute("INSERT INTO trigger_marks(video_id,start,end,label,ear,created) VALUES(?,?,?,?,?,?)", (video_id, start, end, label, ear, time.time()))
        return self.marks(video_id)

    def delete_mark(self, mark_id: int) -> dict:
        row = self.db.one("SELECT video_id FROM trigger_marks WHERE id=?", (mark_id,))
        if not row: raise ValueError("Markierung nicht gefunden.")
        self.db.execute("DELETE FROM trigger_marks WHERE id=?", (mark_id,))
        return self.marks(row["video_id"])

    # -- Creators -----------------------------------------------------------------------------
    def add_creator(self, name: str, source_dir: str, notes: str = "") -> dict:
        name = name.strip()
        if not name: raise ValueError("Name fehlt.")
        folder = Path(source_dir.strip().strip('"')).resolve()
        if not folder.is_dir(): raise ValueError(f"Ordner nicht gefunden: {folder}")
        nas_root = self.config.nas_root
        if nas_root:
            try: folder.relative_to(nas_root.resolve())
            except ValueError: raise ValueError(f"Creator-Ordner muss auf dem lokalen NAS liegen ({nas_root}).") from None
        slug = pipeline.slugify(name)
        if self.db.one("SELECT 1 AS x FROM creators WHERE slug=?", (slug,)): raise ValueError("Creator existiert bereits.")
        cid = self.db.execute("INSERT INTO creators(slug,name,source_dir,notes,created) VALUES(?,?,?,?,?)", (slug, name, str(folder), notes, time.time()))
        creator = self.db.one("SELECT * FROM creators WHERE id=?", (cid,))
        pipeline.scan_creator(self.db, creator)
        return self.creator_summary(creator)

    def creator_summary(self, creator: dict) -> dict:
        videos = self.db.query("SELECT v.id, v.duration, (SELECT COUNT(*) FROM stages s WHERE s.video_id=v.id AND s.stage='segment' AND s.state='done') AS seg, "
                               "(SELECT COUNT(*) FROM stages s WHERE s.video_id=v.id AND s.stage='transcribe' AND s.state='done') AS tr FROM videos v WHERE v.creator_id=?", (creator["id"],))
        profile = get_profile(self.db, creator["id"])
        return {**creator, "videos": len(videos), "analyzed": sum(v["seg"] for v in videos), "transcribed": sum(v["tr"] for v in videos),
                "hours": round(sum(v["duration"] or 0 for v in videos) / 3600, 2), "has_profile": bool(profile and profile.get("analyzed")),
                "failed": len(self.failed_video_ids(creator["id"])),
                "sessions": self.db.one("SELECT COUNT(*) AS n FROM sessions WHERE creator_id=?", (creator["id"],))["n"]}

    def failed_video_ids(self, creator_id: int) -> list[int]:
        """Videos mit Fehler (Video-Fehler oder eine Stufe im Zustand 'error') - nur diese werden beim Wiederholen angefasst."""
        rows = self.db.query("SELECT v.id FROM videos v WHERE v.creator_id=? AND (v.error IS NOT NULL OR EXISTS "
                             "(SELECT 1 FROM stages s WHERE s.video_id=v.id AND s.state='error')) ORDER BY v.id", (creator_id,))
        return [r["id"] for r in rows]

    def creators(self) -> list[dict]:
        return [self.creator_summary(c) for c in self.db.query("SELECT * FROM creators ORDER BY name")]

    def delete_creator(self, creator_id: int) -> None:
        """Entfernt nur Analysedaten. Die Quellvideos werden niemals angefasst."""
        for row in self.db.query("SELECT id FROM videos WHERE creator_id=?", (creator_id,)):
            shutil.rmtree(self.config.work / str(row["id"]), ignore_errors=True)
        self.db.execute("DELETE FROM creators WHERE id=?", (creator_id,))

    def start_process(self, creator_id: int, options: dict) -> int:
        creator = self.db.one("SELECT * FROM creators WHERE id=?", (creator_id,))
        if not creator: raise ValueError("Creator nicht gefunden.")
        params = {k: options.get(k) for k in ("transcribe", "whisper_model", "language", "force", "video_ids", "stages", "vision", "vision_model") if options.get(k) is not None}
        title = f"Analyse: {creator['name']}"
        if options.get("only_failed"):
            failed = self.failed_video_ids(creator_id)
            if not failed: raise ValueError("Keine fehlgeschlagenen Videos.")
            params["video_ids"] = failed; title = f"Analyse (nur fehlgeschlagene, {len(failed)}): {creator['name']}"
        priority = int(options.get("priority") or 0)          # keine automatische Bevorzugung: Reihenfolge = Eingang; Aendern per "Vorziehen" im Dashboard
        return self.jobs.submit("process", title, {"creator_id": creator_id, **params}, priority)

    def videos(self, creator_id: int) -> list[dict]:
        rows = self.db.query("SELECT * FROM videos WHERE creator_id=? ORDER BY title", (creator_id,))
        for row in rows:
            row["stages"] = {k: v["state"] for k, v in self.db.stages(row["id"]).items()}
        return rows

    def video_detail(self, video_id: int) -> dict:
        row = self.db.one("SELECT * FROM videos WHERE id=?", (video_id,))
        if not row: raise KeyError("Video nicht gefunden")
        row["stages"] = self.db.stages(video_id)
        row["segments"] = [{**s, "features": json.loads(s["features"] or "{}")} for s in self.db.query("SELECT * FROM segments WHERE video_id=? ORDER BY start", (video_id,))]
        transcript = self.db.one("SELECT language,words,data FROM transcripts WHERE video_id=?", (video_id,))
        row["transcript"] = {"language": transcript["language"], "words": transcript["words"], "segments": json.loads(transcript["data"])["segments"]} if transcript else None
        visual = self.config.work / str(video_id) / "visual.json"
        row["visual"] = json.loads(visual.read_text(encoding="utf-8")) if visual.exists() else None
        vision_file = self.config.work / str(video_id) / "vision.json"
        vision = json.loads(vision_file.read_text(encoding="utf-8")) if vision_file.exists() else {}
        reviewed = {x["frame_index"]: x for x in self.db.query("SELECT frame_index,labels,approved FROM vision_labels WHERE video_id=?", (video_id,))}
        row["vision"] = {**vision, "frames": [{**frame, "frame_index": int(frame.get("frame_index", index)), "review": ({**reviewed[int(frame.get("frame_index", index))], "labels": json.loads(reviewed[int(frame.get("frame_index", index))]["labels"])} if int(frame.get("frame_index", index)) in reviewed else None)} for index, frame in enumerate(vision.get("frames", []))]}
        return row

    def save_vision_label(self, video_id: int, frame_index: int, labels: dict, approved: bool) -> dict:
        from .vision import clean_label
        video = self.db.one("SELECT duration FROM videos WHERE id=?", (video_id,))
        if not video: raise KeyError("Video nicht gefunden")
        vision_file = self.config.work / str(video_id) / "vision.json"
        frames = json.loads(vision_file.read_text(encoding="utf-8")).get("frames", []) if vision_file.exists() else []
        if frame_index < 0 or frame_index >= len(frames): raise ValueError("Vision-Frame nicht gefunden")
        clean = clean_label(labels)
        now = time.time()
        self.db.execute("INSERT INTO vision_labels(video_id,frame_index,frame_time,labels,approved,created,updated) VALUES(?,?,?,?,?,?,?) "
                        "ON CONFLICT(video_id,frame_index) DO UPDATE SET labels=excluded.labels,approved=excluded.approved,updated=excluded.updated",
                        (video_id, frame_index, float(frames[frame_index].get("t", 0)), dumps(clean), int(approved), now, now))
        return {"frame_index": frame_index, "labels": clean, "approved": bool(approved)}

    def vision_dataset_status(self) -> dict:
        approved = self.db.one("SELECT COUNT(*) AS n FROM vision_labels WHERE approved=1")["n"]
        total = self.db.one("SELECT COUNT(*) AS n FROM vision_labels")["n"]
        target = self.config.data / "datasets" / "vision" / "labels.jsonl"
        return {"reviewed": total, "approved": approved, "dataset": "data/datasets/vision/labels.jsonl", "ready": target.exists()}

    def export_vision_dataset(self, ctx=None) -> dict:
        """Write only explicitly approved local labels as JSONL for a later VLM/LoRA fine-tune."""
        rows = self.db.query("SELECT l.video_id,l.frame_index,l.frame_time,l.labels,v.path FROM vision_labels l JOIN videos v ON v.id=l.video_id WHERE l.approved=1 ORDER BY l.video_id,l.frame_index")
        if not rows: raise ValueError("Noch keine bestätigten Vision-Labels. Erst Frames prüfen und bestätigen.")
        folder = self.config.data / "datasets" / "vision"; folder.mkdir(parents=True, exist_ok=True)
        target = folder / "labels.jsonl"; count = 0
        with target.open("w", encoding="utf-8") as out:
            for row in rows:
                image = self.config.work / str(row["video_id"]) / "vision" / f"{row['frame_index']}.jpg"
                if not image.is_file(): continue
                labels = json.loads(row["labels"])
                # A generic scene description trains categories, never identity or biometric attributes.
                prompt = json.dumps(labels, ensure_ascii=False)
                out.write(json.dumps({"image": str(image), "messages": [{"role": "user", "content": "Label this ASMR frame by visible actions and objects. JSON only."}, {"role": "assistant", "content": prompt}]}, ensure_ascii=False) + "\n")
                count += 1
                if ctx: ctx.progress(count / max(len(rows), 1), f"{count}/{len(rows)} bestätigte Frames")
        if not count: raise ValueError("Die bestätigten Keyframes sind nicht mehr vorhanden. Vision-Analyse erneut ausführen.")
        return {"frames": count, "dataset": str(target)}

    def _vision_dataset_job(self, ctx, params) -> None:
        result = self.export_vision_dataset(ctx)
        ctx.log(f"Vision-Trainingsdatensatz erstellt: {result['frames']} Frames – {result['dataset']}")

    def video_series(self, video_id: int, points: int = 600) -> dict:
        import numpy as np
        file = self.config.work / str(video_id) / "features.npy"
        if not file.exists(): return {"block": 0.5, "rms_db": [], "pan": [], "onset": []}
        from .analysis import FEATURE_NAMES
        feat = np.load(file); step = max(1, len(feat) // points); n = len(feat) // step * step
        def reduce(name: str, fn=np.mean):
            return [round(float(v), 2) for v in fn(feat[:n, FEATURE_NAMES.index(name)].reshape(-1, step), axis=1)]
        return {"block": float(self.config.get("analysis", "block_seconds", 0.5)) * step, "rms_db": reduce("rms_db"), "pan": reduce("pan"), "onset": reduce("onset_rate", np.max)}

    # -- Sessions -----------------------------------------------------------------------------
    def create_session(self, data: dict) -> dict:
        persona = self.db.one("SELECT * FROM personas WHERE slug=?", (data["persona"],)) if data.get("persona") else None
        if data.get("persona") and not persona: raise ValueError("Person nicht gefunden.")
        style_source, fusion = str(data.get("style_source") or ""), None
        if style_source.isdigit(): data = {**data, "creator_id": int(style_source)}
        if persona:   # Person liefert Stimme, Aussehen, Bild, Trigger-Repertoire und (falls gesetzt) den Stil
            # A weighted XTTS-latent blend remains an optional creative choice,
            # never a default that can replace an intelligible source voice.
            persona_voice = persona["voice"] if not str(persona.get("voice") or "").startswith("blend:") else None
            data = {**data, "voice": data.get("voice") or persona_voice,             # ausdruecklich gewaehlte Stimme hat Vorrang vor der des Modells
                     "creator_id": persona["style_creator_id"] or data.get("creator_id"),
                    "triggers": json.loads(persona["triggers"] or "[]") or data.get("triggers")}
        creator_id = data.get("creator_id")
        if style_source == "default": creator_id = None
        elif persona and not style_source.isdigit() and not data.get("creator_id") or style_source == "fusion":
            if persona and get_fusion(self.db, persona["slug"]): fusion, creator_id = persona["slug"], None            # Fusion aller Creator hat Vorrang vor dem Einzelstil
            elif style_source == "fusion": raise ValueError("Fuer dieses AI-Modell wurde noch kein Stil verschmolzen (Tab Personen -> Imaginaeren Creator bauen).")
        if creator_id and not self.db.one("SELECT 1 AS x FROM creators WHERE id=?", (creator_id,)): raise ValueError("Creator nicht gefunden.")
        seed = int(data.get("seed") or int(time.time()) % 100000)
        # An empty style means random valid creator style for a plain session.
        # A selected persona keeps its own style/fusion preference above.
        if not creator_id and not persona and not style_source:
            candidates = [c for c in self.creators() if c.get("has_profile")]
            if candidates: creator_id = random.Random(seed).choice(candidates)["id"]
        creator = self.db.one("SELECT * FROM creators WHERE id=?", (creator_id,)) if creator_id else None
        voice_id = data.get("voice") or None
        if not voice_id and creator:
            own = self.db.one("SELECT consent FROM voices WHERE slug=?", (f"{creator['slug']}-ref",))
            if own and own["consent"]: voice_id = f"own:{creator['slug']}-ref"
        if not voice_id:
            available = voices.list_voices(self.config, self.db)
            # A single consented reference preserves timbre better than a
            # mean of several XTTS speaker embeddings.
            eligible = [v["id"] for v in available if v.get("consent") and v.get("kind") == "own"]
            if not eligible: eligible = [v["id"] for v in available if v.get("consent") and v.get("kind") == "builtin"]
            voice_id = random.Random(seed + 17).choice(eligible) if eligible else None
        face_ref = data.get("face_ref") if data.get("face_ref") in self.characters() else None
        if not face_ref and creator:
            refs = sorted(p.name for p in self.config.characters.glob(f"{creator['slug']}_face_*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if refs: face_ref = random.Random(seed + 29).choice(refs)
        auto_themes = ["cozy late-night studio", "quiet rain room", "warm candle-lit reading nook", "soft twilight bedroom"]
        theme = str(data.get("theme", "")).strip()[:300] or random.Random(seed + 41).choice(auto_themes)
        requested_whisper = data.get("whisper")
        # A consented creator reference is normally already whispered.  The
        # old 0.85 spectral-noise conversion destroyed its timbre.
        whisper = float(requested_whisper) if requested_whisper not in (None, "") else 0.0
        trigger_names = [str(x)[:80] for x in (data.get("trigger_names") or []) if str(x).strip()][:32]
        # Resolve selected recipes with the chosen style first, then all other
        # creator profiles.  This preserves a cross-creator checkbox choice.
        from .triggers import is_generatable_library_entry
        matched_recipes, requested_names, found_names = [], set(trigger_names), set()
        profile_order = ([creator] if creator else []) + [c for c in self.creators() if not creator or c["id"] != creator["id"]]
        for source in profile_order:
            for entry in (get_profile(self.db, source["id"]) or {}).get("trigger_library", []):
                if entry.get("name") in requested_names and is_generatable_library_entry(entry):
                    # Keep collecting identically named entries from every
                    # creator.  They represent additional observations, not
                    # competing first-match choices.
                    matched_recipes.append(entry)
                    found_names.add(entry["name"])
        if not trigger_names:
            raise ValueError("Mindestens einen zuvor erkannten Audio-Trigger aus der Triggerbibliothek auswählen.")
        missing_names = sorted(requested_names - found_names)
        if missing_names:
            raise ValueError("Nicht mehr in der Triggerbibliothek: " + ", ".join(missing_names))
        from .triggers import merge_libraries
        selected_recipes = merge_libraries([(matched_recipes, 1.0)], top=max(16, len(trigger_names)))
        if not selected_recipes:
            raise ValueError("Kein auswählbarer Bibliotheks-Trigger vorhanden.")
        # Sessions are driven only by confirmed, concrete library recipes;
        # broad legacy categories cannot create an unrecognised sound.
        data = {**data, "triggers": sorted({entry["recipe"]["kind"] for entry in selected_recipes})}
        params = {"duration_min": max(0.5, min(float(data.get("duration_min", 10)), 120)), "seed": seed,
                  "language": data.get("language", "en"), "theme": theme, "speech": bool(data.get("speech", True)),
                  "speech_share": data.get("speech_share"), "voice": voice_id,
                  "triggers": data.get("triggers"), "trigger_names": trigger_names, "selected_trigger_recipes": selected_recipes,
                  "visual_triggers": [str(x)[:80] for x in (data.get("visual_triggers") or []) if str(x).strip()][:16],
                  "materials": [str(x) for x in (data.get("materials") or []) if str(x) in {"wood", "plastic", "glass", "nails", "metal", "skin", "sticky"}] or None, "pace": float(data.get("pace", 1.0)), "trigger_length_scale": max(1.0, min(float(data.get("trigger_length_scale", 1.8)), 4.0)), "target_db": float(data.get("target_db", -26)),
                  "relax": float(data["relax"]) if data.get("relax") not in (None, "") else None, "style": data.get("style") or None, "hair": data.get("hair") or None,
                  "face_ref": face_ref,
                  "fusion": fusion, "persona": persona["slug"] if persona else None, "appearance": persona["appearance"] if persona else "", "character": persona["image"] if persona else None,
                  "personality": persona["personality"] if persona else "", "catchphrases": json.loads(persona["catchphrases"] or "[]") if persona else [],
                  "setting": persona["setting"] if persona else "", "whisper": max(0.0, min(0.55, whisper))}
        chosen = params["trigger_names"] or params["visual_triggers"]
        style_name = creator["name"] if creator else (persona["name"] if persona else "Original")
        name = (data.get("name") or "").strip() or f"{style_name} · {(chosen[0].replace('_', ' ') if chosen else 'ASMR Session')}"
        sid = self.db.execute("INSERT INTO sessions(creator_id,name,params,status,created,updated) VALUES(?,?,?,?,?,?)",
                              (creator_id, name, dumps(params), "planned", time.time(), time.time()))
        session = self.db.one("SELECT * FROM sessions WHERE id=?", (sid,))
        self.db.execute("UPDATE sessions SET plan=? WHERE id=?", (dumps(generate.make_plan(self.config, self.db, session)), sid))
        return self.session(sid)

    def replan(self, session_id: int, seed: int | None = None) -> dict:
        session = self.db.one("SELECT * FROM sessions WHERE id=?", (session_id,))
        params = json.loads(session["params"])
        if seed is not None: params["seed"] = int(seed)
        # A revised plan must not retain an old audio/video path: otherwise
        # the dashboard can play media rendered for a different plan.
        self.db.execute("UPDATE sessions SET params=?, plan=NULL, status='planned', audio_path=NULL, video_path=NULL, error=NULL, updated=? WHERE id=?", (dumps(params), time.time(), session_id))
        session = self.db.one("SELECT * FROM sessions WHERE id=?", (session_id,))
        self.db.execute("UPDATE sessions SET plan=? WHERE id=?", (dumps(generate.make_plan(self.config, self.db, session)), session_id))
        return self.session(session_id)

    def update_plan_durations(self, session_id: int, durations: list[object]) -> dict:
        """Persist user-resized timeline segments and invalidate stale renders.

        The total running time is deliberately controlled by the client-side
        adjacent resize gesture.  Server-side validation still prevents a
        malformed request from creating zero/negative or unreasonable clips.
        """
        session = self.db.one("SELECT * FROM sessions WHERE id=?", (session_id,))
        if not session: raise KeyError("Session nicht gefunden")
        plan = json.loads(session["plan"] or "[]")
        if not isinstance(durations, list) or len(durations) != len(plan):
            raise ValueError("Die Anzahl der Segmentdauern stimmt nicht mit dem Plan überein.")
        cursor = 0.0
        for item, raw in zip(plan, durations):
            try: duration = round(float(raw), 2)
            except (TypeError, ValueError): raise ValueError("Ungültige Segmentdauer.") from None
            if not 0.25 <= duration <= 600:
                raise ValueError("Eine Segmentdauer muss zwischen 0,25 und 600 Sekunden liegen.")
            item["start"] = round(cursor, 2); item["duration"] = duration; cursor += duration
        # Existing media belongs to a different timing plan. Keep its files on
        # disk but detach them from the session so it can never be played as
        # if it matched the edited timeline.
        self.db.execute("UPDATE sessions SET plan=?,status='planned',audio_path=NULL,video_path=NULL,error=NULL,updated=? WHERE id=?",
                        (dumps(plan), time.time(), session_id))
        return self.session(session_id)

    def session(self, session_id: int) -> dict:
        row = self.db.one("SELECT * FROM sessions WHERE id=?", (session_id,))
        if not row: raise KeyError("Session nicht gefunden")
        row["params"] = json.loads(row["params"]); row["plan"] = json.loads(row["plan"]) if row["plan"] else []
        row["has_audio"] = bool(row["audio_path"] and Path(row["audio_path"]).exists()); row["has_video"] = bool(row["video_path"] and Path(row["video_path"]).exists())
        row.pop("audio_path"), row.pop("video_path")
        return row

    def sessions(self) -> list[dict]:
        rows = self.db.query("SELECT s.id,s.name,s.status,s.created,s.params,s.audio_path,s.video_path,c.name AS creator FROM sessions s LEFT JOIN creators c ON c.id=s.creator_id ORDER BY s.id DESC")
        for row in rows:
            row["params"] = json.loads(row["params"]); row["has_audio"] = bool(row["audio_path"] and Path(row["audio_path"]).exists())
            row["has_video"] = bool(row["video_path"] and Path(row["video_path"]).exists()); row.pop("audio_path"); row.pop("video_path")
        return rows

    def delete_session(self, session_id: int) -> None:
        shutil.rmtree(self.config.sessions / str(session_id), ignore_errors=True)
        self.db.execute("DELETE FROM sessions WHERE id=?", (session_id,))

    # -- Characters (eigene Referenzbilder fuer ComfyUI) ------------------------------------------
    def person_image(self, slug: str) -> Path | None:
        row = self.db.one("SELECT image FROM personas WHERE slug=?", (slug,))
        return looks.persona_image_path(self.config, slug, row["image"] if row else None)

    def characters(self) -> list[str]:
        return sorted(p.name for p in self.config.characters.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    def add_character(self, name: str, data_b64: str, consent: bool) -> str:
        if not consent: raise ValueError("Bitte bestaetigen: eigene/KI-generierte Figur oder Einwilligung der abgebildeten Person liegt vor.")
        stem = pipeline.slugify(Path(name).stem); suffix = Path(name).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}: raise ValueError("Nur JPG/PNG.")
        (self.config.characters / f"{stem}{suffix}").write_bytes(base64.b64decode(data_b64)); return f"{stem}{suffix}"

    # -- Freigaben & Assets ------------------------------------------------------------------------
    def set_consent(self, creator_id: int, data: dict) -> dict:
        return assets.set_consent(self.db, creator_id, bool(data.get("voice")), bool(data.get("face")), data.get("note", ""))

    def start_assets(self, creator_id: int, action: str) -> int:
        kind = "face" if action.startswith("face") else "voice"
        creator = assets.require_consent(self.db, creator_id, kind)       # sofort ablehnen statt erst im Job
        labels = {"voice_refs": "Referenzstimme", "voice_dataset": "Stimm-Datensatz", "voice_train": "XTTS-Fine-Tuning", "face_refs": "Gesichts-Referenzen"}
        if action not in labels: raise ValueError("Unbekannte Aktion.")
        return self.jobs.submit("assets", f"{labels[action]}: {creator['name']}", {"creator_id": creator_id, "action": action})

    def _import_looks_job(self, ctx, params) -> None:
        result = looks.import_looks(self.config, self.db, ctx, params.get("slug"))
        for slug in result["models"]:
            self.sync_persona_image(slug); looks.export_person(self.config, self.db, slug)

    # -- Imaginaerer Creator: Stile aller Creator verschmelzen + Stimmen mischen ------------------------
    LABEL_TRIGGER = {"tapping": ["tapping"], "brushing": ["brushing", "scratching"], "breath": ["breath"], "texture": ["crinkle"], "speech": ["speech"]}

    def fusion_candidates(self) -> list[dict]:
        out = []
        for c in self.db.query("SELECT * FROM creators ORDER BY name"):
            p = get_profile(self.db, c["id"]) or {}
            out.append({"id": c["id"], "name": c["name"], "analyzed": p.get("analyzed", 0), "videos": p.get("videos", 0), "hours": p.get("hours", 0.0),
                        "usable": bool(p.get("labels")), "consent_voice": bool(c.get("consent_voice")), "consent_face": bool(c.get("consent_face"))})
        return out

    def start_fusion(self, slug: str, data: dict) -> int:
        persona = self.db.one("SELECT name FROM personas WHERE slug=?", (slug,))
        if not persona: raise ValueError("AI-Modell nicht gefunden.")
        usable = [c for c in self.fusion_candidates() if c["usable"]]
        if not usable: raise ValueError("Noch kein Creator analysiert - zuerst die Analyse (mit Transkription) laufen lassen.")
        given = {str(k): float(v) for k, v in (data.get("weights") or {}).items() if float(v) > 0}
        weights = {str(c["id"]): given.get(str(c["id"]), c["hours"] or 1.0) for c in usable if not given or str(c["id"]) in given}
        if not weights: raise ValueError("Kein Creator mit Gewicht gewaehlt.")
        return self.jobs.submit("fusion", f"Imaginaeren Creator bauen: {persona['name']}",
                                {"slug": slug, "weights": weights, "blend_voice": bool(data.get("blend_voice", True)), "adapt_triggers": bool(data.get("adapt_triggers", True)),
                                 "relax": float(data.get("relax", 0.6))})

    def _fusion_job(self, ctx, params) -> None:
        slug = params["slug"]; items = []
        ctx.log("Schritt 1/3: Stile der Creator werden verschmolzen ...")
        for creator in self.db.query("SELECT * FROM creators"):
            weight = params["weights"].get(str(creator["id"]))
            if weight: items.append((creator["name"], get_profile(self.db, creator["id"]), float(weight)))
        fused = fuse_profiles(items); save_fusion(self.db, slug, params["weights"], fused)
        ctx.log("  Anteile: " + ", ".join(f"{k} {v['share'] * 100:.0f} %" for k, v in sorted(fused["labels"].items(), key=lambda kv: -kv[1]["share"])))
        ctx.log("  Quellen: " + ", ".join(f"{f['creator']} {f['weight'] * 100:.0f} %" for f in fused["fused_from"]))
        ctx.progress(0.34)
        if params.get("adapt_triggers"):
            triggers = sorted({t for label, info in fused["labels"].items() if info["share"] >= 0.03 for t in self.LABEL_TRIGGER.get(label, [])})
            if len(triggers) >= 2:
                self.db.execute("UPDATE personas SET triggers=?, style_creator_id=NULL WHERE slug=?", (dumps(triggers), slug)); ctx.log(f"  Trigger-Repertoire des Modells: {', '.join(triggers)}")
        ctx.progress(0.4); ctx.check()
        if params.get("blend_voice"):
            ctx.log("Schritt 2/3: Stimmen werden zu einer entspannten Stimme gemischt ...")
            from .synth import voice as voices
            own = [v["id"] for v in voices.list_voices(self.config, self.db) if v["kind"] == "own" and v["consent"]]
            if own:
                sources = [{"voice": v, "weight": 1.0} for v in own] + [{"voice": f"builtin:{self.config.get('xtts', 'default_speaker', 'Claribel Dervla')}", "weight": 0.25}]
                blend.create_blend(self.config, self.db, slug, "Fusion-Stimme", sources, min(0.12, params.get("relax", 0.08)), False, ctx)
            else: ctx.log("  Keine freigegebene eigene Stimme vorhanden - uebersprungen (erst 'Referenzstimme erzeugen' bei den Creatorn).", logging.WARNING)
        ctx.progress(0.95); looks.export_person(self.config, self.db, slug)
        ctx.log("Schritt 3/3: Fertig - im Generator ist der Stil jetzt automatisch 'Fusion'. Die Stimmenmischung bleibt optional, damit sie keine hochwertige Referenzstimme ersetzt.")

    # -- Stimmen mischen -------------------------------------------------------------------------
    def _voice_blend_job(self, ctx, params) -> None:
        result = blend.create_blend(self.config, self.db, params["slug"], params["name"], params["sources"], params.get("relax", 0.5), params.get("set_default", True), ctx, params.get("language", "en"))
        ctx.log(f"Fertig: {result['voice']} aus {result['sources']} Stimme(n)")

    def start_voice_blend(self, slug: str, data: dict) -> int:
        """Mischt Stimmen zu einer neuen Stimme des AI-Modells. use_all: alle freigegebenen eigenen Stimmen + weiche eingebaute Grundstimme."""
        from .synth import voice as voices
        if not self.db.one("SELECT 1 AS x FROM personas WHERE slug=?", (slug,)): raise ValueError("AI-Modell nicht gefunden.")
        sources = list(data.get("sources") or [])
        if data.get("use_all"):
            sources = [{"voice": v["id"], "weight": 1.0} for v in voices.list_voices(self.config, self.db) if v["kind"] == "own" and v["consent"]]
            sources.append({"voice": f"builtin:{self.config.get('xtts', 'default_speaker', 'Claribel Dervla')}", "weight": float(data.get("soft_weight", 0.25))})
        blend.validate_sources(self.db, sources)               # sofort ablehnen (z. B. fehlende Einwilligung) statt erst im Job
        name = (data.get("name") or "").strip() or "Entspannter Mix"
        return self.jobs.submit("voice_blend", f"Stimme mischen: {name} ({slug})", {"slug": slug, "name": name, "sources": sources, "relax": float(data.get("relax", 0.5)),
                                                                                  "set_default": bool(data.get("set_default", True)), "language": data.get("language", "en")})

    def manage_generated_voice(self, voice_id: str, action: str) -> dict:
        """Delete or rebuild only generated voice artefacts, never consent references.

        ``own:`` rows are original, consent-backed references and deliberately
        stay on their existing explicit delete route.  A blend can be rebuilt
        from its stored, consent-checked recipe.  A trained XTTS model is
        rebuilt by queuing a fresh training run for its source creator.
        """
        kind, sep, ref = str(voice_id).partition(":")
        if not sep or kind not in {"blend", "trained"}:
            raise ValueError("Nur erzeugte Mix- oder XTTS-Fine-Tuning-Stimmen können hier verwaltet werden.")
        if action not in {"delete", "regenerate"}:
            raise ValueError("Unbekannte Stimmen-Aktion.")
        if kind == "blend":
            model_slug, slash, mix = ref.partition("/")
            if not slash or not model_slug or not mix:
                raise ValueError("Ungültige Mix-Stimme.")
            folder = blend.blend_dir(self.config, model_slug, mix)
            meta_file = folder / "blend.json"
            if not meta_file.is_file():
                raise ValueError("Mix-Rezept nicht gefunden.")
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if action == "delete":
                shutil.rmtree(folder)
                self.db.execute("UPDATE personas SET voice_model=NULL, voice=? WHERE slug=? AND (voice_model=? OR voice=?)",
                                (f"builtin:{self.config.get('xtts', 'default_speaker', 'Claribel Dervla')}", model_slug, voice_id, voice_id))
                looks.export_person(self.config, self.db, model_slug)
                return {"deleted": voice_id}
            blend.validate_sources(self.db, list(meta.get("sources") or []))
            job = self.jobs.submit("voice_blend", f"Stimme neu erzeugen: {meta.get('name', mix)} ({model_slug})", {
                "slug": model_slug, "name": meta.get("name", mix), "sources": meta["sources"],
                "relax": float(meta.get("relax", 0.08)), "set_default": True, "language": meta.get("language", "en"),
            })
            return {"job": job}

        # Trained voices are one output folder per consent-backed Creator.
        slug = ref.strip()
        creator = self.db.one("SELECT id,name FROM creators WHERE slug=?", (slug,))
        if not creator:
            raise ValueError("Ursprünglicher Creator für das XTTS-Modell nicht gefunden.")
        output = self.config.data / "voice_models" / f"{slug}-xtts"
        if action == "delete":
            shutil.rmtree(output, ignore_errors=True)
            voices._trained_models.pop(slug, None)
            self.db.execute("UPDATE personas SET voice_model=NULL, voice=? WHERE voice_model=? OR voice=?",
                            (f"builtin:{self.config.get('xtts', 'default_speaker', 'Claribel Dervla')}", voice_id, voice_id))
            return {"deleted": voice_id}
        # A new run must not accidentally expose an old manifest after a failed
        # trainer process. The reference/dataset stay intact and are reused.
        shutil.rmtree(output, ignore_errors=True)
        voices._trained_models.pop(slug, None)
        return {"job": self.start_assets(int(creator["id"]), "voice_train")}

    # -- AI-Modelle (ai_models/<modell>/: Bilder + _data) -------------------------------------------
    def models_overview(self) -> dict:
        root = looks.models_root(self.config)
        if root.is_dir(): looks.ensure_personas(self.config, self.db)        # jeder Modell-Ordner hat genau eine Person
        models = [looks.model_summary(self.config, self.db, folder) for folder in looks.model_folders(self.config)]
        return {"root": str(root), "root_exists": root.is_dir(), "pending": sum(m["pending"] for m in models), "models": models,
                "looks": self.db.query("SELECT * FROM looks ORDER BY persona_slug, group_name, id")}

    def create_model(self, name: str) -> dict:
        """Legt einen neuen Modell-Ordner (und seine Person) an; die Bilder legst du danach in den Ordner."""
        name = (name or "").strip()
        if not name: raise ValueError("Name fehlt.")
        slug = looks.slugify(name)
        if self.db.one("SELECT 1 AS x FROM personas WHERE slug=?", (slug,)) or any(looks.slugify(f.name) == slug for f in looks.model_folders(self.config)):
            raise ValueError("Ein Modell mit diesem Namen existiert bereits.")
        (looks.models_root(self.config) / slug).mkdir(parents=True, exist_ok=True)
        looks.ensure_persona(self.config, self.db, slug, name)
        return looks.model_summary(self.config, self.db, looks.model_dir(self.config, slug))

    def sync_persona_image(self, slug: str) -> None:
        """Hat die Person noch kein Bild, wird der beste frontale Look ihr Referenzbild."""
        row = self.db.one("SELECT image FROM personas WHERE slug=?", (slug,))
        best = looks.best_frontal(self.config, self.db, slug)
        if row and not row["image"] and best:
            target = looks.person_dir(self.config, slug, create=True) / "main.jpg"; shutil.copy2(best, target)
            self.db.execute("UPDATE personas SET image=? WHERE slug=?", (target.name, slug))

    def update_look(self, look_id: int, data: dict) -> dict:
        row = self.db.one("SELECT * FROM looks WHERE id=?", (look_id,))
        if not row: raise KeyError("Look nicht gefunden")
        angle = data.get("angle", row["angle"])
        if angle not in ("front", "three_quarter", "profile", "back", "unknown"): raise ValueError("Unbekannter Winkel.")
        self.db.execute("UPDATE looks SET angle=?, hair=? WHERE id=?", (angle, (data.get("hair", row["hair"]) or "").strip()[:40] or None, look_id))
        if row["persona_slug"]: looks.export_person(self.config, self.db, row["persona_slug"])
        return self.db.one("SELECT * FROM looks WHERE id=?", (look_id,))

    # -- Personen (virtuelle Figuren) --------------------------------------------------------------
    def personas(self) -> list[dict]:
        rows = self.db.query("SELECT p.*, c.name AS style_creator FROM personas p LEFT JOIN creators c ON c.id=p.style_creator_id ORDER BY p.name")
        for row in rows:
            row["triggers"] = json.loads(row["triggers"] or "[]"); row["catchphrases"] = json.loads(row["catchphrases"] or "[]")
        return rows

    def save_persona(self, data: dict) -> dict:
        name = (data.get("name") or "").strip()
        if not name: raise ValueError("Name fehlt.")
        image, slug_now = data.get("image") or None, pipeline.slugify(name)
        existing = self.db.one("SELECT image FROM personas WHERE slug=?", (slug_now,))
        if not image and existing: image = existing["image"]                    # Hauptbild aus dem Modell-Ordner beim Speichern nicht verlieren
        if image and image not in self.characters() and not looks.persona_image_path(self.config, slug_now, image):
            raise ValueError("Referenzbild unbekannt - zuerst unter 'Stimmen & Figuren' hochladen.")
        voice = data.get("voice") or None
        if voice and voice.startswith("own:"):
            row = self.db.one("SELECT consent FROM voices WHERE slug=?", (voice[4:],))
            if not row or not row["consent"]: raise ValueError("Diese Stimme hat keine dokumentierte Einwilligung.")
        slug = pipeline.slugify(name)
        triggers = [t for t in (data.get("triggers") or []) if t in {"tapping", "brushing", "scratching", "breath", "crinkle", "speech"}]
        self.db.execute("INSERT INTO personas(slug,name,appearance,image,voice,style_creator_id,triggers,notes,created) VALUES(?,?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(slug) DO UPDATE SET name=excluded.name, appearance=excluded.appearance, image=excluded.image, voice=excluded.voice, "
                        "style_creator_id=excluded.style_creator_id, triggers=excluded.triggers, notes=excluded.notes",
                        (slug, name, str(data.get("appearance", ""))[:500], image, voice, data.get("style_creator_id") or None, dumps(triggers), str(data.get("notes", ""))[:500], time.time()))
        looks.person_dir(self.config, slug, create=True)          # jede Person = ein Modell-Ordner
        looks.export_person(self.config, self.db, slug)
        return next(p for p in self.personas() if p["slug"] == slug)

    def generate_persona(self, data: dict) -> dict:
        """Erfindet eine neue, eigene virtuelle Person und legt sie an (Porträt wird separat als Job erzeugt)."""
        seed = int(data.get("seed") or int(time.time()) % 100000)
        taken = {p["name"] for p in self.personas()}
        info = creator_gen.generate(self.config, seed, str(data.get("hints", ""))[:300], data.get("language", "en"), taken)
        slug = pipeline.slugify(info["name"])
        default_voice = f"builtin:{self.config.get('xtts', 'default_speaker', 'Claribel Dervla')}"
        self.db.execute(
            "INSERT INTO personas(slug,name,appearance,voice,triggers,notes,created,personality,setting,catchphrases,backstory,voice_note,age,origin) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (slug, info["name"], info["appearance"], data.get("voice") or default_voice, dumps(info["triggers"]), f"generiert ({info['source']}, seed {seed})", time.time(),
             info["personality"], info["setting"], dumps(info["catchphrases"]), info["backstory"], info["voice"], info["age"], "generated"))
        for part in ("voice", "look"): (looks.person_dir(self.config, slug, create=True) / "models" / part).mkdir(parents=True, exist_ok=True)   # spaeter trainierte Modelle
        looks.export_person(self.config, self.db, slug)
        return next(p for p in self.personas() if p["slug"] == slug)

    def start_portrait(self, slug: str, data: dict | None = None) -> int:
        if not self.db.one("SELECT 1 AS x FROM personas WHERE slug=?", (slug,)): raise ValueError("Person nicht gefunden.")
        return self.jobs.submit("portrait", f"Porträt: {slug}", {"slug": slug, **(data or {})})

    def rename_persona(self, slug: str, new_name: str) -> dict:
        """Aendert nur den Anzeigenamen; die interne Kennung (slug) bleibt, damit Bilder, Looks und Sessions verbunden bleiben."""
        new_name = (new_name or "").strip()
        if not new_name: raise ValueError("Name fehlt.")
        if not self.db.one("SELECT 1 AS x FROM personas WHERE slug=?", (slug,)): raise ValueError("Person nicht gefunden.")
        if self.db.one("SELECT 1 AS x FROM personas WHERE LOWER(name)=LOWER(?) AND slug<>?", (new_name, slug)): raise ValueError("Dieser Name ist schon vergeben.")
        self.db.execute("UPDATE personas SET name=? WHERE slug=?", (new_name[:60], slug))
        looks.export_person(self.config, self.db, slug)
        return next(p for p in self.personas() if p["slug"] == slug)

    def delete_persona(self, slug: str) -> None:
        self.db.execute("DELETE FROM personas WHERE slug=?", (slug,))

    # -- Diagnose -------------------------------------------------------------------------------
    def doctor(self) -> dict:
        cfg = self.config
        def tool(cmd: list[str]) -> str | None:
            try: return subprocess.run(cmd, capture_output=True, text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.splitlines()[0]
            except Exception: return None
        checks = {"ffmpeg": tool([cfg.ffmpeg, "-version"]), "ffprobe": tool([cfg.ffprobe, "-version"])}
        try:
            import torch
            checks["gpu"] = f"{torch.cuda.get_device_name(0)} ({torch.cuda.mem_get_info()[0] / 1024 ** 3:.1f} GB frei)" if torch.cuda.is_available() else "keine CUDA-GPU (CPU)"
        except Exception as error: checks["gpu"] = f"torch fehlt: {error}"
        for key, module in (("faster_whisper", "faster_whisper"), ("xtts (coqui-tts)", "TTS"), ("librosa", "librosa"), ("opencv", "cv2")):
            try: __import__(module); checks[key] = "ok"
            except Exception: checks[key] = None
        checks["xtts_model"] = "ok" if (cfg.path("xtts", "model_dir") / "model.pth").exists() else None
        checks["whisper_cache"] = str(cfg.path("whisper", "cache")) if cfg.path("whisper", "cache").exists() else None
        import urllib.request
        from .comfy import api_url, state
        comfy_state = state(api_url(cfg))
        checks["comfyui"] = None if comfy_state == "nicht erreichbar" else ("erreichbar" if comfy_state == "laeuft" else comfy_state)
        try: urllib.request.urlopen(cfg.get("llm", "base_url", "") + "/health", timeout=2); checks["llm"] = "erreichbar"
        except Exception: checks["llm"] = None
        try: urllib.request.urlopen(cfg.get("vision", "base_url", "") + "/health", timeout=2); checks["vision"] = "erreichbar"
        except Exception: checks["vision"] = None
        return checks

    def overview(self) -> dict:
        return {"creators": self.creators(), "sessions": len(self.db.query("SELECT id FROM sessions")), "jobs": self.jobs.active(),
                "voices": len(voices.list_voices(self.config, self.db))}

    def detected_triggers(self) -> list[dict]:
        """Recognised audio and visual triggers, preserved per creator for review and generation."""
        from .triggers import is_generatable_library_entry
        result = []
        for creator in self.creators():
            profile = get_profile(self.db, creator["id"]) or {}
            result.append({"id": creator["id"], "name": creator["name"],
                           "audio": [entry for entry in (profile.get("trigger_library") or []) if is_generatable_library_entry(entry)],
                           "visual": (profile.get("visual_triggers") or {}).get("triggers") or {}})
        return result

    def rebuild_profile(self, creator_id: int) -> int:
        if not self.db.one("SELECT id FROM creators WHERE id=?", (creator_id,)): raise ValueError("Creator nicht gefunden.")
        return self.jobs.submit("profile", f"Stil/Triggerbibliothek neu berechnen: {self.db.one('SELECT name FROM creators WHERE id=?', (creator_id,))['name']}", {"creator_id": creator_id})

    def rename_trigger(self, creator_id: int, previous_name: str, requested_name: str) -> dict:
        """Rename a confirmed library entry; analysis measurements stay unchanged."""
        from .triggers import trigger_slug
        profile = get_profile(self.db, creator_id)
        if not profile: raise ValueError("Kein Stil-Profil vorhanden.")
        library = profile.get("trigger_library") or []
        if previous_name not in {entry.get("name") for entry in library}: raise ValueError("Trigger ist nicht in der Bibliothek.")
        name = trigger_slug(requested_name)
        # A visible library row can already represent several measured source
        # clusters.  Rename *all* of those source mappings together; updating
        # only the first row made a merged trigger split apart after the next
        # profile rebuild.
        source_rows = self.db.query("SELECT source_name FROM trigger_name_overrides WHERE creator_id=? AND custom_name=?", (creator_id, previous_name))
        source_names = [row["source_name"] for row in source_rows] or [previous_name]
        for source_name in source_names:
            self.db.execute("INSERT OR REPLACE INTO trigger_name_overrides(creator_id,source_name,custom_name,updated) VALUES(?,?,?,?)", (creator_id, source_name, name, time.time()))
        from .triggers import semantic_recipe
        for entry in library:
            if entry.get("name") == previous_name:
                entry["name"] = name; entry["recipe"] = semantic_recipe(name, entry.get("recipe") or {}, entry.get("descriptors"))
        from .triggers import merge_library_entries
        profile["trigger_library"] = merge_library_entries(library)
        self.db.execute("UPDATE profiles SET data=?,updated=? WHERE creator_id=?", (dumps(profile), time.time(), creator_id))
        return {"name": name, "merged": len(profile["trigger_library"]) < len(library), "sources": len(source_names)}

    def _train_trigger_job(self, ctx, params: dict) -> None:
        """CPU-safe input-feature fitting. It has no deadline and is cancellable."""
        creator_id, name = int(params["creator_id"]), str(params["name"])
        profile = get_profile(self.db, creator_id) or {}
        entry = next((item for item in profile.get("trigger_library", []) if item.get("name") == name), None)
        if not entry:
            raise ValueError("Trigger ist nicht in der Bibliothek.")
        ctx.log(f"Input-Feature-Training für Trigger '{name}' startet (kein Timeout) …")
        from .triggers import semantic_recipe, merge_library_entries, train_recipe_from_examples
        original_entry = dumps(entry)
        trained_recipe = train_recipe_from_examples(self.db, {**entry, "recipe": semantic_recipe(name, entry.get("recipe") or {}, entry.get("descriptors"))},
                                                       random.SystemRandom().randint(1, 2_147_483_647), config=self.config)
        ctx.check()
        profile = get_profile(self.db, creator_id) or {}
        entry = next((item for item in profile.get("trigger_library", []) if item.get("name") == name), None)
        if entry is None or dumps(entry) != original_entry:
            raise ValueError("Trigger wurde während des Trainings verändert. Training mit dem aktuellen Bibliothekseintrag erneut starten.")
        entry["recipe"] = trained_recipe
        profile["trigger_library"] = merge_library_entries(profile.get("trigger_library") or [])
        self.db.execute("UPDATE profiles SET data=?,updated=? WHERE creator_id=?", (dumps(profile), time.time(), creator_id))
        training = entry["recipe"].get("training") or {}
        ctx.log(f"Input-Training fertig: {training.get('examples', 0)} Beispiele, Abstand {training.get('score', '–')}")

    def rebuild_trigger(self, creator_id: int, name: str) -> dict:
        """Queue local trigger calibration instead of holding a browser request open."""
        profile = get_profile(self.db, creator_id) or {}
        if not any(item.get("name") == name for item in profile.get("trigger_library", [])):
            raise ValueError("Trigger ist nicht in der Bibliothek.")
        creator = self.db.one("SELECT name FROM creators WHERE id=?", (creator_id,)) or {"name": str(creator_id)}
        return {"job": self.jobs.submit("trigger_train", f"Trigger-Training: {creator['name']} · {name}", {"creator_id": creator_id, "name": name})}

    def generator_options(self) -> dict:
        creators = []
        for creator in self.creators():
            voice = f"own:{creator['slug']}-ref"
            row = self.db.one("SELECT consent FROM voices WHERE slug=?", (f"{creator['slug']}-ref",))
            faces = sorted(p.name for p in self.config.characters.glob(f"{creator['slug']}_face_*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            creators.append({"id": creator["id"], "name": creator["name"], "voice": voice if row and row["consent"] else None,
                             "faces": faces, "vision_frames": (get_profile(self.db, creator["id"]) or {}).get("visual_triggers", {}).get("frames", 0)})
        return {"creators": creators, "vision": {"model": self.config.get("vision", "model"), "frames_per_video": int(self.config.get("vision", "frames_per_video", 12))}}
