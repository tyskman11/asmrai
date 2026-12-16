"""Visuelle Trigger-Analyse: ein lokales Vision-Modell (llama.cpp, GGUF + mmproj) beschriftet Keyframes mit Triggern, Requisiten und Kamera.

Es wird nur gelabelt, *was zu sehen ist* (Handlung, Objekte, Einstellung, Licht). Die Person selbst wird nicht
identifiziert oder beschrieben; aus dem Katalog entstehen allgemeine Bild-Prompts fuer eine eigene Figur.
"""
from __future__ import annotations

import base64
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import media
from .config import Config

TRIGGERS = ["tapping", "brushing", "mic_brushing", "scratching", "ear_massage", "ear_cleaning", "ear_licking", "ear_eating",
            "mouth_sounds", "cupping", "eating", "whispering_to_camera", "crinkling", "hair_play", "makeup_roleplay", "unboxing",
            "hand_movements", "gaming", "none"]
FRAMING = ["close_up", "medium", "wide"]
LIGHTING = ["dark", "dim", "warm", "bright", "colorful"]

PROMPT = ("You label one frame of an ASMR video for a style catalog. Do NOT identify the person and do NOT describe their face or body. "
          "Only label an action when it is visually supported by this frame. Do not guess audio from a still image. "
          "Use mouth_sounds only when the mouth is visibly close to a microphone or mouth-sound prop; use ear_licking or ear_eating only "
          "when an ear-shaped binaural microphone is visibly being licked or eaten near. Answer with JSON only, exactly this shape: "
          '{"triggers": [zero to three items from ' + json.dumps(TRIGGERS) + '], "props": [up to four short object nouns], '
          '"framing": one of ' + json.dumps(FRAMING) + ', "lighting": one of ' + json.dumps(LIGHTING) + ', "setting": "two to five words"}')

PHRASES = {
    "tapping": "hands tapping rhythmically on {prop}", "brushing": "a soft brush slowly sweeping across {prop}",
    "mic_brushing": "a fluffy brush gently stroking a microphone", "scratching": "fingernails lightly scratching {prop}",
    "ear_massage": "hands softly massaging near a binaural microphone", "ear_cleaning": "a small soft tool gently moving near a binaural microphone",
    "ear_licking": "an original character gently performing ear licking near an ear-shaped binaural microphone",
    "ear_eating": "an original character carefully performing an ear eating ASMR roleplay near an ear-shaped binaural microphone",
    "mouth_sounds": "an original character making subtle mouth sounds close to a microphone",
    "cupping": "cupped hands moving close to a binaural microphone", "eating": "a calm person quietly eating with {prop}",
    "whispering_to_camera": "a calm person whispering softly toward the camera", "crinkling": "hands slowly crinkling {prop}",
    "hair_play": "fingers gently combing through long hair", "makeup_roleplay": "a calm makeup roleplay with soft brushes and {prop}",
    "unboxing": "hands slowly unboxing {prop}", "hand_movements": "slow, gentle hand movements near the camera", "gaming": "a cozy gaming setup"}
FOR_KIND = {"tapping": ["tapping"], "brushing": ["brushing", "mic_brushing"], "scratching": ["scratching"],
            "breath": ["whispering_to_camera", "mouth_sounds", "hand_movements"], "mouth_sounds": ["mouth_sounds"],
            "ear_licking": ["ear_licking"], "ear_eating": ["ear_eating"], "crinkle": ["crinkling", "unboxing"],
            "speech": ["whispering_to_camera"], "texture": ["hand_movements", "ear_massage", "cupping", "ear_cleaning"]}


def _api_key(config: Config) -> str:
    """Bearer-Schluessel des Vision-Dienstes: VISION_API_KEY oder Schluesseldatei (nie loggen)."""
    key = os.environ.get("VISION_API_KEY", "").strip()
    if key: return key
    file = config.path("vision", "api_key_file", "../Vision/runtime/api-key.txt")
    try: return file.read_text(encoding="utf-8").strip()
    except OSError: return ""


def _base(config: Config) -> str:
    return (config.get("vision", "base_url") or config.get("llm", "base_url")).rstrip("/")


def _json_from_answer(text: str) -> dict:
    """Modellantwort -> JSON-Objekt; toleriert Codezaeune und Text um das Objekt."""
    text = str(text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start: raise ValueError("Antwort enthaelt kein JSON")
    return json.loads(text[start:end + 1])


def _post(config: Config, model: str, image: bytes) -> dict:
    """Ein Keyframe -> Labels. ``vision.mode: analyze`` (Standard) nutzt die asynchrone Vision-API mit Schluessel,
    ``openai`` einen direkt erreichbaren llama.cpp-Server."""
    if config.get("vision", "mode", "analyze") == "openai": return _post_openai(config, model, image)
    base, key = _base(config), _api_key(config)
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    body = json.dumps({"image": base64.b64encode(image).decode(), "prompt": PROMPT}).encode()
    # Auf der CPU dauert ein Bild Minuten: kein Zeitlimit. Nur ein Fehler des Dienstes beendet das Warten
    # (``vision.timeout_seconds`` > 0 setzt auf Wunsch wieder eine Grenze). Die kurzen 30-s-Grenzen gelten nur den einzelnen HTTP-Anfragen.
    limit = float(config.get("vision", "timeout_seconds", 0) or 0); deadline = time.monotonic() + limit if limit > 0 else None
    expired = lambda: deadline is not None and time.monotonic() > deadline
    while True:
        try:
            with urlopen(Request(base + "/api/analyze", data=body, headers=headers), timeout=30) as response:
                job = json.loads(response.read()); break
        except HTTPError as error:
            if error.code != 429 or expired(): raise     # 429: der Dienst bearbeitet gerade ein anderes Bild
            time.sleep(2)
    while not expired():
        request = Request(base + job["result_url"], headers={"Authorization": "Bearer " + key})
        with urlopen(request, timeout=30) as response: result = json.loads(response.read())
        if result.get("state") == "done": return _json_from_answer(result.get("answer"))
        if result.get("state") == "error": raise RuntimeError(result.get("error") or "Vision-Dienst meldet einen Fehler")
        time.sleep(1.5)
    raise TimeoutError(f"Vision-Antwort nach {limit:.0f} s nicht eingetroffen")


def _post_openai(config: Config, model: str, image: bytes) -> dict:
    data_url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    body = json.dumps({"model": model, "stream": False, "temperature": 0.1, "response_format": {"type": "json_object"},
                       "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "image_url", "image_url": {"url": data_url}}]}]}).encode()
    request = Request(_base(config) + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    limit = float(config.get("vision", "timeout_seconds", 0) or 0)
    with urlopen(request, timeout=limit if limit > 0 else None) as response:
        return _json_from_answer(json.loads(response.read())["choices"][0]["message"]["content"])


def require_service(config: Config) -> str:
    """Fail one job clearly when the local VLM is unavailable or not authorised."""
    base = _base(config)
    try:
        if config.get("vision", "mode", "analyze") == "openai":
            with urlopen(Request(base + "/health", headers={"Accept": "application/json"}), timeout=5) as response:
                if not 200 <= response.status < 300: raise RuntimeError(f"HTTP {response.status}")
        else:
            key = _api_key(config)
            if not key: raise RuntimeError("kein API-Schluessel (VISION_API_KEY oder vision.api_key_file)")
            with urlopen(Request(base + "/api/status", headers={"Authorization": "Bearer " + key}), timeout=5) as response:
                status = json.loads(response.read())
            if not status.get("ready"): raise RuntimeError(f"Modell noch nicht bereit: {status.get('status') or status}")
    except Exception as error:  # noqa: BLE001 - surface the actionable connection reason
        raise RuntimeError(f"Vision-Dienst ist auf {base} nicht bereit ({error}).") from error
    return base


def clean_label(raw: dict) -> dict:
    """Begrenzt Modellausgaben auf das kontrollierte Vokabular."""
    triggers = [t for t in raw.get("triggers", []) if isinstance(t, str) and t in TRIGGERS and t != "none"][:3]
    props = [p.strip().lower()[:30] for p in raw.get("props", []) if isinstance(p, str) and p.strip()][:4]
    framing = raw.get("framing") if raw.get("framing") in FRAMING else None
    lighting = raw.get("lighting") if raw.get("lighting") in LIGHTING else None
    setting = str(raw.get("setting", "")).strip().lower()[:40]
    return {"triggers": triggers, "props": props, "framing": framing, "lighting": lighting, "setting": setting}


def analyze_video(config: Config, path: Path, duration: float, work: Path, model: str, frames: int | None = None, ctx=None) -> dict:
    frames = frames or int(config.get("vision", "frames_per_video", 12))
    labels, failures = [], 0
    for k in range(frames):
        if ctx: ctx.check(); ctx.progress(k / frames)
        image = work / "vision" / f"{k}.jpg"
        if not media.extract_frame(config, path, duration * (k + 0.5) / frames, image, width=512): continue
        try: labels.append({"frame_index": k, "t": round(duration * (k + 0.5) / frames, 1), **clean_label(_post(config, model, image.read_bytes()))})
        except Exception as error:  # noqa: BLE001 - einzelne Frames duerfen scheitern
            failures += 1
            if failures >= 3 and not labels: raise RuntimeError(f"Vision-Modell '{model}' liefert keine Antworten: {error}") from error
    return {"model": model, "frames": labels}


EXAMPLE_INDEX_BASE = 1000      # frame_index = Basis + Sekunde: kollidiert nie mit den gleichmaessigen Frames 0..n


def example_points(library: list[dict]) -> list[tuple[int, float]]:
    """Beispiele der Triggerbibliothek -> (video_id, Mittelpunkt in s), eindeutig und stabil sortiert."""
    points: dict[tuple[int, int], tuple[int, float]] = {}
    for entry in library:
        for example in entry.get("examples") or []:
            try: video_id, mid = int(example["video_id"]), (float(example["start"]) + float(example["end"])) / 2
            except (KeyError, TypeError, ValueError): continue
            points.setdefault((video_id, int(round(mid))), (video_id, round(mid, 1)))
    return sorted(points.values())


def analyze_examples(config: Config, db, creator_id: int, model: str, ctx=None) -> dict:
    """Bildabgleich nur an den Beispielen der Triggerbibliothek statt gleichmaessig ueber alle Videos.

    Ein Keyframe pro Beispiel (Mittelpunkt des Originalausschnitts). Bereits beschriftete Zeitpunkte werden uebersprungen;
    nach jedem Bild wird gespeichert, damit Abbruch und Neustart keinen Fortschritt kosten. Kein Zeitlimit (CPU)."""
    from .profile import get_profile
    library = (get_profile(db, creator_id) or {}).get("trigger_library") or []
    points = example_points(library)
    if not points: raise ValueError("Keine Trigger-Beispiele vorhanden - zuerst Analyse und Profil berechnen.")
    done = failed = streak = 0
    for index, (video_id, t) in enumerate(points):
        if ctx: ctx.check(); ctx.progress(index / len(points))
        video = db.one("SELECT path FROM videos WHERE id=?", (video_id,))
        if not video: continue
        work = config.work / str(video_id); file = work / "vision.json"
        try: data = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
        except ValueError: data = {}
        frames = data.get("frames", [])
        if any(abs(float(f.get("t", -99)) - t) <= 1.0 for f in frames): continue      # schon beschriftet (frueherer Lauf)
        frame_index = EXAMPLE_INDEX_BASE + int(round(t)); image = work / "vision" / f"{frame_index}.jpg"
        if not media.extract_frame(config, Path(video["path"]), t, image, width=int(config.get("vision", "image_width", 336))):
            failed += 1; continue
        try:
            label = {"frame_index": frame_index, "t": t, **clean_label(_post(config, model, image.read_bytes()))}
        except Exception as error:  # noqa: BLE001 - einzelne Frames duerfen scheitern, ein toter Dienst nicht
            failed += 1; streak += 1
            if ctx: ctx.log(f"Bild {index + 1}/{len(points)} fehlgeschlagen: {error}")
            if streak >= 5: raise RuntimeError(f"Vision-Dienst antwortet nicht mehr ({error})") from error
            continue
        streak = 0; frames = [f for f in frames if int(f.get("frame_index", -1)) != frame_index] + [label]
        work.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp"); tmp.write_text(json.dumps({"model": model, "frames": sorted(frames, key=lambda f: float(f.get("t", 0)))}, ensure_ascii=False), encoding="utf-8"); tmp.replace(file)
        done += 1
        if ctx: ctx.log(f"Bild {index + 1}/{len(points)}: Video {video_id} bei {t:.0f} s -> {', '.join(label['triggers']) or 'keine Handlung'}")
    return {"points": len(points), "labelled": done, "failed": failed}


def aggregate(videos: list[dict]) -> dict:
    """Katalog ueber alle Frames aller Videos eines Creators (relative Haeufigkeiten)."""
    frames = [f for v in videos for f in v.get("frames", [])]
    if not frames: return {}
    def share(counter: Counter, top: int = 10) -> dict:
        total = sum(counter.values()) or 1
        return {k: round(n / total, 3) for k, n in counter.most_common(top)}
    return {"frames": len(frames), "videos": len(videos),
            "triggers": share(Counter(t for f in frames for t in f["triggers"]), 12), "props": share(Counter(p for f in frames for p in f["props"]), 15),
            "framing": share(Counter(f["framing"] for f in frames if f["framing"])), "lighting": share(Counter(f["lighting"] for f in frames if f["lighting"])),
            "settings": share(Counter(f["setting"] for f in frames if f["setting"]), 6)}


def build_prompt(kind: str, catalog: dict | None, rng: random.Random, theme: str = "", subject: str = "") -> str:
    """Bild-Prompt fuer eine eigene Figur aus dem Katalog - ohne Personenbeschreibung des Creators."""
    catalog = catalog or {}
    wanted = FOR_KIND.get(kind, ["hand_movements"]); seen = catalog.get("triggers", {})
    options = [t for t in wanted if t in seen] or wanted
    trigger = rng.choices(options, weights=[seen.get(t, 0.05) for t in options])[0]
    props = list(catalog.get("props", {})) or ["a wooden surface"]
    pick = lambda table, default: rng.choices(list(table), weights=list(table.values()))[0] if table else default
    framing = {"close_up": "extreme close-up", "medium": "medium shot", "wide": "wide shot"}[pick(catalog.get("framing", {}), "close_up")]
    lighting = {"dark": "dark moody", "dim": "dim", "warm": "warm soft", "bright": "bright soft", "colorful": "soft colorful"}[pick(catalog.get("lighting", {}), "warm")]
    phrase = PHRASES[trigger].format(prop=rng.choice(props))
    scene = theme.strip() or pick(catalog.get("settings", {}), "cozy room")
    return (f"{framing}, {phrase}, {scene}, {lighting} lighting, {subject.strip() or 'an original calm character'}, shallow depth of field, "
            "continuous natural hand and object motion, the ASMR action visibly progresses over time, relaxing ASMR atmosphere, stable camera, no still pose")
