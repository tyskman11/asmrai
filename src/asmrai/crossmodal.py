"""Bild/Ton-Abgleich der Trigger-Erkennung.

Der Ton liefert Klangfamilie und Material (Resonanz, Abklingzeit, Rate), das Vision-Modell liefert die sichtbare Handlung.
Beides misst unabhaengig. Dieses Modul legt sie pro Ereignis uebereinander:

* ``event_kinds``  - welche Trigger-Arten zeigen die Keyframes in der Naehe eines Audio-Segments?
* ``fuse_cluster`` - Abstimmung ueber alle Ereignisse eines Klangclusters: Uebereinstimmung, Widerspruch oder Korrektur.

Regeln: Handlungen, die der Ton allein nicht unterscheiden kann (Ohr lecken/essen, Mundgeraeusche), kommen aus dem Bild.
Mehrdeutige Tonklassen (Textur, Atem) folgen dem Bild, wenn genug Frames uebereinstimmen. Klare Ton-Befunde (z. B. Tapping mit
scharfen Anschlaegen) werden bei Widerspruch nicht ueberstimmt, sondern als Widerspruch markiert, damit man sie pruefen kann.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .config import Config
from .db import Database

# Vision-Trigger -> Klangfamilie der Synthese. Nicht abbildbare Handlungen (gaming, unboxing ...) bleiben ausgespart.
VISION_TO_KIND = {
    "tapping": "tapping", "brushing": "brushing", "mic_brushing": "brushing", "scratching": "scratching",
    "ear_licking": "ear_licking", "ear_eating": "ear_eating", "mouth_sounds": "mouth_sounds",
    "crinkling": "crinkle", "whispering_to_camera": "whispering",
}
AUDIO_BLIND = {"ear_licking", "ear_eating", "mouth_sounds"}      # allein aus dem Ton nicht sicher unterscheidbar
AMBIGUOUS_AUDIO = {"texture", "breath"}                           # grobe Tonklassen ohne klare Signatur
MIN_COVERED, MIN_SHARE = 2, 0.5


def load_frames(config: Config, db: Database, video_id: int) -> list[dict]:
    """Keyframe-Labels eines Videos; vom Nutzer bestaetigte Labels ersetzen die automatischen."""
    frames: dict[int, dict] = {}
    file: Path = config.work / str(video_id) / "vision.json"
    if file.exists():
        try:
            for frame in json.loads(file.read_text(encoding="utf-8")).get("frames", []): frames[int(frame["frame_index"])] = frame
        except (ValueError, KeyError, TypeError): pass
    for row in db.query("SELECT frame_index,frame_time,labels FROM vision_labels WHERE video_id=? AND approved=1", (video_id,)):
        try: labels = json.loads(row["labels"])
        except ValueError: continue
        frames[int(row["frame_index"])] = {"frame_index": int(row["frame_index"]), "t": float(row["frame_time"]), "triggers": list(labels.get("triggers") or [])}
    return sorted(frames.values(), key=lambda f: f["t"])


def event_kinds(frames: list[dict], start: float, end: float, tolerance: float | None = None) -> list[str]:
    """Klangfamilien der Keyframes, die zum Segment gehoeren (Segment +- ``tolerance``, sonst halber Frame-Abstand)."""
    if not frames: return []
    times = [float(f["t"]) for f in frames]
    gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
    half = tolerance if tolerance is not None else (gaps[len(gaps) // 2] if gaps else 10.0) / 2
    kinds: list[str] = []
    for frame in frames:
        if start - half <= float(frame["t"]) <= end + half:
            kinds += [VISION_TO_KIND[t] for t in frame.get("triggers", []) if t in VISION_TO_KIND]
    return kinds


def example_members(config: Config, db: Database, examples: list[dict]) -> list[dict]:
    """Bildbefund der Originalbeispiele eines Clusters (Frames exakt an den Beispielen, Toleranz 1 s)."""
    cache: dict[int, list[dict]] = {}; members = []
    for example in examples:
        try: video_id, start, end = int(example["video_id"]), float(example["start"]), float(example["end"])
        except (KeyError, TypeError, ValueError): continue
        frames = cache.setdefault(video_id, load_frames(config, db, video_id))
        near = [f for f in frames if start - 1.0 <= float(f["t"]) <= end + 1.0]
        members.append({"vision_frames": len(near), "vision_kinds": sorted(set(event_kinds(near, start, end, 1.0)))})
    return members


def fuse_cluster(audio_label: str, audio_kind: str, audio_name: str, members: list[dict], override: bool = False) -> dict:
    """-> {"kind", "name", "evidence"}; kind/name sind None, wenn der Ton-Befund bleibt."""
    covered = [m for m in members if m.get("vision_frames")]
    evidence = {"audio": audio_kind, "status": "audio_only", "covered": len(covered), "vision": {}}
    if len(covered) < MIN_COVERED: return {"kind": None, "name": None, "evidence": evidence}
    votes = Counter(kind for m in covered for kind in set(m.get("vision_kinds", [])))
    evidence["vision"] = {k: round(n / len(covered), 2) for k, n in votes.most_common(4)}
    if not votes:
        evidence["status"] = "vision_none"; return {"kind": None, "name": None, "evidence": evidence}
    top, count = votes.most_common(1)[0]
    if count / len(covered) < MIN_SHARE:
        evidence["status"] = "undecided"; return {"kind": None, "name": None, "evidence": evidence}
    if top == audio_kind:
        evidence["status"] = "agree"; return {"kind": None, "name": None, "evidence": evidence}
    if override and (top in AUDIO_BLIND or audio_label in AMBIGUOUS_AUDIO):
        evidence.update(status="corrected_by_vision", corrected_from=audio_name)
        return {"kind": top, "name": top, "evidence": evidence}
    evidence["status"] = "conflict"; return {"kind": None, "name": None, "evidence": evidence}
