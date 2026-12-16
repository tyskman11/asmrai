"""Trigger-Erkennung aus markierten Beispielen: mehrere Trigger gleichzeitig, getrennt je Ohr.

Der Nutzer markiert kurze Stellen ("hier ist ear_licking, linkes Ohr"). Fuer jeden Trigger-Namen lernt ein eigener,
unabhaengiger Klassifikator (ja/nein) die Klangmerkmale dieser Stellen. Darum koennen in einem Zeitfenster mehrere
Trigger zugleich gefunden werden (z. B. Lecken + Kratzen), und beim 3Dio werden linker und rechter Kanal einzeln
bewertet. Die Qualitaet haengt von den Beispielen ab: je Trigger moeglichst 5 oder mehr Stellen, auch aus Mischungen.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import media
from .config import Config
from .db import Database

LABELS = ("ear_licking", "ear_eating", "mouth_sounds", "tapping", "scratching", "brushing", "crinkle", "squishy", "breath", "whispering")
EARS = ("both", "left", "right")
SR, WINDOW, HOP = 22050, 2.0, 1.0
MIN_WINDOWS = 4                     # Mindestzahl markierter Fenster, ehe ein Trigger gelernt wird
NEGATIVE_UNMARKED = 400


def window_features(mono: np.ndarray, sr: int = SR) -> np.ndarray:
    """Je 2-s-Fenster (Schritt 1 s): Mittel, Streuung und Zeitaenderung des Mel-Spektrums (+ Pegel)."""
    import librosa
    step, size = int(HOP * sr), int(WINDOW * sr)
    if len(mono) < size: return np.zeros((0, 121), dtype=np.float32)
    mel = librosa.feature.melspectrogram(y=mono.astype(np.float32), sr=sr, n_fft=1024, hop_length=512, n_mels=40, fmax=sr / 2)
    logmel = librosa.power_to_db(mel, ref=1.0, top_db=None).astype(np.float32)          # (40, Frames)
    per_second = sr / 512.0; rows = []
    for k in range((len(mono) - size) // step + 1):
        a, b = int(k * HOP * per_second), int((k * HOP + WINDOW) * per_second)
        part = logmel[:, a:max(b, a + 2)]
        rms = float(np.sqrt(np.mean(mono[k * step:k * step + size] ** 2)))
        rows.append(np.concatenate([part.mean(axis=1), part.std(axis=1), np.abs(np.diff(part, axis=1)).mean(axis=1), [20 * np.log10(rms + 1e-6)]]))
    return np.asarray(rows, dtype=np.float32)


def video_features(config: Config, db: Database, video: dict, ctx=None) -> tuple[np.ndarray, np.ndarray]:
    """(links, rechts) Fenstermerkmale eines Videos; zwischengespeichert in work/<id>/windows.npz."""
    cache = config.work / str(video["id"]) / "windows.npz"
    if cache.exists():
        data = np.load(cache); return data["left"], data["right"]
    left, right, carry = [], [], np.zeros((0, 2), dtype=np.float32)
    chunk_len, step = int(60 * SR), int(HOP * SR)
    for chunk in media.stream_audio(config, Path(video["path"]), SR, 60.0):
        if ctx: ctx.check()
        data = np.concatenate([carry, chunk]) if len(carry) else chunk
        windows = max(0, (len(data) - int(WINDOW * SR)) // step + 1)
        if not windows: carry = data; continue
        used = (windows - 1) * step + int(WINDOW * SR)
        left.append(window_features(data[:used, 0])); right.append(window_features(data[:used, 1]))
        carry = data[windows * step:]                 # Rest (Ueberlappung) kommt ins naechste Stueck
    empty = np.zeros((0, 121), dtype=np.float32)
    result = (np.concatenate(left) if left else empty, np.concatenate(right) if right else empty)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name("windows.tmp.npz"); np.savez_compressed(tmp, left=result[0], right=result[1]); tmp.replace(cache)
    return result


def marked_windows(marks: list[dict], n: int, ear: str) -> dict[str, set[int]]:
    """Fensterindizes je Trigger fuer ein Ohr; ein Fenster zaehlt, wenn seine Mitte in der Markierung liegt."""
    found: dict[str, set[int]] = {}
    for mark in marks:
        if mark["ear"] not in ("both", ear): continue
        first = max(0, int(np.ceil((mark["start"] - WINDOW / 2) / HOP))); last = min(n - 1, int(np.floor((mark["end"] - WINDOW / 2) / HOP)))
        if last < first and n: first = last = min(n - 1, max(0, int(round((mark["start"] + mark["end"] - WINDOW) / 2 / HOP))))   # kurze Markierung
        found.setdefault(mark["label"], set()).update(range(first, last + 1))
    return found


def train(samples: list[tuple[np.ndarray, dict[str, set[int]]]], seed: int = 1) -> dict:
    """samples = [(Merkmale eines Ohrs, {Trigger: Fensterindizes})] -> {Trigger: (Skalierung, Modell)}."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    if not samples: return {}
    every = np.concatenate([x for x, _ in samples]); offsets = np.cumsum([0] + [len(x) for x, _ in samples])
    positives: dict[str, set[int]] = {}; marked: set[int] = set()
    for i, (_, found) in enumerate(samples):
        for label, indices in found.items():
            positives.setdefault(label, set()).update(int(offsets[i]) + j for j in indices); marked.update(int(offsets[i]) + j for j in indices)
    unmarked = np.asarray(sorted(set(range(len(every))) - marked), dtype=int)
    if len(unmarked) > NEGATIVE_UNMARKED: unmarked = rng.choice(unmarked, NEGATIVE_UNMARKED, replace=False)
    mean, std = every.mean(axis=0), every.std(axis=0) + 1e-6
    models = {}
    for label, pos in positives.items():
        if len(pos) < MIN_WINDOWS: continue
        neg = sorted((marked - pos) | {int(i) for i in unmarked})      # Stellen anderer Trigger ohne diesen + unmarkierte Fenster
        if len(neg) < MIN_WINDOWS: continue
        pos_list = sorted(pos)
        matrix = (every[pos_list + neg] - mean) / std; target = [1] * len(pos_list) + [0] * len(neg)
        models[label] = (mean, std, LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000).fit(matrix, target))
    return models


def predict(features: np.ndarray, models: dict, threshold: float) -> dict[str, np.ndarray]:
    if not len(features): return {}
    out = {}
    for label, (mean, std, model) in models.items():
        out[label] = model.predict_proba((features - mean) / std)[:, 1]
    return {label: probability for label, probability in out.items() if probability.max() >= threshold}


def to_events(probability: np.ndarray, threshold: float, min_windows: int = 2) -> list[tuple[float, float, float]]:
    """Aufeinanderfolgende Treffer -> (start_s, end_s, mittlere Sicherheit)."""
    events, k = [], 0
    hits = probability >= threshold
    while k < len(hits):
        if not hits[k]: k += 1; continue
        j = k
        while j + 1 < len(hits) and hits[j + 1]: j += 1
        if j - k + 1 >= min_windows: events.append((k * HOP, j * HOP + WINDOW, float(probability[k:j + 1].mean())))
        k = j + 1
    return events


def run(config: Config, db: Database, creator_id: int, ctx=None) -> dict:
    """Aus allen Markierungen lernen und die Videos des Creators durchsuchen."""
    marks = db.query("SELECT * FROM trigger_marks ORDER BY video_id,start")
    if not marks: raise ValueError("Noch keine Beispiele markiert. Bitte im Video Stellen markieren (je Trigger mindestens 5).")
    marked_ids = sorted({m["video_id"] for m in marks})
    samples = []
    for index, video_id in enumerate(marked_ids):
        video = db.one("SELECT * FROM videos WHERE id=?", (video_id,))
        if not video: continue
        if ctx: ctx.check(); ctx.log(f"Lerne aus Beispielen: Video {index + 1}/{len(marked_ids)}")
        left, right = video_features(config, db, video, ctx)
        own = [m for m in marks if m["video_id"] == video_id]
        samples += [(left, marked_windows(own, len(left), "left")), (right, marked_windows(own, len(right), "right"))]
    models = train(samples)
    if not models: raise ValueError(f"Zu wenige Beispiele: je Trigger mindestens {MIN_WINDOWS} Sekunden markieren, dazu auch andere Trigger oder unmarkierte Stellen.")
    if ctx: ctx.log("Gelernte Trigger: " + ", ".join(sorted(models)))
    threshold = float(config.get("detect", "threshold", 0.5))
    videos = db.query("SELECT * FROM videos WHERE creator_id=? ORDER BY id", (creator_id,))
    totals: dict[str, float] = {}; mixed = 0.0
    for index, video in enumerate(videos):
        if ctx: ctx.check(); ctx.progress(index / max(len(videos), 1)); ctx.log(f"Durchsuche {index + 1}/{len(videos)}: {video['title'][:60]}")
        try: features = video_features(config, db, video, ctx)
        except Exception as error:  # noqa: BLE001 - ein defektes Video darf den Lauf nicht beenden
            if ctx: ctx.log(f"uebersprungen: {error}")
            continue
        rows, active = [], {}
        for ear, x in zip(("left", "right"), features):
            for label, probability in predict(x, models, threshold).items():
                for start, end, score in to_events(probability, threshold):
                    rows.append((video["id"], start, end, label, ear, round(score, 3), time.time()))
                    totals[label] = totals.get(label, 0.0) + (end - start) / 2            # je Ohr -> halbe Dauer
                    for second in range(int(start), int(end)): active.setdefault(second, set()).add(label)
        mixed += sum(1 for names in active.values() if len(names) > 1)
        db.execute("DELETE FROM trigger_detections WHERE video_id=?", (video["id"],))
        db.many("INSERT INTO trigger_detections(video_id,start,end,label,ear,score,created) VALUES(?,?,?,?,?,?,?)", rows)
    return {"labels": sorted(models), "minutes": {k: round(v / 60, 1) for k, v in sorted(totals.items())}, "mixed_minutes": round(mixed / 60, 1)}


def library(db: Database, creator_id: int) -> list[dict]:
    """Trigger-Bibliothek aus den Erkennungen; Klangwerte aus den ueberlappenden vermessenen Segmenten."""
    import json
    from .triggers import STAT_KEYS, material_for, semantic_recipe
    rows = db.query("SELECT d.video_id,d.start,d.end,d.label,d.score FROM trigger_detections d JOIN videos v ON v.id=d.video_id WHERE v.creator_id=?", (creator_id,))
    if not rows: return []
    measured: dict[int, list] = {}
    for event in db.query("SELECT t.video_id,t.start,t.end,t.desc FROM trigger_events t JOIN videos v ON v.id=t.video_id WHERE v.creator_id=?", (creator_id,)):
        measured.setdefault(event["video_id"], []).append((event["start"], event["end"], json.loads(event["desc"])))
    total = sum(r["end"] - r["start"] for r in rows) or 1.0; entries = []
    for label in sorted({r["label"] for r in rows}):
        mine = [r for r in rows if r["label"] == label]
        descs = [d for r in mine for a, b, d in measured.get(r["video_id"], []) if a < r["end"] and b > r["start"]]
        stats = {key: float(np.mean([d[key] for d in descs if key in d])) if any(key in d for d in descs) else 0.0 for key in STAT_KEYS}
        material = material_for(stats["resonance_hz"], stats["decay_ms"], stats["centroid"]) if label == "tapping" else None
        recipe = {"kind": label, "material": material, "centroid": round(stats["centroid"] or 2000.0, 1), "onset_rate": round(stats["onset_rate"] or 1.5, 2),
                  "rate_cv": round(min(stats["onset_cv"], 2.0), 2), "decay_ms": round(stats["decay_ms"] or 80.0, 1), "resonance_hz": round(stats["resonance_hz"] or 1000.0, 1),
                  "level_db": round(stats["level_db"] or -30.0, 1), "width": round(stats["width"], 2)}
        best = sorted(mine, key=lambda r: -r["score"])[:5]
        duration = [r["end"] - r["start"] for r in mine]
        entries.append({"name": label, "kind": label, "label": label, "share": round(sum(duration) / total, 4), "segments": len(mine),
                        "duration": {"mean": round(float(np.mean(duration)), 2), "median": round(float(np.median(duration)), 2)},
                        "descriptors": {k: round(v, 3) for k, v in stats.items()}, "evidence": {"status": "marked"},
                        "recipe": semantic_recipe(label, recipe), "examples": [{"video_id": r["video_id"], "start": r["start"], "end": min(r["end"], r["start"] + 8)} for r in best]})
    return sorted(entries, key=lambda e: -e["share"])
