"""Trigger-Erkennung: aus den groben Klassen (Tapping, Brushing, Atem, Textur) werden einzelne, nachbaubare Trigger.

1. Stufe ``triggers`` der Video-Analyse: fuer jedes Nicht-Sprach-Segment werden Klang-Merkmale gemessen (Resonanzfrequenz, Abklingzeit,
   Schlagrate und -regelmaessigkeit, Helligkeit, Rauheit, MFCC, Pegel, Stereo-Bewegung).
2. Beim Profil-Bau werden die Segmente je Klasse geclustert (KMeans, Anzahl per Silhouette) und regelbasiert benannt
   (z. B. tapping_wood, tapping_nails_fast, brushing_soft, scratching, crinkle, breath).
3. Jeder Trigger der Bibliothek hat ein *Rezept* (Art, Material, Helligkeit, Rate, Regelmaessigkeit, Abklingzeit, Pegel), mit dem die
   Klangsynthese ihn nachbaut; ``demo_wav`` erzeugt eine Hoerprobe.
"""
from __future__ import annotations

import io
import json
import logging
import math
import time
import re
from pathlib import Path

import numpy as np

from . import media
from .config import Config
from .db import Database, dumps

log = logging.getLogger("asmrai.analysis")
ANALYZED_LABELS = ("tapping", "brushing", "breath", "texture")
MAX_SEGMENTS, MAX_SECONDS, MIN_SECONDS = 400, 6.0, 1.0
N_MFCC = 12
REFINE_STEPS = 16
STAT_KEYS = ("centroid", "rolloff", "resonance_hz", "flatness", "zcr", "onset_rate", "onset_cv", "decay_ms", "level_db", "width", "pan_motion")


# ------------------------------------------------------------------------------------------------ Merkmale
def descriptors(y: np.ndarray, sr: int) -> dict | None:
    """Klang-Merkmale eines Mono-Ausschnitts (>= 0,4 s)."""
    import librosa
    from scipy.ndimage import uniform_filter1d
    if len(y) < sr * 0.4 or not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-5: return None
    hop, n_fft = 256, 1024
    spec = np.abs(librosa.stft(y.astype(np.float32), n_fft=n_fft, hop_length=hop)); freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    db_spec = librosa.amplitude_to_db(spec); frames = spec.shape[1]
    mean = spec.mean(axis=1) + 1e-12
    centroid = float((freqs * mean).sum() / mean.sum()); rolloff = float(freqs[min(np.searchsorted(np.cumsum(mean) / mean.sum(), 0.85), len(freqs) - 1)])
    flatness = float(librosa.feature.spectral_flatness(S=spec).mean()); zcr = float(librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop).mean())
    mfcc = librosa.feature.mfcc(y=y.astype(np.float32), sr=sr, n_mfcc=N_MFCC + 1, n_fft=n_fft, hop_length=hop).mean(axis=1)[1:]
    # Schlaege: normierte Onset-Huellkurve, strenge Spitzenwahl mit Mindestabstand 60 ms (Rauschen/Brummen liefert sonst Scheinschlaege)
    env = librosa.onset.onset_strength(S=db_spec, sr=sr, hop_length=hop); env = env / (np.percentile(env, 95) + 1e-9)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, delta=0.35, pre_max=3, post_max=3, pre_avg=12, post_avg=12, wait=max(1, int(0.06 * sr / hop)))
    seconds = len(y) / sr; times = onsets * hop / sr; intervals = np.diff(times)
    cv = float(np.std(intervals) / np.mean(intervals)) if len(intervals) >= 3 and np.mean(intervals) > 0 else 1.5      # wenige/keine Schlaege: unregelmaessig
    # Resonanz des angeschlagenen Objekts: Spektrum an den Schlaegen minus Hintergrund (Brummen/Raumklang), erst ab 300 Hz
    background = np.median(db_spec, axis=1)
    strike = (db_spec[:, np.clip(onsets + 2, 0, frames - 1)].mean(axis=1) if len(onsets) >= 2 else db_spec.mean(axis=1)) - background
    strike = uniform_filter1d(strike, 5); high = freqs > 300; resonance = float(freqs[high][int(np.argmax(strike[high]))])
    # Abklingzeit: Zeit, bis die Huellkurve nach dem Schlag um 10 dB (mindestens die Haelfte zum Rauschboden) gefallen ist
    # Millisecond energy resolves dry contacts shorter than one STFT frame.
    from scipy.signal import butter, sosfilt
    filtered = sosfilt(butter(2, 150, btype="highpass", fs=sr, output="sos"), y)
    # Running sums can undershoot zero by roundoff after sparse impulses.
    energy = np.maximum(uniform_filter1d(filtered ** 2, max(1, int(sr * 0.005))), 0.0)
    decays = []
    for frame in onsets[:80]:
        start = max(0, frame * hop - n_fft)
        stop = min(len(energy), frame * hop + n_fft)
        peak_at = start + int(np.argmax(energy[start:stop]))
        window = energy[peak_at:min(len(energy), peak_at + int(sr * 0.25))]
        floor, peak = float(np.percentile(window, 10)), float(window[0])
        if peak <= 0 or peak < floor * 4: continue
        threshold = max(peak * 0.1, math.sqrt(max(peak * floor, 0.0)))
        below = np.flatnonzero(window <= threshold)
        if len(below): decays.append(float(below[0]) / sr * 1000)
    return {"centroid": round(centroid, 1), "rolloff": round(rolloff, 1), "resonance_hz": round(resonance, 1), "flatness": round(flatness, 4), "zcr": round(zcr, 4),
            "onset_rate": round(len(onsets) / seconds, 3), "onset_cv": round(min(cv, 2.5), 3), "decay_ms": round(float(np.median(decays)), 1) if decays else 200.0,
            "mfcc": [round(float(m), 2) for m in mfcc], "duration": round(seconds, 2)}


def extract_video(config: Config, db: Database, video: dict, ctx=None) -> int:
    """Stufe 'triggers': Merkmale aller Nicht-Sprach-Segmente eines Videos speichern."""
    segments = db.query("SELECT * FROM segments WHERE video_id=? AND label IN (%s) AND end-start>=? ORDER BY start" % ",".join("?" * len(ANALYZED_LABELS)),
                        (video["id"], *ANALYZED_LABELS, MIN_SECONDS))
    if len(segments) > MAX_SEGMENTS: segments = [segments[int(i * len(segments) / MAX_SEGMENTS)] for i in range(MAX_SEGMENTS)]
    db.execute("DELETE FROM trigger_events WHERE video_id=?", (video["id"],))
    if not segments: return 0
    sr = int(config.get("analysis", "analysis_sample_rate", 22050))
    mid = np.concatenate([(chunk[:, 0] + chunk[:, 1]) / 2 for chunk in media.stream_audio(config, Path(video["path"]), sr, 120.0)])
    feat_file = config.work / str(video["id"]) / "features.npy"; feat = np.load(feat_file) if feat_file.exists() else None
    block = float(config.get("analysis", "block_seconds", 0.5)); rows = []
    from . import crossmodal
    frames = crossmodal.load_frames(config, db, video["id"])      # Bild-Labels fuer den Bild/Ton-Abgleich (leer ohne Vision-Stufe)
    for index, seg in enumerate(segments):
        if ctx and index % 25 == 0: ctx.check()
        a, b = int(seg["start"] * sr), int(min(seg["end"], seg["start"] + MAX_SECONDS) * sr)
        desc = descriptors(mid[a:b], sr)
        if desc is None: continue
        if frames:
            kinds = crossmodal.event_kinds(frames, seg["start"], seg["end"])
            near = [f for f in frames if seg["start"] - 5 <= float(f["t"]) <= seg["end"] + 5]
            desc["vision_frames"] = len(near); desc["vision_kinds"] = sorted(set(kinds))
        if feat is not None:      # Pegel, Stereobreite und Stereo-Bewegung aus den Block-Merkmalen
            part = feat[int(seg["start"] / block): max(int(seg["end"] / block), int(seg["start"] / block) + 1)]
            if len(part): desc.update(level_db=round(float(part[:, 0].mean()), 2), width=round(float(part[:, 10].mean()), 3), pan_motion=round(float(part[:, 9].std()), 3))
        rows.append((video["id"], seg["start"], seg["end"], seg["label"], dumps(desc)))
    db.many("INSERT INTO trigger_events(video_id,start,end,label,desc) VALUES(?,?,?,?,?)", rows)
    return len(rows)


# ------------------------------------------------------------------------------------------------ Benennung
MATERIAL_REF = {"wood": (420, 45), "plastic": (1100, 20), "glass": (2600, 90), "nails": (3400, 12), "metal": (1800, 140), "skin": (220, 30), "sticky": (420, 50)}   # (Hauptfrequenz Hz, Zeitkonstante ms) wie in der Synthese


def material_for(resonance: float, decay_ms: float, centroid: float = 0.0) -> str:
    """Naechstes Synthese-Material nach Hauptfrequenz (log) und 10-dB-Abklingzeit - so passen Analyse und Nachbau zusammen."""
    if decay_ms < 10 and centroid > 1000:
        return "nails"
    def distance(item):
        freq, tau = item[1]
        return abs(math.log(max(resonance, 50) / freq)) + 0.6 * abs(math.log(max(decay_ms, 5) / (tau * 1.15)))
    return min(MATERIAL_REF.items(), key=distance)[0]


def classify_cluster(label: str, s: dict) -> tuple[str, str, str | None]:
    """-> (Art, Name, Material). Regelbasiert und nachvollziehbar - kein trainiertes Modell."""
    rate, centroid, rolloff, cv = s["onset_rate"], s["centroid"], s["rolloff"], s["onset_cv"]
    if label == "tapping":
        material = material_for(s["resonance_hz"], s["decay_ms"], centroid)
        return "tapping", f"tapping_{material}" + ("_fast" if rate > 3.2 else "_slow" if rate < 1.4 else ""), material
    if label == "brushing":
        if rolloff > 7500 and rate > 2.5: return "scratching", "scratching", None
        return "brushing", ("brushing_bright" if centroid > 3500 else "brushing_soft" if centroid < 1800 else "brushing"), None
    if label == "breath": return "breath", ("blowing" if centroid > 1500 else "breath"), None
    if cv > 0.7 and rolloff > 5500: return "crinkle", "crinkle", None                                  # Textur: unregelmaessig und hoehenreich
    if rate > 2.5 and cv < 0.6:
        material = material_for(s["resonance_hz"], s["decay_ms"], centroid); return "tapping", f"tapping_{material}_soft", material
    return "crinkle", "rustle", None


def _vector(desc: dict) -> list[float]:
    return [math.log1p(desc["centroid"]), math.log1p(desc["rolloff"]), math.log1p(desc["resonance_hz"]), desc["flatness"], desc["zcr"] * 10, math.log1p(desc["onset_rate"]),
            desc["onset_cv"], math.log1p(desc["decay_ms"]), *desc["mfcc"]]


def build_library(db: Database, creator_id: int, seed: int = 1, config: Config | None = None) -> list[dict]:
    """Trigger-Bibliothek eines Creators: geclusterte, benannte Trigger mit Rezept, Anteil und Beispielen."""
    from . import detect
    learned = detect.library(db, creator_id)          # markierte Beispiele haben Vorrang vor den unbeaufsichtigten Clustern
    if learned: return learned
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    rows = db.query("SELECT t.video_id, t.start, t.end, t.label, t.desc FROM trigger_events t JOIN videos v ON v.id=t.video_id WHERE v.creator_id=?", (creator_id,))
    events = [{"video_id": r["video_id"], "start": r["start"], "end": r["end"], "label": r["label"], "desc": json.loads(r["desc"])} for r in rows]
    if not events: return []
    total_time = sum(e["end"] - e["start"] for e in events) or 1.0; library, pending = [], []
    for label in ANALYZED_LABELS:
        items = [e for e in events if e["label"] == label]
        if not items: continue
        matrix = StandardScaler().fit_transform(np.asarray([_vector(e["desc"]) for e in items]))
        k, labels = 1, np.zeros(len(items), dtype=int)
        if len(items) >= 12:
            best = -1.0
            for candidate in range(2, min(4, len(items) // 6) + 1):
                model = KMeans(candidate, n_init=5, random_state=seed).fit(matrix)
                score = silhouette_score(matrix, model.labels_, sample_size=min(len(items), 2000), random_state=seed)
                if score > best: best, k, labels = score, candidate, model.labels_
            if best < 0.12: k, labels = 1, np.zeros(len(items), dtype=int)               # kaum getrennt -> ein Trigger statt kuenstlicher Aufteilung
        for cluster in range(k):
            members = [e for e, c in zip(items, labels) if c == cluster]
            if not members: continue
            stats = {key: float(np.mean([m["desc"][key] for m in members if key in m["desc"]])) if any(key in m["desc"] for m in members) else 0.0 for key in STAT_KEYS}
            kind, name, material = classify_cluster(label, stats)
            from . import crossmodal
            center = np.mean([matrix[i] for i, c in enumerate(labels) if c == cluster], axis=0)
            nearest = sorted((i for i, c in enumerate(labels) if c == cluster), key=lambda i: float(np.linalg.norm(matrix[i] - center)))[:5]
            examples = [{"video_id": items[i]["video_id"], "start": items[i]["start"], "end": min(items[i]["end"], items[i]["start"] + 8)} for i in nearest]
            voters = [m["desc"] for m in members]
            if config is not None and not any(d.get("vision_frames") for d in voters):
                voters = crossmodal.example_members(config, db, examples)      # Bildabgleich an den Originalbeispielen (Vision-Job)
            fused = crossmodal.fuse_cluster(label, kind, name, voters, bool(config.get("vision", "override", False)) if config else False)
            if fused["kind"]:      # Bild widerlegt die grobe Tonklasse bzw. liefert die Handlung, die der Ton nicht unterscheidet
                kind = fused["kind"]; material = material_for(stats["resonance_hz"], stats["decay_ms"], stats["centroid"]) if kind == "tapping" else None
                name = f"tapping_{material}" if kind == "tapping" else fused["name"]
            durations = [m["end"] - m["start"] for m in members]
            pending.append({"name": name, "kind": kind, "label": label, "share": round(sum(durations) / total_time, 4), "segments": len(members),
                            "duration": {"mean": round(float(np.mean(durations)), 2), "median": round(float(np.median(durations)), 2)},
                            "descriptors": {key: round(value, 3) for key, value in stats.items()}, "evidence": fused["evidence"],
                            "recipe": {"kind": kind, "material": material, "centroid": round(stats["centroid"], 1), "onset_rate": round(stats["onset_rate"], 2),
                                       "rate_cv": round(min(stats["onset_cv"], 2.0), 2), "decay_ms": round(stats["decay_ms"], 1), "resonance_hz": round(stats["resonance_hz"], 1),
                                       "level_db": round(stats["level_db"], 1), "width": round(stats["width"], 2)},
                            "examples": examples})
    groups: dict[str, list[dict]] = {}
    for t in pending: groups.setdefault(t["name"], []).append(t)
    for name, group in groups.items():          # gleichnamige Trigger unterscheiden: hellerer = _bright, dumpferer = _dull, weitere nummeriert
        if len(group) == 1: library.append(group[0]); continue
        for rank, t in enumerate(sorted(group, key=lambda t: -t["recipe"]["centroid"])):
            t["name"] = f"{name}_bright" if rank == 0 else f"{name}_dull" if rank == len(group) - 1 else f"{name}_{rank + 1}"; library.append(t)
    total = sum(t["share"] for t in library) or 1.0
    for t in library: t["share"] = round(t["share"] / total, 4)
    return apply_name_overrides(db, creator_id, sorted(library, key=lambda t: -t["share"]))


def trigger_slug(name: str) -> str:
    """Stable, URL-safe trigger identity for library and generator selection."""
    value = str(name).strip().lower().translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))
    value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
    if not value or len(value) > 80: raise ValueError("Triggername muss 1 bis 80 Buchstaben/Ziffern lang sein.")
    return value


def canonical_trigger_name(name: str, kind: str | None = None, label: str | None = None) -> str:
    """Return the stable, user-facing name for an unconfirmed analysis cluster.

    ``rustle_dull`` and ``brushing_bright`` are useful internal cluster
    identifiers, but they are not separate actions a user can sensibly choose
    in the generator.  Present them as their recognised action and let the
    regular library merger combine their measured variations.  Specific names
    such as ``ear_licking`` and the material-aware tapping names intentionally
    remain untouched.
    """
    value = trigger_slug(name)
    if value.startswith(("rustle", "crinkle_")):
        return "crinkle"
    if value.startswith("brushing_"):
        return "brushing"
    if value.startswith("breath_"):
        return "breath"
    for family in ("ear_licking", "ear_eating", "mouth_sounds", "scratching", "whispering"):
        if value.startswith(family + "_"):       # Cluster-Suffixe (_bright/_dull/_2) einer Handlung sind keine eigenen Trigger
            return family
    return value


SEMANTIC_RECIPES = {
    "tapping": {"kind": "tapping"},
    # A phone is a low, damped plastic contact, never the old glass fallback.
    "tapping_phone": {"kind": "tapping", "material": "phone"},
    "tapping_sticky": {"kind": "tapping", "material": "sticky"},
    "ear_licking": {"kind": "ear_licking", "material": None, "centroid": 1500.0, "onset_rate": 1.2, "rate_cv": 0.8, "decay_ms": 55.0,
                    "lick_wetness": 0.58, "lick_air": 0.18, "lick_contact_ms": 95.0, "lick_formant_hz": 650.0},
    "ear_eating": {"kind": "ear_eating", "material": None, "centroid": 1000.0, "onset_rate": 1.6, "rate_cv": 0.9, "decay_ms": 85.0},
    "mouth_sounds": {"kind": "mouth_sounds", "material": None, "centroid": 1800.0, "onset_rate": 1.8, "rate_cv": 0.75, "decay_ms": 45.0},
    "whispering": {"kind": "whispering", "material": None, "centroid": 2100.0, "onset_rate": 0.35, "rate_cv": 1.0, "decay_ms": 180.0},
    "whisper": {"kind": "whispering", "material": None, "centroid": 2100.0, "onset_rate": 0.35, "rate_cv": 1.0, "decay_ms": 180.0},
    "scratching": {"kind": "scratching", "material": None, "centroid": 3600.0, "onset_rate": 2.0, "rate_cv": 0.9, "decay_ms": 90.0},
    "brushing": {"kind": "brushing", "material": None, "centroid": 2800.0, "onset_rate": 0.8, "rate_cv": 1.0, "decay_ms": 120.0},
    "breath": {"kind": "breath", "material": None, "centroid": 1200.0, "onset_rate": 0.3, "rate_cv": 1.1, "decay_ms": 140.0},
    "crinkle": {"kind": "crinkle", "material": None, "centroid": 4200.0, "onset_rate": 2.0, "rate_cv": 1.0, "decay_ms": 75.0},
    "squishy": {"kind": "squishy", "material": None, "centroid": 1600.0, "onset_rate": 1.1, "rate_cv": 0.9, "decay_ms": 130.0},
}


def semantic_recipe(name: str, recipe: dict, descriptors: dict | None = None) -> dict:
    """A confirmed semantic library name must not keep an incompatible recipe.

    The analyser cannot infer actions such as ear licking from sound features
    alone.  Once a user confirms that semantic name, switch from the false
    tapping/glass approximation to the matching procedural sound family.
    """
    aliases = {
        "mic_licking": "ear_licking",
        "microphone_licking": "ear_licking",
        "mic_lick": "ear_licking",
        "earlicking": "ear_licking",
        "eareating": "ear_eating",
        "mic_brushing": "brushing",
        "microphone_brushing": "brushing",
        "ear_tapping": "tapping",
    }
    semantic_name = aliases.get(trigger_slug(name), trigger_slug(name))
    override = SEMANTIC_RECIPES.get(semantic_name)
    if semantic_name.startswith("tapping_"):
        from .synth.dsp import MATERIALS
        material = semantic_name.removeprefix("tapping_").split("_")[0]
        if material in MATERIALS:
            override = {"kind": "tapping", "material": material}
    if override is None:
        # Cluster suffixes describe a measured variant, not a different
        # sound family.  Do not let e.g. ``brushing_bright`` retain a coarse
        # tapping/glass fallback after it has been confirmed by name.
        prefix = next((key for key in ("tapping_phone", "tapping_sticky", "scratching", "brushing", "breath", "crinkle", "whisper") if name.startswith(key + "_")), None)
        override = SEMANTIC_RECIPES.get(prefix) if prefix else None
    if not override: return dict(recipe)
    # A semantic confirmation changes the synthesis family and removes an
    # incompatible material, but must retain the measured timing/spectral
    # values.  Replacing those values with generic defaults made the output
    # sound less like the original cluster.
    material = override.get("material", recipe.get("material") if override["kind"] == "tapping" else None)
    result = {**override, **recipe, "kind": override["kind"], "material": material}
    changed = recipe.get("kind") != override["kind"] or recipe.get("material") != material
    if changed:
        result.pop("training", None)
    if descriptors and not result.get("training"):
        for target, source in (("centroid", "centroid"), ("onset_rate", "onset_rate"), ("decay_ms", "decay_ms"), ("resonance_hz", "resonance_hz"), ("level_db", "level_db"), ("width", "width")):
            if descriptors.get(source) is not None: result[target] = round(float(descriptors[source]), 2)
        if descriptors.get("onset_cv") is not None: result["rate_cv"] = round(min(float(descriptors["onset_cv"]), 2.0), 2)
    return result


def merge_library_entries(library: list[dict]) -> list[dict]:
    """Merge duplicate confirmed names into one weighted library recipe."""
    groups: dict[str, list[dict]] = {}
    for entry in library: groups.setdefault(entry["name"], []).append(entry)
    merged: list[dict] = []
    for name, entries in groups.items():
        if len(entries) == 1:
            entry = entries[0]
            entry["recipe"] = semantic_recipe(name, entry.get("recipe") or {}, entry.get("descriptors"))
            merged.append(entry); continue
        weight_total = sum(max(float(entry.get("share", 0)), 0.0001) for entry in entries)
        first = entries[0]
        item = {**first, "name": name, "share": sum(float(entry.get("share", 0)) for entry in entries),
                "segments": sum(int(entry.get("segments", 0)) for entry in entries)}
        item["examples"] = [sample for entry in entries for sample in entry.get("examples", [])][:6]
        item["duration"] = {key: round(sum(float(entry.get("duration", {}).get(key, 0)) * max(float(entry.get("share", 0)), 0.0001) for entry in entries) / weight_total, 2)
                            for key in {key for entry in entries for key in entry.get("duration", {})}}
        item["descriptors"] = {key: round(sum(float(entry.get("descriptors", {}).get(key, 0)) * max(float(entry.get("share", 0)), 0.0001) for entry in entries) / weight_total, 3)
                               for key in {key for entry in entries for key in entry.get("descriptors", {})}}
        recipe = dict(first.get("recipe") or {})
        recipe.pop("training", None)
        for key in {key for entry in entries for key in (entry.get("recipe") or {})}:
            values = [(entry.get("recipe") or {}).get(key) for entry in entries]
            if all(isinstance(value, (int, float)) for value in values):
                recipe[key] = round(sum(float(value) * max(float(entry.get("share", 0)), 0.0001) for value, entry in zip(values, entries)) / weight_total, 2)
        item["recipe"] = semantic_recipe(name, recipe, item.get("descriptors"))
        merged.append(item)
    total = sum(max(float(entry.get("share", 0)), 0) for entry in merged) or 1.0
    for entry in merged: entry["share"] = round(float(entry.get("share", 0)) / total, 4)
    return sorted(merged, key=lambda entry: -entry["share"])


def is_generatable_library_entry(entry: dict) -> bool:
    """Return whether an entry is a concrete, usable audio recipe.

    The generator must never expose stale profile artefacts (for example a
    legacy row without a recipe) as a selectable trigger.  Keeping this check
    next to the recipe normalisation also makes the API and session creation
    use precisely the same definition of "in the library".
    """
    if not isinstance(entry, dict):
        return False
    try:
        trigger_slug(str(entry.get("name") or ""))
    except ValueError:
        return False
    recipe = entry.get("recipe")
    if not isinstance(recipe, dict) or recipe.get("kind") not in {
        "tapping", "brushing", "scratching", "breath", "crinkle",
        "mouth_sounds", "ear_licking", "ear_eating", "whispering", "squishy",
    }:
        return False
    for key in ("centroid", "onset_rate", "decay_ms", "resonance_hz"):
        try:
            if not math.isfinite(float(recipe[key])):
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _example_target(db: Database, entry: dict) -> dict | None:
    """Aggregate measurements of this library row's original source excerpts."""
    rows = []
    for sample in entry.get("examples") or []:
        try:
            row = db.one("SELECT desc FROM trigger_events WHERE video_id=? AND ABS(start-?)<0.06 ORDER BY ABS(start-?) LIMIT 1",
                         (int(sample["video_id"]), float(sample["start"]), float(sample["start"])))
            if row: rows.append(json.loads(row["desc"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    if not rows: return None
    keys = ("centroid", "rolloff", "resonance_hz", "flatness", "zcr", "onset_rate", "onset_cv", "decay_ms")
    target = {key: float(np.mean([float(row.get(key, 0)) for row in rows])) for key in keys}
    mfccs = [row["mfcc"] for row in rows if isinstance(row.get("mfcc"), list) and len(row["mfcc"]) == N_MFCC]
    if mfccs: target["mfcc"] = np.mean(np.asarray(mfccs, dtype=float), axis=0).tolist()      # Klangfarbe, nicht nur Helligkeit
    return target


def _recipe_distance(target: dict, measured: dict) -> float:
    def log_diff(key: str, weight: float) -> float:
        return weight * abs(math.log((float(measured.get(key, 1)) + 1.0) / (float(target.get(key, 1)) + 1.0)))
    return (log_diff("centroid", 1.3) + log_diff("rolloff", 0.8) + log_diff("resonance_hz", 0.8) + log_diff("onset_rate", 1.1) + log_diff("decay_ms", 0.8) +
            abs(float(measured.get("flatness", 0)) - float(target.get("flatness", 0))) * 3.0 + abs(float(measured.get("zcr", 0)) - float(target.get("zcr", 0))) * 5.0 +
            abs(float(measured.get("onset_cv", 0)) - float(target.get("onset_cv", 0))) * 0.5 + _mfcc_distance(target, measured))


def _mfcc_distance(target: dict, measured: dict) -> float:
    """Relative Abweichung der Klangfarbe (MFCC); 0 ohne Vergleichswerte."""
    a, b = target.get("mfcc"), measured.get("mfcc")
    if not a or not b or len(a) != len(b): return 0.0
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(2.0 * np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-6))


def learn_texture(config: Config, db: Database, entry: dict) -> dict:
    """Measure source spectra and envelope statistics for stochastic synthesis."""
    from scipy.signal import welch
    spectra, envelopes = [], []
    frequencies = np.linspace(0, 22050, 129)
    for example in entry.get("examples") or []:
        video = db.one("SELECT path FROM videos WHERE id=?", (int(example["video_id"]),))
        if not video:
            continue
        data = sample_wav(config, video["path"], float(example["start"]), float(example["end"]))
        if not data:
            continue
        import soundfile
        audio, sr = soundfile.read(io.BytesIO(data), always_2d=True)
        mono = audio.mean(axis=1)
        if len(mono) < 2048 or not np.isfinite(mono).all():
            continue
        freq, power = welch(mono, sr, nperseg=2048)
        power /= max(float(power.sum()), 1e-20)
        spectra.append(np.interp(frequencies, freq, power))
        hop = max(1, int(sr * 0.01))
        chunks = mono[:len(mono) // hop * hop].reshape(-1, hop)
        envelope = np.sqrt(np.mean(chunks ** 2, axis=1))
        envelopes.append(envelope / max(float(np.sqrt(np.mean(envelope ** 2))), 1e-12))
    if not spectra:
        raise ValueError("Originalaudio für das Spektraltraining nicht lesbar.")
    envelope = np.concatenate(envelopes)
    return {"frequencies": frequencies.tolist(), "power": np.mean(spectra, axis=0).tolist(),
            "envelope_quantiles": np.quantile(envelope, np.linspace(0, 1, 33)).tolist(), "examples": len(spectra)}


def train_recipe_from_examples(db: Database, entry: dict, seed: int = 1, config: Config | None = None) -> dict:
    """Calibrate a procedural recipe against input features, never source audio.

    The generated result remains new synthesis.  The original material only
    supplies spectral, timing and decay measurements for the local fit.
    """
    target = _example_target(db, entry)
    if not target:
        raise ValueError("Kein messbarer Originalausschnitt für dieses Trigger-Training vorhanden.")
    recipe = semantic_recipe(str(entry.get("name") or ""), entry.get("recipe") or {}, entry.get("descriptors"))
    if config is not None:
        recipe["texture_model"] = learn_texture(config, db, entry)
    from .synth import dsp
    rng = np.random.default_rng(seed); kind = recipe.get("kind", "tapping"); candidates = [dict(recipe)]
    for _ in range(28):
        candidate = dict(recipe)
        for key, low, high in (("centroid", 0.48, 1.85), ("onset_rate", 0.45, 1.9), ("decay_ms", 0.42, 2.25)):
            value = float(candidate.get(key, target.get(key, 1)) or target.get(key, 1))
            candidate[key] = round(max(20.0 if key == "centroid" else 0.08, value * float(rng.uniform(low, high))), 2)
        candidate["rate_cv"] = round(float(np.clip(float(recipe.get("rate_cv", target.get("onset_cv", 0.8))) + rng.normal(0, 0.30), 0.05, 2.0)), 2)
        if kind == "tapping" and not recipe.get("material") and not str(entry.get("name", "")).startswith(("ear_", "mouth_")):
            candidate["material"] = str(rng.choice(["wood", "plastic", "nails", "metal", "skin", "sticky"]))
        if kind == "ear_licking":
            # Search the dedicated tongue-stroke controls as well as the
            # generic spectral parameters. These controls are what makes this
            # a trained ear-lick recipe rather than a quieter mouth sound.
            candidate["lick_wetness"] = round(float(rng.uniform(0.28, 0.92)), 3)
            candidate["lick_air"] = round(float(rng.uniform(0.04, 0.36)), 3)
            contact = float(np.clip(target["decay_ms"], 48, 260))
            formant = float(np.clip(target["centroid"] * 0.45, 240, 1800))
            candidate["lick_contact_ms"] = round(float(rng.uniform(max(48, contact * 0.55), min(260, contact * 2.2))), 1)
            candidate["lick_formant_hz"] = round(float(rng.uniform(max(240, formant * 0.65), min(1800, formant * 1.6))), 1)
        candidates.append(candidate)
    best, best_score = recipe, float("inf")
    validation_seeds = (1, 7919, 15401)
    from .jobs import check_cancel

    def evaluate(candidate: dict) -> float | None:
        check_cancel()
        try:
            scores = []
            for validation_seed in validation_seeds:
                measured = descriptors(dsp.make_trigger(kind, 5.5, candidate, validation_seed).astype(np.float32), dsp.SR)
                if measured: scores.append(_recipe_distance(target, measured))
            if len(scores) != len(validation_seeds) or not all(math.isfinite(value) for value in scores): return None
            return float(np.mean(scores))
        except (ValueError, FloatingPointError):
            return None

    for candidate in candidates:
        score = evaluate(candidate)
        if score is not None and score < best_score: best, best_score = candidate, score
    # Lokale Verfeinerung: kleine Schritte um den besten Zufallstreffer, damit die Zufallssuche nicht an der Grobauflösung haengen bleibt.
    if math.isfinite(best_score):
        for _ in range(REFINE_STEPS):
            candidate = dict(best)
            for key in ("centroid", "onset_rate", "decay_ms", "lick_wetness", "lick_air", "lick_contact_ms", "lick_formant_hz"):
                if isinstance(candidate.get(key), (int, float)) and rng.random() < 0.6:
                    candidate[key] = round(max(0.01, float(candidate[key]) * float(rng.uniform(0.88, 1.12))), 3)
            if isinstance(candidate.get("rate_cv"), (int, float)):
                candidate["rate_cv"] = round(float(np.clip(candidate["rate_cv"] + rng.normal(0, 0.08), 0.05, 2.0)), 2)
            score = evaluate(candidate)
            if score is not None and score < best_score: best, best_score = candidate, score
    if not math.isfinite(best_score):
        raise ValueError("Keine gültige Synthesevariante beim Originalvergleich gefunden.")
    trained = dict(best); trained["training"] = {"method": "spectral_texture_fit" if config else "input_feature_fit_multiseed", "examples": len(entry.get("examples") or []), "score": round(best_score, 3), "validation_seeds": list(validation_seeds)}
    return trained


def apply_name_overrides(db: Database, creator_id: int, library: list[dict]) -> list[dict]:
    """Apply user-approved names and hide automatic cluster suffixes.

    A no-op override (``rustle_dull -> rustle_dull``) existed in early
    versions after a failed rename.  It must not prevent automatic
    normalisation to ``crinkle``.
    """
    overrides = {row["source_name"]: row["custom_name"] for row in db.query("SELECT source_name,custom_name FROM trigger_name_overrides WHERE creator_id=?", (creator_id,))}
    valid = []
    for entry in library:
        source = entry["name"]
        requested = overrides.get(source)
        try:
            name = requested if requested and requested != source else canonical_trigger_name(source, entry.get("kind"), entry.get("label"))
            entry["name"] = name; entry["recipe"] = semantic_recipe(name, entry.get("recipe") or {}, entry.get("descriptors"))
        except ValueError:
            log.warning("Triggereintrag mit ungueltigem Namen %r uebersprungen", source); continue
        valid.append(entry)
    return merge_library_entries(valid)


def normalize_saved_library(db: Database, creator_id: int, library: list[dict]) -> list[dict]:
    """Bring a persisted library to the same names as newly built libraries.

    Explicit custom names always win.  For all other rows we normalise the old
    internal cluster names and then merge equal names, so the fix remains in
    effect after reloads and profile rebuilds.
    """
    explicit = {
        row["custom_name"] for row in db.query(
            "SELECT source_name,custom_name FROM trigger_name_overrides WHERE creator_id=? AND source_name<>custom_name",
            (creator_id,),
        )
    }
    repaired = []
    for raw in library:
        entry = dict(raw)
        name = str(entry.get("name") or "")
        try:
            if name not in explicit:
                name = canonical_trigger_name(name, entry.get("kind"), entry.get("label"))
            entry["name"] = name
            entry["recipe"] = semantic_recipe(name, entry.get("recipe") or {}, entry.get("descriptors"))
        except ValueError:
            log.warning("Gespeicherter Triggereintrag mit ungueltigem Namen %r uebersprungen", name); continue
        repaired.append(entry)
    return merge_library_entries(repaired)


def merge_libraries(items: list[tuple[list[dict], float]], top: int = 16) -> list[dict]:
    """Fusion mehrerer Creator-Bibliotheken: gleichnamige Trigger werden gewichtet gemittelt, der Rest bleibt eigenstaendig."""
    merged: dict[str, dict] = {}
    for library, weight in items:
        for t in library:
            part = weight * t["share"]; cur = merged.get(t["name"])
            if cur is None: merged[t["name"]] = {**t, "share": part, "_w": part, "_recipe": {k: (v * part if isinstance(v, (int, float)) else v) for k, v in t["recipe"].items()}}
            else:
                cur["share"] += part; cur["_w"] += part; cur["segments"] += t["segments"]; cur["examples"] = (cur["examples"] + t["examples"])[:4]
                for k, v in t["recipe"].items():
                    if isinstance(v, (int, float)): cur["_recipe"][k] = cur["_recipe"].get(k, 0) + v * part
    out = []
    for t in merged.values():
        recipe = {k: (round(v / t["_w"], 2) if isinstance(v, (int, float)) and t["_w"] else v) for k, v in t.pop("_recipe").items()}; t.pop("_w")
        t["recipe"] = {**t["recipe"], **recipe}; out.append(t)
        t["recipe"].pop("training", None)
    out = sorted(out, key=lambda t: -t["share"])[:top]; total = sum(t["share"] for t in out) or 1.0
    for t in out: t["share"] = round(t["share"] / total, 4)
    return out


# ------------------------------------------------------------------------------------------------ Nachbau
def demo_wav(recipe: dict, seconds: float = 6.0, seed: int = 1) -> bytes:
    """Hoerprobe: der Trigger aus seinem Rezept synthetisiert und binaural im Raum bewegt."""
    import soundfile
    from .synth import dsp
    kind = recipe.get("kind", "tapping")
    mono = dsp.make_trigger(kind, seconds, recipe, seed)
    # Sparse close-mic mouth textures were previously boosted to hard,
    # percussive peaks by the generic demo target.  Keep their preview calm.
    close_mic = {"ear_licking", "ear_eating", "mouth_sounds", "whispering"}
    # Use the measured event loudness instead of making every demo equally
    # loud.  The former fixed -22 dB preview turned quiet source textures into
    # forceful hits even when spectrum and timing were otherwise calibrated.
    target_level = max(-42.0, min(-18.0, float(recipe.get("level_db", -30.0))))
    if kind in close_mic: target_level = min(target_level, -31.0)
    mono = dsp.normalize_rms(mono, target_level, -12.0 if kind in close_mic else -3.0)
    pan_motion = float(recipe.get("pan_motion", 0.0) or 0.0)
    spatial_mode = "center" if pan_motion < 0.10 else ("sweep" if pan_motion < 0.24 else "wander")
    stereo = dsp.spatialize(mono, dsp.azimuth_path(seconds, spatial_mode, np.random.default_rng(seed)), 0.25).astype(np.float32)
    if kind in close_mic:
        stereo = dsp.normalize_rms(stereo, -34.0, -12.0)
    buffer = io.BytesIO(); soundfile.write(buffer, stereo, dsp.SR, format="WAV", subtype="PCM_16"); return buffer.getvalue()


def sample_wav(config: Config, video_path: str, start: float, end: float) -> bytes | None:
    """Original-Ausschnitt (max. 12 s) zum Vergleich - nur lokal, direkt aus dem Quellvideo."""
    result = media.run([config.ffmpeg, "-v", "error", "-ss", f"{start:.2f}", "-t", f"{min(end - start, 12):.2f}", "-i", video_path, "-vn", "-ac", "2", "-ar", "44100", "-f", "wav", "-"], 60)
    return result.stdout if result.returncode == 0 and result.stdout else None


def sample_video(config: Config, video_path: str, start: float, end: float) -> bytes | None:
    """Return a short browser-playable local source clip for verification.

    The NAS source stays untouched.  Fragmented MP4 writes its metadata first,
    so the dashboard's video player can start without a temporary public file
    or a byte-range request.
    """
    seconds = max(0.25, min(float(end) - float(start), 12.0))
    result = media.run([
        config.ffmpeg, "-v", "error", "-ss", f"{float(start):.2f}", "-t", f"{seconds:.2f}", "-i", video_path,
        "-map", "0:v:0", "-map", "0:a?", "-vf", "scale='min(640,iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25",
        "-c:a", "aac", "-b:a", "96k", "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "-",
    ], 90)
    return result.stdout if result.returncode == 0 and len(result.stdout) > 32 else None
