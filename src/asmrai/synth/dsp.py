"""Prozedurale Trigger-Klaenge (Tapping, Brushing, Scratching, Atem, Knistern) und binaurale Verraeumlichung.

Alles ist reine Signalsynthese mit numpy/scipy - es werden keine Aufnahmen eines Creators wiederverwendet.
Die Parameter (Tempo, Helligkeit, Pegel, Breite) stammen aus dem Stil-Profil.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

SR = 44100

# Material -> (Grundfrequenzen Hz, Abklingzeit s, Klickanteil)
MATERIALS = {
    "wood": ([420, 910, 1650], 0.045, 0.5), "plastic": ([1100, 2300, 3900], 0.020, 0.7),
    "glass": ([2600, 5200, 7400], 0.090, 0.4), "nails": ([900, 2200, 3600], 0.003, 1.0),
    "metal": ([1800, 3900, 6700], 0.140, 0.3), "skin": ([220, 520], 0.030, 0.3),
    # A damped phone case/screen contact: deliberately low and short, unlike glass.
    "phone": ([320, 680, 1200], 0.022, 0.13),
    # Adhesive/gel contact: soft and damped, never a fingernail click.
    "sticky": ([180, 420, 760], 0.050, 0.05),
}


def _rng(seed: int) -> np.random.Generator: return np.random.default_rng(seed)


def _fade(x: np.ndarray, ms: float = 8) -> np.ndarray:
    n = min(int(SR * ms / 1000), len(x) // 2)
    if n > 0:
        ramp = np.linspace(0, 1, n); x[:n] *= ramp; x[-n:] *= ramp[::-1]
    return x


def _bandpass(x: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
    high = min(high, SR / 2 - 100); low = max(low, 20)
    sos = signal.butter(order, [low, high], btype="band", fs=SR, output="sos"); return signal.sosfilt(sos, x)


def _lowpass(x: np.ndarray, freq: float, order: int = 2) -> np.ndarray:
    return signal.sosfilt(signal.butter(order, min(freq, SR / 2 - 100), btype="low", fs=SR, output="sos"), x)


def _highpass(x: np.ndarray, freq: float, order: int = 2) -> np.ndarray:
    return signal.sosfilt(signal.butter(order, freq, btype="high", fs=SR, output="sos"), x)


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white); freqs = np.fft.rfftfreq(n); freqs[0] = freqs[1]
    out = np.fft.irfft(spectrum / np.sqrt(freqs), n)
    return out / (np.max(np.abs(out)) + 1e-9)


def room_tone(duration: float, level_db: float, seed: int) -> np.ndarray:
    n = int(duration * SR); noise = _lowpass(pink_noise(n, _rng(seed)), 3000, 1)
    return noise / (np.sqrt(np.mean(noise ** 2)) + 1e-9) * 10 ** (level_db / 20)


def tap(rng: np.random.Generator, material: str, strength: float = 1.0, pitch: float = 1.0, decay_scale: float = 1.0) -> np.ndarray:
    freqs, decay, click = MATERIALS[material]; decay *= decay_scale
    n = int(SR * decay * 6); t = np.arange(n) / SR
    body = sum(rng.uniform(0.5, 1.0) / (i + 1) * np.sin(2 * np.pi * f * pitch * rng.uniform(0.98, 1.02) * t) * np.exp(-t / (decay / (1 + i * 0.5)))
               for i, f in enumerate(freqs))
    # A hard high-pass burst made every material unrealistically bright.  The
    # spectral centre of a confirmed recipe has to remain audible in the demo.
    burst = _bandpass(rng.standard_normal(n), 280, 7800 / max(pitch, 0.7)) * np.exp(-t / 0.003) * click
    # Fingernails are a short dry contact sound, not a resonant glass bell.
    # Do not retain any sinusoidal modal body here: even a very short high
    # sine tail is perceived as glass after normalisation.
    if material == "nails":
        contact = _bandpass(rng.standard_normal(n), 400, 5000 / max(pitch, 0.7)) * np.exp(-t / 0.00115)
        scrape = _bandpass(rng.standard_normal(n), 800, 5600 / max(pitch, 0.7)) * np.exp(-t / 0.0022) * 0.18
        hit = burst * 0.7 + contact + scrape
    elif material == "sticky":
        # A sticky contact has a rounded pressure/release envelope and a low
        # damped body.  Do not use the bright hard attack of a nail tap.
        pressure = _bandpass(pink_noise(n, rng), 80, 1700 / max(pitch, 0.7)) * np.exp(-t / 0.030)
        release = _bandpass(rng.standard_normal(n), 120, 1100 / max(pitch, 0.7)) * np.exp(-t / 0.055) * 0.20
        hit = body * 0.24 + pressure * 0.66 + release
    else: hit = body + burst
    return _fade(hit / (np.max(np.abs(hit)) + 1e-9) * strength, 2)


def tapping(duration: float, rate: float, material: str, brightness: float, seed: int, jitter: float = 0.25, decay_scale: float = 1.0) -> np.ndarray:
    """Taps mit leichter Humanisierung, Akzenten und gelegentlichen Doppel-/Dreifachschlaegen."""
    rng = _rng(seed); out = np.zeros(int(duration * SR)); t = rng.uniform(0.05, 0.4); interval = 1 / max(rate, 0.4)
    while t < duration - 0.1:
        pattern = rng.choice([1, 1, 1, 2, 3], p=[0.4, 0.2, 0.1, 0.2, 0.1])
        for k in range(pattern):
            start = int((t + k * interval * 0.22) * SR); hit = tap(rng, material, strength=rng.uniform(0.5, 1.0) * (1 if k == 0 else 0.7), pitch=brightness * rng.uniform(0.95, 1.05), decay_scale=decay_scale)
            end = min(len(out), start + len(hit))
            if start < len(out): out[start:end] += hit[:end - start]
        t += interval * rng.uniform(1 - jitter, 1 + jitter * 1.4) * (1 + 0.3 * pattern)
    return out


def stroke_envelope(n: int, rng: np.random.Generator, min_s: float, max_s: float, gap: float = 0.15) -> np.ndarray:
    env = np.zeros(n); pos = 0
    while pos < n:
        length = int(rng.uniform(min_s, max_s) * SR); end = min(n, pos + length)
        env[pos:end] = np.hanning(end - pos) * rng.uniform(0.5, 1.0)
        pos = end + int(rng.uniform(0, gap) * SR)
    return env


def brushing(duration: float, centroid: float, rate: float, seed: int) -> np.ndarray:
    """Mikro-Buerstengeraeusch: schmalbandiges Rauschen mit Strich-Huellkurve und feiner Borsten-Textur."""
    rng = _rng(seed); n = int(duration * SR)
    base = _bandpass(rng.standard_normal(n), max(150, centroid * 0.12), centroid * 0.78)
    grain = (rng.random(n) < 0.015).astype(float) * rng.standard_normal(n)
    grain = _bandpass(grain, max(350, centroid * 0.32), centroid * 0.92) * 0.75
    # The profile's onset rate is the stroke cadence.  Fixed multi-second
    # envelopes made every brush preview sound like one continuous wash.
    cadence = max(0.35, min(rate, 5.0))
    return (base + grain * 0.25) * stroke_envelope(n, rng, max(0.10, 0.42 / cadence), max(0.20, 1.05 / cadence), max(0.03, 0.25 / cadence))


def scratching(duration: float, centroid: float, rate: float, seed: int) -> np.ndarray:
    """Soft fibrous scratch strokes, calibrated away from bright click/tap spectra."""
    rng = _rng(seed); n = int(duration * SR)
    # The former 0.8x..3x band was much too bright and read as a hard hit.
    # Keep energy in the mid band and use longer, sparse fibre strokes.
    body = _bandpass(rng.standard_normal(n), max(450, centroid * 0.32), min(7500, centroid * 1.45))
    modulation = 0.72 + 0.28 * np.sin(2 * np.pi * rng.uniform(7, 16) * np.arange(n) / SR)
    # Rounded short fibre contacts reproduce the original's quick decay;
    # their sparse timing prevents a continuous brushing bed.
    out = np.zeros(n); pos = int(rng.uniform(0.12, 0.35) * SR)
    contact_rate = max(0.5, min(rate * 0.62, 2.4))
    while pos < n - int(0.12 * SR):
        length = int(rng.uniform(0.035, 0.085) * SR); end = min(n, pos + length)
        env = np.sin(np.linspace(0, np.pi, end - pos)) ** 1.25
        out[pos:end] += body[pos:end] * modulation[pos:end] * env
        pos += int(rng.uniform(0.82, 1.18) / contact_rate * SR)
    return out


def breathing(duration: float, centroid: float, seed: int) -> np.ndarray:
    rng = _rng(seed); n = int(duration * SR); noise = _bandpass(rng.standard_normal(n), max(100, centroid * 0.22), max(450, centroid * 1.45), 2)
    env = np.zeros(n); pos = 0
    while pos < n:
        length = int(rng.uniform(1.4, 2.8) * SR); end = min(n, pos + length)
        env[pos:end] = np.sin(np.linspace(0, np.pi, end - pos)) ** 1.5 * rng.uniform(0.5, 1.0); pos = end + int(rng.uniform(0.2, 0.9) * SR)
    return noise * env


def crinkle(duration: float, density: float, centroid: float, seed: int) -> np.ndarray:
    rng = _rng(seed); n = int(duration * SR); out = np.zeros(n)
    cluster = 0
    # The prior 18x density + high-pass texture became a shower of bright
    # clicks.  Measured rustles are sparse and retain their recorded spectral
    # centre, including dull paper/fabric variants.
    for i in np.sort(rng.integers(0, n, max(1, int(duration * density * 0.9)))):
        if rng.random() < 0.25: cluster = int(rng.integers(3, 12))
        length = int(rng.uniform(0.002, 0.012) * SR); end = min(n, i + length)
        tone = _bandpass(pink_noise(end - i, rng), max(90, centroid * 0.10), min(10000, centroid * 1.15))
        out[i:end] += tone * np.exp(-np.arange(end - i) / (length / 2.3)) * rng.uniform(0.2, 1.0)
        if cluster: cluster -= 1
    return out


def squishy(duration: float, centroid: float, rate: float, seed: int) -> np.ndarray:
    """Soft pressure/release texture for a confirmed squishy trigger.

    This is deliberately neither a brush stroke nor a hard impact: rounded
    low-mid noise pulses and a weak elastic body create the close, yielding
    character of foam, gel or a soft toy.
    """
    rng = _rng(seed); n = int(duration * SR); out = np.zeros(n)
    pos = int(rng.uniform(0.08, 0.24) * SR)
    while pos < n - int(0.12 * SR):
        length = int(rng.uniform(0.20, 0.52) * SR); end = min(n, pos + length)
        body = _bandpass(pink_noise(end - pos, rng), 90, min(4200, max(900, centroid * 1.35)))
        env = np.sin(np.linspace(0, np.pi, end - pos)) ** 1.65
        elastic = 0.12 * np.sin(2 * np.pi * rng.uniform(90, 220) * np.arange(end - pos) / SR)
        out[pos:end] += (body * 0.18 + elastic) * env * rng.uniform(0.20, 0.55)
        pos += int(rng.uniform(0.75, 1.20) / max(rate, 0.35) * SR)
    return _lowpass(out, min(5500, max(1800, centroid * 1.7)))


def mouth_sound(duration: float, centroid: float, rate: float, seed: int, intensity: float = 1.0) -> np.ndarray:
    """Soft close-mic wet articulation without percussive impacts.

    This remains original procedural synthesis: it intentionally uses no
    creator recording.  It deliberately avoids isolated clicks and abrupt
    attacks: those are perceived as tapping after loudness normalisation.
    """
    rng = _rng(seed); n = int(duration * SR); out = np.zeros(n)
    pos = int(rng.uniform(0.12, 0.35) * SR)
    while pos < n - int(0.16 * SR):
        length = int(rng.uniform(0.28, 0.70) * SR); end = min(n, pos + length)
        # Pink-ish, low-mid wet texture with a slow rounded envelope instead
        # of individual plosive smacks.
        wet = _bandpass(pink_noise(end - pos, rng), max(100, centroid * 0.10), min(10000, centroid * 1.75))
        env = np.sin(np.linspace(0, np.pi, end - pos)) ** 1.8
        wobble = 0.72 + 0.28 * np.sin(np.linspace(0, rng.uniform(5, 11) * np.pi, end - pos))
        out[pos:end] += wet * env * wobble * rng.uniform(0.055, 0.13) * intensity
        pos += int(rng.uniform(0.72, 1.30) / max(rate, 0.35) * SR)
    return _lowpass(out, min(10500, max(1800, centroid * 2.1)))


def ear_licking(duration: float, centroid: float, rate: float, seed: int, params: dict) -> np.ndarray:
    """Near-ear tongue strokes, distinct from generic mouth sounds.

    The old implementation sent ``ear_licking`` through ``mouth_sound`` with
    only a different gain.  That made a soft mouth texture, not the short,
    wet, close-microphone strokes recognised as an ear-lick trigger.  These
    are still wholly new procedural events: the local examples tune their
    timing and spectrum but are never concatenated into the output.
    """
    rng = _rng(seed); n = int(duration * SR); out = np.zeros(n)
    wetness = float(np.clip(params.get("lick_wetness", 0.58), 0.12, 1.0))
    air = float(np.clip(params.get("lick_air", 0.18), 0.0, 0.6))
    contact_ms = float(np.clip(params.get("lick_contact_ms", params.get("decay_ms", 85.0) * 1.35), 45.0, 280.0))
    formant = float(np.clip(params.get("lick_formant_hz", max(420.0, centroid * 0.43)), 220.0, 1800.0))
    # Multiple short, asymmetric strokes yield measurable events at the
    # original rate; a rounded fade-in avoids the false tapping impression.
    pos = int(rng.uniform(0.10, 0.26) * SR)
    while pos < n - int(0.09 * SR):
        length = int(rng.uniform(0.72, 1.28) * contact_ms / 1000 * SR)
        end = min(n, pos + max(length, int(0.055 * SR))); count = end - pos
        t = np.arange(count) / SR
        rise = np.sin(np.linspace(0, np.pi, count)) ** 1.35
        # A moving low formant gives the tongue/body movement without a
        # bell-like resonance.  The coloured component supplies saliva-like
        # friction; both stay soft at onset.
        glide = formant * (0.84 + 0.18 * np.sin(2 * np.pi * rng.uniform(2.0, 5.0) * t + rng.uniform(0, np.pi)))
        body = np.sin(2 * np.pi * glide * t + 0.22 * np.sin(2 * np.pi * 6.0 * t))
        wet = _bandpass(pink_noise(count, rng), max(80, centroid * 0.055), min(10000, centroid * 2.25))
        saliva = _lowpass(rng.standard_normal(count), min(6800, max(1400, centroid * 2.0)))
        signal_part = (body * (0.034 + 0.035 * wetness) + wet * (0.055 + 0.15 * wetness) + saliva * 0.025 * wetness) * rise
        out[pos:end] += signal_part
        pos += int(rng.uniform(0.72, 1.26) / max(rate, 0.55) * SR)
    # Very quiet breath underneath makes the contact close and organic rather
    # than a series of isolated synthetic taps.
    bed = _bandpass(pink_noise(n, rng), max(90, centroid * 0.07), min(6500, centroid * 1.35))
    out += bed * air * 0.014
    return _lowpass(out, min(9500, max(2200, centroid * 2.25)))


def whisper_texture(duration: float, seed: int) -> np.ndarray:
    """Very soft, continuous breathy texture for a confirmed whisper trigger."""
    rng = _rng(seed); n = int(duration * SR)
    base = _bandpass(pink_noise(n, rng), 500, 5000)
    slow = 0.18 + 0.12 * np.sin(2 * np.pi * rng.uniform(0.18, 0.42) * np.arange(n) / SR + rng.uniform(0, np.pi))
    return _lowpass(base * slow, 5500)


def make_trigger(label: str, duration: float, params: dict, seed: int) -> np.ndarray:
    sound = _make_trigger(label, duration, params, seed)
    model = params.get("texture_model")
    if not model or len(sound) < 2048:
        return sound
    from scipy.signal import welch, firwin2, fftconvolve
    frequencies = np.asarray(model["frequencies"], dtype=float)
    target = np.asarray(model["power"], dtype=float)
    if frequencies.shape != target.shape or not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError("Ungültiges Trigger-Spektralmodell")
    freq, current = welch(sound, SR, nperseg=2048)
    current /= max(float(current.sum()), 1e-20)
    desired = np.interp(freq, frequencies, target)
    gain = np.clip(np.sqrt((desired + 1e-12) / (current + 1e-12)), 0.03, 30)
    kernel = firwin2(513, freq / (SR / 2), gain)
    sound = fftconvolve(sound, kernel, mode="same")
    if label in {"ear_licking", "ear_eating", "mouth_sounds", "brushing", "crinkle", "squishy"}:
        hop = max(1, int(SR * 0.01))
        count = (len(sound) + hop - 1) // hop
        padded = np.pad(sound, (0, count * hop - len(sound))).reshape(count, hop)
        envelope = np.sqrt(np.mean(padded ** 2, axis=1))
        ranks = np.argsort(np.argsort(envelope)) / max(count - 1, 1)
        quantiles = np.asarray(model["envelope_quantiles"], dtype=float)
        desired_envelope = np.interp(ranks, np.linspace(0, 1, len(quantiles)), quantiles)
        desired_envelope *= max(float(np.sqrt(np.mean(sound ** 2))), 1e-12)
        scale = np.clip(desired_envelope / np.maximum(envelope, 1e-9), 0.1, 10)
        sound *= np.interp(np.arange(len(sound)), np.arange(count) * hop, scale)
    return sound


def _make_trigger(label: str, duration: float, params: dict, seed: int) -> np.ndarray:
    """Erzeugt ein Mono-Signal fuer ein Segment. params kommt aus dem Stil-Profil (+ Session-Vorgaben)."""
    centroid = float(params.get("centroid", 2200)); rate = float(params.get("onset_rate", 2.0))
    if label == "tapping":
        material = params.get("material") or "wood"; recorded = float(params.get("decay_ms") or 0)
        decay_scale = float(np.clip(recorded / (MATERIALS[material][1] * 1000 * 1.15), 0.5, 2.5)) if recorded > 0 else 1.0     # 10-dB-Abklingzeit = 1,15 x Zeitkonstante                  # Abklingzeit wie im Original
        jitter = float(np.clip(float(params.get("rate_cv", 0.6)) * 0.4, 0.08, 0.5))                                            # Regelmaessigkeit wie im Original
        if material == "nails":
            decay_scale = min(decay_scale, 0.7)
        brightness = max(0.7, min(1.6, centroid / 2200))
        if material == "phone":
            rate *= 0.68
        return tapping(duration, max(rate, 1.0), material, min(brightness, 1.0) if material == "nails" else brightness, seed, jitter, decay_scale)
    if label == "brushing": return brushing(duration, centroid, max(rate, 0.35), seed)
    if label == "scratching": return scratching(duration, centroid, max(rate, 0.4), seed)
    if label == "breath": return breathing(duration, centroid, seed)
    if label == "crinkle": return crinkle(duration, max(rate, 0.25), centroid, seed)
    if label == "squishy": return squishy(duration, centroid, max(rate, 0.35), seed)
    if label == "mouth_sounds": return mouth_sound(duration, centroid, max(rate, 0.35), seed, 0.85)
    if label == "ear_licking": return ear_licking(duration, centroid, max(rate, 0.35), seed, params)
    if label == "ear_eating": return mouth_sound(duration, centroid, max(rate, 0.35), seed, 1.15)
    if label == "whispering": return whisper_texture(duration, seed)
    return np.zeros(int(duration * SR))


# ----------------------------------------------------------------------------------------------
# Binaurale Verraeumlichung (vereinfachtes Kugelkopf-Modell: Woodward-ITD + Kopfschatten-ILD)

HEAD_RADIUS, SOUND_SPEED = 0.0875, 343.0


def spatialize(mono: np.ndarray, azimuth: np.ndarray | float, distance: float = 0.3) -> np.ndarray:
    """azimuth in Grad (-90 links ... +90 rechts), entweder konstant oder pro Sample. -> (n, 2)"""
    n = len(mono)
    az = np.full(n, float(azimuth)) if np.isscalar(azimuth) else np.interp(np.arange(n), np.linspace(0, n - 1, len(azimuth)), azimuth)
    theta = np.deg2rad(np.clip(az, -90, 90))
    itd = HEAD_RADIUS / SOUND_SPEED * (np.abs(theta) + np.sin(np.abs(theta)))            # Sekunden Vorlauf fuers nahe Ohr
    delay_far = itd * SR
    index = np.arange(n)
    far = np.interp(index - delay_far, index, mono, left=0.0)                           # fraktionale Verzoegerung
    shadow = np.abs(np.sin(theta))                                                       # 0 = frontal, 1 = seitlich
    far_dull = _lowpass(far, 2200, 1)
    far = far * (1 - shadow * 0.8) + far_dull * shadow * 0.8 * 10 ** (-3 * shadow / 20)
    near = mono * (1 + 0.25 * shadow)
    proximity = 1.0 / max(distance / 0.3, 0.25) ** 0.6
    right_is_near = theta >= 0
    left = np.where(right_is_near, far, near); right = np.where(right_is_near, near, far)
    return np.stack([left, right], axis=1) * proximity


def azimuth_path(duration: float, mode: str, rng: np.random.Generator, start: float = 0.0) -> np.ndarray:
    """Bewegungsbahnen fuer die Schallquelle. Rueckgabe: Azimut-Kontrollpunkte (10 pro Sekunde)."""
    n = max(2, int(duration * 10)); t = np.linspace(0, duration, n)
    if mode == "left": return np.full(n, -70.0)
    if mode == "right": return np.full(n, 70.0)
    if mode == "center": return np.full(n, 0.0)
    if mode == "sweep": return np.linspace(-75, 75, n) * (1 if rng.random() < 0.5 else -1)
    if mode == "orbit": return 75 * np.sin(2 * np.pi * t / max(duration / rng.uniform(1, 3), 4) + rng.uniform(0, 6))
    if mode == "wander":
        walk = np.cumsum(rng.standard_normal(n)) * 6 + start
        return np.clip(walk, -80, 80)
    return np.full(n, start)


def whisperize(voice: np.ndarray, sr: int, amount: float = 1.0, seed: int = 0) -> np.ndarray:
    """Wandelt Sprache in Fluestern um: Spektralhuellkurve bleibt, harmonische Anregung wird durch Rauschen ersetzt."""
    from scipy.ndimage import uniform_filter1d
    rng = _rng(seed); n_fft, hop = 1024, 256
    f, _, Z = signal.stft(voice, sr, nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(Z)
    envelope = uniform_filter1d(mag, size=14, axis=0)            # ~350 Hz Glaettung entfernt die Obertonstruktur
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, Z.shape))
    _, whisper = signal.istft(envelope * phase, sr, nperseg=n_fft, noverlap=n_fft - hop)
    whisper = whisper[:len(voice)]
    whisper *= np.sqrt(np.mean(voice ** 2)) / (np.sqrt(np.mean(whisper ** 2)) + 1e-9)
    return amount * whisper + (1 - amount) * voice[:len(whisper)]


def relax(voice: np.ndarray, sr: int, amount: float = 0.5) -> np.ndarray:
    """Macht eine Stimme entspannter: leicht tiefer (bis -1,6 Halbtoene), weichere Hoehen, sanftere Spitzen. amount 0..1."""
    amount = float(max(0.0, min(1.0, amount)))
    if amount < 0.02 or len(voice) < sr // 5: return voice
    import librosa
    y = voice.astype(np.float32)
    y = librosa.effects.pitch_shift(y, sr=sr, n_steps=-1.6 * amount)
    soft = signal.sosfilt(signal.butter(1, 6500, btype="low", fs=sr, output="sos"), y)
    y = (1 - 0.4 * amount) * y + 0.4 * amount * soft
    # Sanfte Dynamik: langsamer Kompressor (Huellkurve ~20 ms) statt Verzerrung - Spitzen werden leiser, die Wellenform bleibt unverzerrt
    from scipy.ndimage import uniform_filter1d
    original_peak = float(np.max(np.abs(voice))) + 1e-9
    envelope = uniform_filter1d(np.abs(y), size=max(1, int(0.02 * sr)))
    threshold, ratio = 0.45 * original_peak, 1.5 + 2.5 * amount
    gain = np.where(envelope > threshold, (np.maximum(envelope, 1e-9) / threshold) ** (1 / ratio - 1), 1.0)
    y = y * uniform_filter1d(gain, size=max(1, int(0.01 * sr)))
    peak = float(np.max(np.abs(y)))
    if peak > original_peak: y = y * (original_peak / peak)
    return y.astype(np.float32)


def resample(x: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    if from_sr == to_sr: return x
    return signal.resample_poly(x, to_sr, from_sr)


def rms_db(x: np.ndarray) -> float: return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9))


def normalize_rms(x: np.ndarray, target_db: float, peak_db: float = -1.0) -> np.ndarray:
    gain = 10 ** ((target_db - rms_db(x)) / 20)
    out = x * gain; peak = np.max(np.abs(out)) + 1e-9
    limit = 10 ** (peak_db / 20)
    return out * (limit / peak) if peak > limit else out
