"""Fluester-Skripte: lokales LLM (llama.cpp) falls erreichbar, sonst Textbausteine."""
from __future__ import annotations

import json
import random
from urllib.request import Request, urlopen

from .config import Config

FALLBACK = {
    "en": {"intro": "Hello, settle in. This is a quiet moment just for you.", "body": ["Take one slow breath and let the room become softer.", "There is nothing to follow now; let each sound arrive and fade.", "Stay with the gentle rhythm for a little while.", "Let your shoulders become heavy and your thoughts pass by.", "The space is calm, and there is no need to hurry.", "Notice the soft distance between the left and right side."], "outro": "We can leave the rest in silence now. Sleep well."},
    "de": {"intro": "Hallo, komm in Ruhe an. Dieser Moment ist nur für dich.", "body": ["Atme einmal langsam ein, und lass den Raum weicher werden.", "Du musst nichts verfolgen. Lass jedes Geräusch kommen und wieder gehen.", "Bleib noch einen Moment bei diesem sanften Rhythmus.", "Lass die Schultern schwer werden und die Gedanken vorbeiziehen.", "Hier ist alles ruhig, und es gibt keine Eile.", "Nimm wahr, wie die Klänge langsam von links nach rechts wandern."], "outro": "Den Rest lassen wir jetzt in Stille ausklingen. Schlaf gut."},
}


def write_lines(config: Config, count: int, language: str, theme: str, words: int, style_words: list[str], seed: int, persona: dict | None = None) -> tuple[list[str], str]:
    """-> (Zeilen, quelle) mit quelle in {'llm','fallback'}"""
    base = config.get("llm", "base_url")
    if base and config.get("llm", "enabled", True):
        prompt = (f"Write {count} calm, varied ASMR lines in language '{language}' for a relaxation video. "
                  f"Theme: {theme or 'relaxing, sleepy triggers'}. Each line about {words} words (2-4 sentences), soothing, no emojis, no stage directions. "
                  "The first line is a single brief welcome; do not greet again. Every later line must use distinct wording and avoid repeating reassurance phrases. "
                  f"Style hints (frequent words from the genre, use sparingly): {', '.join(style_words[:12]) or 'none'}. "
                  + (f"Speaker personality: {persona.get('personality')}. Occasionally use phrases like: {'; '.join(persona.get('catchphrases', [])[:4])}. " if persona and persona.get("personality") else "")
                  + "Return ONLY a JSON array of strings.")
        try:
            body = json.dumps({"model": "local", "messages": [{"role": "user", "content": prompt}], "stream": False, "seed": seed, "temperature": 0.8,
                               "chat_template_kwargs": {"enable_thinking": False}}).encode()
            with urlopen(Request(base.rstrip("/") + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}),
                         timeout=float(config.get("llm", "timeout_seconds", 300))) as response:
                text = json.loads(response.read())["choices"][0]["message"]["content"]
            start, end = text.find("["), text.rfind("]")
            lines = [str(x).strip() for x in json.loads(text[start:end + 1]) if str(x).strip()]
            if len(lines) >= max(2, count // 2): return lines[:count], "llm"
        except Exception:  # noqa: BLE001 - LLM optional
            pass
    pool = FALLBACK.get(language, FALLBACK["en"]); rng = random.Random(seed)
    if count <= 0: return [], "fallback"
    body = list(pool["body"]); rng.shuffle(body)
    lines = [pool["intro"]]
    while len(lines) < max(1, count - 1):
        lines.extend(body)
        rng.shuffle(body)
    if count > 2: lines.append(pool["outro"])
    return lines[:count], "fallback"
