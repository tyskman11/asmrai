"""ComfyUI bei Bedarf starten: ist die API nicht erreichbar, wird die portable Installation (comfyui.root) gestartet und abgewartet."""
from __future__ import annotations

import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .config import Config

_child: subprocess.Popen | None = None


def api_url(config: Config) -> str:
    """Return only a real local ComfyUI endpoint, never a reverse-proxy path.

    The NAS access proxy can rewrite absolute-looking values in a served file.
    A rewritten `/access/...` value may answer HTML with HTTP 200 and used to be
    mistaken for ComfyUI readiness, before `/prompt` then failed with HTTP 400.
    """
    value = str(config.get("comfyui", "api_url", "http://127.0.0.1:8189")).strip().rstrip("/")
    parts = urlsplit(value)
    if parts.scheme in {"http", "https"} and parts.hostname in {"127.0.0.1", "localhost", "::1"}:
        return value
    return "http://127.0.0.1:8189"


def local_env() -> dict[str, str]:
    """Caches und Temp-Dateien im Projekt (runtime/cache) statt im Benutzerprofil - ComfyUI laeuft dadurch auch portabel."""
    base = Path(__file__).resolve().parents[2] / "runtime" / "cache"; env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    for name, sub in (("HF_HOME", "huggingface"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"), ("PIP_CACHE_DIR", "pip"), ("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp")):
        (base / sub).mkdir(parents=True, exist_ok=True); env[name] = str(base / sub)
    return env


def port_open(url: str, timeout: float = 1.0) -> bool:
    """Nimmt ComfyUI Verbindungen an? (auch wenn es unter Last gerade zu langsam antwortet)"""
    parts = urlsplit(url)
    try:
        with socket.create_connection((parts.hostname or "127.0.0.1", parts.port or 80), timeout=timeout): return True
    except OSError:
        return False


def state(url: str, timeout: float = 5.0) -> str:
    """'laeuft' (API antwortet), 'antwortet langsam' (Port offen, Antwort kommt spaeter - z. B. beim Laden/Rendern) oder 'startet (lädt noch)' (Prozess laeuft, Port noch zu) oder 'nicht erreichbar'."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/system_stats", timeout=timeout) as response:
            # A proxy HTML page is not an API health response.
            if "application/json" not in response.headers.get("Content-Type", "").lower(): raise ValueError("keine ComfyUI-JSON-Antwort")
            return "laeuft"
    except Exception:  # noqa: BLE001
        if port_open(url): return "antwortet langsam"
        return "startet (lädt noch)" if launch_in_progress() else "nicht erreichbar"


def is_running(config: Config, timeout: float = 5.0) -> bool:
    """Laeuft ComfyUI? Ein offener Port zaehlt auch dann, wenn die API gerade langsam antwortet - dann nie ein zweites starten."""
    return state(api_url(config), timeout) in ("laeuft", "antwortet langsam")


def launch_in_progress() -> bool:
    """True, solange irgendein ComfyUI-main.py-Prozess existiert (z. B. von SeriesAI gestartet und noch am Hochfahren) - dann nie ein zweites starten."""
    if os.name != "nt":
        try:
            return subprocess.run(["pgrep", "-f", "ComfyUI/main.py"], capture_output=True, timeout=5).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(@(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '*ComfyUI*main.py*' })).Count"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out.isdigit() and int(out) > 0
    except (OSError, subprocess.SubprocessError):
        return False


def command(config: Config) -> tuple[list[str], Path] | None:
    """(Kommando, Arbeitsordner) der portablen Installation oder None, wenn sie nicht gefunden wird."""
    configured = config.path("comfyui", "root", "../00 - DO NOT LIST/ComfyUI_windows_portable/ComfyUI")
    root = configured.parent if configured else None
    if os.name != "nt":
        # The NAS uses SeriesAI's one shared Linux installation.  The old
        # Windows portable path is intentionally retained for local PCs.
        root = Path(__file__).resolve().parents[3] / "ComfyUI"
        python = root / ".nas-runtime" / ".venv" / "bin" / "python"
        main = root / "ComfyUI" / "main.py"
        if not python.exists() or not main.exists(): return None
        port = urlsplit(api_url(config)).port or 8189
        vram = config.get("comfyui", "vram_mode", "lowvram"); reserve = str(config.get("comfyui", "reserve_vram", 1))
        args = ["--disable-auto-launch", "--listen", "127.0.0.1", "--port", str(port)]
        if vram in ("lowvram", "normalvram", "highvram"): args += [f"--{vram}", "--reserve-vram", reserve]
        return [str(python), "ComfyUI/main.py", *args], root
    if root is None: return None
    python = root / "python_embeded" / "python.exe"
    if not python.exists() or not (root / "ComfyUI" / "main.py").exists(): return None
    vram = config.get("comfyui", "vram_mode", "lowvram"); reserve = str(config.get("comfyui", "reserve_vram", 1))
    args = ["--windows-standalone-build", "--disable-auto-launch"]      # ohne Manager: der braucht pip/uv, das die portable Installation nicht hat (sonst Absturz beim Start)
    if vram in ("lowvram", "normalvram", "highvram"): args += [f"--{vram}", "--reserve-vram", reserve]
    return [str(python), "-s", "ComfyUI/main.py", *args], root


def api_ready(config: Config, timeout: float = 5.0) -> bool:
    """True only when ComfyUI can answer API calls; an open loading port is not enough for rendering."""
    return state(api_url(config), timeout) == "laeuft"


def ensure_running(config: Config, log=print, check=None, wait_seconds: float | None = None) -> None:
    """Wait (and periodically retry a local launch) until ComfyUI's API is genuinely ready.

    A render job must not become an error merely because ComfyUI is still
    downloading models, loading them, or was started later by the user.  The
    caller may cancel the wait through ``check``.  A positive ``wait_seconds``
    is an explicit opt-in safety limit; the default is to wait indefinitely.
    """
    global _child
    poll = max(2.0, float(config.get("comfyui", "startup_poll_seconds", 5)))
    retry = max(15.0, float(config.get("comfyui", "startup_retry_seconds", 60)))
    limit = wait_seconds if wait_seconds is not None else float(config.get("comfyui", "startup_wait_seconds", 0))
    deadline = time.monotonic() + limit if limit and limit > 0 else None
    next_launch, next_note = 0.0, 0.0
    while True:
        if check: check()
        if api_ready(config, 2):
            log("ComfyUI bereit – Rendering beginnt."); return
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            raise TimeoutError(f"ComfyUI war nach {int(limit)} s noch nicht bereit.")
        if now >= next_launch:
            if _child is not None and _child.poll() is not None:
                log(f"ComfyUI-Startprozess endete (Code {_child.returncode}); neuer Versuch folgt.")
                _child = None
            if (_child is not None and _child.poll() is None) or launch_in_progress():
                pass
            else:
                found = command(config)
                if found is None:
                    # On the NAS ComfyUI may be operated independently.  Keep
                    # the job queued here rather than failing it.
                    log("ComfyUI noch nicht erreichbar; warte auf den unabhängigen ComfyUI-Dienst ...")
                else:
                    cmd, cwd = found
                    log(f"ComfyUI nicht erreichbar – starte {cwd} ...")
                    logfile = config.path("paths", "data", "data").parent / "logs" / "comfyui.log"; logfile.parent.mkdir(parents=True, exist_ok=True)
                    _child = subprocess.Popen(cmd, cwd=cwd, stdout=open(logfile, "ab"), stderr=subprocess.STDOUT, env=local_env(),
                                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            next_launch = now + retry
        if now >= next_note:
            log("Warte auf ComfyUI-API; der Renderjob startet automatisch, sobald sie bereit ist ...")
            next_note = now + 30
        time.sleep(poll)
