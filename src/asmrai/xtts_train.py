"""Langlebiger, nicht interaktiver XTTS-Fine-Tuning-Einstieg.

Dieses Modul verwendet bewusst die mit Coqui-TTS ausgelieferte XTTS-Referenz-
Implementierung.  Es ist ein separater Prozess, damit ein sehr langer CPU-Lauf
den Webserver nicht blockiert und sein vollständiges Protokoll erhalten bleibt.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path


def finish_model(output, dataset, run_path, config, vocab, speaker_ref, language, epochs):
    """Publish the manifest only after all inference files are available."""
    for source, name in ((config, "config.json"), (vocab, "vocab.json")):
        destination = run_path / name
        if Path(source).resolve() != destination.resolve():
            shutil.copyfile(source, destination)
    files = [run_path / "best_model.pth", run_path / "config.json", run_path / "vocab.json", Path(speaker_ref)]
    if not all(path.is_file() and path.stat().st_size for path in files):
        raise FileNotFoundError("XTTS-Abschluss: Modell, Konfiguration, Vokabular oder Referenz fehlt.")
    manifest = {
        "state": "ready", "created": time.time(), "dataset": str(dataset),
        "checkpoint": str(files[0]), "config": str(files[1]), "vocab": str(files[2]),
        "speaker_reference": str(files[3]), "language": language, "epochs": epochs,
    }
    temporary = output / "asmrai_xtts_model.json.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output / "asmrai_xtts_model.json")
    print("ASMRAI_XTTS_TRAINING_READY=" + json.dumps(manifest, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ASMRAI XTTS Fine-Tuning")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--finish-run", help="Vorhandenen abgeschlossenen Trainingslauf registrieren")
    args = parser.parse_args()

    dataset, output = Path(args.dataset).resolve(), Path(args.output).resolve()
    train_csv, eval_csv = dataset / "metadata_train.csv", dataset / "metadata_eval.csv"
    if not train_csv.is_file() or not eval_csv.is_file():
        raise FileNotFoundError("XTTS-Datensatz unvollständig: metadata_train.csv oder metadata_eval.csv fehlt.")
    output.mkdir(parents=True, exist_ok=True)

    if args.finish_run:
        run_path = Path(args.finish_run).resolve()
        if output not in run_path.parents:
            raise ValueError("Trainingslauf liegt außerhalb des Modellordners.")
        with train_csv.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="|"))
        reference = max(rows, key=lambda row: len(row["text"].split()))["audio_file"]
        speaker_ref = Path(reference)
        if not speaker_ref.is_absolute():
            speaker_ref = dataset / speaker_ref
        originals = output / "run" / "training" / "XTTS_v2.0_original_model_files"
        finish_model(output, dataset, run_path, originals / "config.json", originals / "vocab.json", speaker_ref, args.language, args.epochs)
        return

    # This is the maintained recipe shipped by the installed Coqui-TTS version.
    # It also fetches only the two public XTTS training auxiliaries when they are
    # not already in the local model cache.
    from TTS.demos.xtts_ft_demo.utils.gpt_train import train_gpt

    config, _base_checkpoint, vocab, run_path, speaker_ref = train_gpt(
        args.language, args.epochs, 1, 8, str(train_csv), str(eval_csv),
        output_path=str(output), max_audio_length=int(10.5 * 22050),
    )
    run_path = Path(run_path)
    best = run_path / "best_model.pth"
    if not best.is_file():
        raise FileNotFoundError(f"XTTS-Training endete ohne best_model.pth: {run_path}")
    finish_model(output, dataset, run_path, config, vocab, speaker_ref, args.language, args.epochs)


if __name__ == "__main__":
    main()
