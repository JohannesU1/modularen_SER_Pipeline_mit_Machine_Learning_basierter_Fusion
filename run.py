#!/usr/bin/env python3
"""Lauffähiges CLI-Programm: Emotionserkennung auf einer Audiodatei (simuliertes Streaming).

Voraussetzung: Trainierte Modelle in `models/` (Standard: `models/ref_01_baseline` bzw.
`python -m training.train`).
Aufruf:
  python run.py AUDIO.wav [--model-dir models/ref_07_ood_ling] [--disable linguistic] [--details]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ser import config as C
from ser.modules import PARALINGUISTIC
from ser.pipeline import SERPipeline, decide_all
from ser.preprocessing import load_audio


def _default_hop_for_model(model_dir: Path) -> float | None:
    """Liest optional `hop_sec` aus `model_config.json` des gewählten Modellordners."""
    cfg_path = model_dir / "model_config.json"
    if not cfg_path.is_file():
        return None
    try:
        meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        hop = meta.get("hop_sec")
        return float(hop) if hop is not None else None
    except Exception:
        return None


def main() -> None:
    """Parst CLI-Argumente, streamt die Audiodatei segmentweise und gibt das Ergebnis aus."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="Pfad zur Audiodatei (wav, flac, ...)")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=C.MODEL_DIR,
        help="Ordner mit trainierten Modellen (Standard: models/, Fallback auf models/ref_01_baseline)",
    )
    ap.add_argument(
        "--disable",
        nargs="*",
        default=[],
        choices=[*PARALINGUISTIC, "linguistic"],
        help="Einzelne Module für den Lauf deaktivieren",
    )
    ap.add_argument(
        "--hop",
        type=float,
        default=None,
        help="Hop-Länge in s (Standard: aus model_config.json oder C.HOP_SEC)",
    )
    ap.add_argument("--details", action="store_true", help="Top-Emotion je paralinguistischem Modul anzeigen")
    args = ap.parse_args()

    pipe = SERPipeline(model_dir=args.model_dir, disabled=args.disable)
    hop_sec = args.hop if args.hop is not None else _default_hop_for_model(pipe.model_dir)
    results = []
    print(f"{'Zeit':>6}  {'Emotion':<11} Konf.")
    for r in pipe.stream(load_audio(args.audio), hop_sec=hop_sec):
        results.append(r)
        line = f"{r['t']:5.3f}s  {r['emotion']:<11} {r['proba'].max():.4f}"
        if args.details:
            line += "  | " + "  ".join(
                f"{n}: {C.LABELS[p.argmax()]}"
                for n, p in r["modules"].items()
                if n in PARALINGUISTIC
            )
        print(line)

    if not results:
        print("Keine Sprache erkannt.")
        return

    print(f"\nGesamt über {len(results)} Segmente:")
    for rule, (emotion, proba) in decide_all(results).items():
        extra = f"  [{', '.join(r['emotion'] for r in results[-5:])}]" if rule == "last5" else ""
        print(f"  {rule:<7} {emotion:<11} ({proba.max():.2f}){extra}")


if __name__ == "__main__":
    main()
