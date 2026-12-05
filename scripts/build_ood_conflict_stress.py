# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Erzeugt `data/ood_conflict_stress.csv` (neutrale Sprechweise bei emotionalem Text)."""
from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.ood_utils import has_emotional_text, normalize_gender  # noqa: E402

# --- 1. Konfiguration --------------------------------------------------------
DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"
INPUT_CSV: Path = DATA_DIR / "basis-global-emotions" / "annotations.csv"
WAV_DIR: Path = DATA_DIR / "basis-global-emotions" / "wavs"
OUTPUT_CSV: Path = DATA_DIR / "ood_conflict_stress.csv"

INCLUDE_EXTENDED: bool = True
REQUIRE_TEXT_MARKERS: bool = True  # Nutzt regelbasiertes has_emotional_text() (Cues, [...], '!' + Lexikon)

STRICT_CONFLICT_STEERS: dict[str, str] = {
    "angry": "Wut",
    "disgusted": "Ekel",
    "afraid": "Angst",
    "happy": "Freude",
    "sad": "Trauer",
}
EXTENDED_CONFLICT_STEERS: dict[str, str] = {
    "excited": "Freude",
    "crying": "Trauer",
}


def format_row(row: Mapping[str, Any], steer_emotion: str, mapping_tier: str) -> dict[str, Any]:
    """Erstellt einen Konflikt-Datensatz-Eintrag mit Ziel-Emotion `'Neutral'`.

    Parameter:
        row: Quellzeile aus `annotations.csv`.
        steer_emotion: Durch Text/Steer nahegelegte Ziel-Emotion (Störgröße für Linguistik).
        mapping_tier: Zuordnungsebene (`strict` oder `extended`).

    Rückgabe:
        Formatierter Datensatz-Eintrag für `ood_conflict_stress.csv`.
    """
    return {
        "path": str((WAV_DIR / row["wav_filename"]).resolve()),
        "emotion": "Neutral",
        "speaker": row["speaker_id"],
        "gender": normalize_gender(row["gender"]),
        "text": row["given_line"],
        "original_steer": row["steer"],
        "original_intensity": row["intensity"],
        "neutral_type": "conflict_neutral",
        "mapping_tier": mapping_tier,
        "steer_emotion": steer_emotion,
        "series_id": row["series_id"],
        "recording_id": row["recording_id"],
        "nonverbal_cues": row["nonverbal_cues"],
        "has_text_markers": has_emotional_text(row),
        "duration_s": row["duration_s"],
        "nisqa_mos": row["nisqa_mos"],
        "nisqa_noise": row["nisqa_noise"],
        "age_band": row["age_band"],
        "situation": row["situation"],
    }


def main() -> None:
    """Filtert neutral gesprochene Aufnahmen mit emotionalem Text und schreibt `ood_conflict_stress.csv`."""
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)

    conflict_rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        # Muss neutral eingesprochen sein; optional Prüfung auf explizite Textmarker
        if row["intensity"] != "neutral":
            continue
        if REQUIRE_TEXT_MARKERS and not has_emotional_text(row):
            continue

        steer = row["steer"]
        if steer in STRICT_CONFLICT_STEERS:
            conflict_rows.append(format_row(row, STRICT_CONFLICT_STEERS[steer], "strict"))
        elif INCLUDE_EXTENDED and steer in EXTENDED_CONFLICT_STEERS:
            conflict_rows.append(format_row(row, EXTENDED_CONFLICT_STEERS[steer], "extended"))

    out_df = pd.DataFrame(conflict_rows)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved {len(out_df)} conflict rows to {OUTPUT_CSV}")
    print(out_df["original_steer"].value_counts().to_string())


if __name__ == "__main__":
    main()
