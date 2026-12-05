# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Erzeugt `data/ood_paired.csv` (vollständige 3er-Serien: neutral + medium + full desselben Satzes)."""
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
OUTPUT_CSV: Path = DATA_DIR / "ood_paired.csv"

INCLUDE_EXTENDED: bool = True

STRICT_MAP: dict[str, str] = {
    "angry": "Wut",
    "bored": "Langeweile",
    "disgusted": "Ekel",
    "afraid": "Angst",
    "happy": "Freude",
    "sad": "Trauer",
}
# Hinweis: 'crying' besitzt in basis-global-emotions nur 'neutral' + 'full' (kein 'medium')
# und entfällt daher automatisch bei der Prüfung auf vollständige 3er-Serien unten.
EXTENDED_MAP: dict[str, str] = {
    "excited": "Freude",
    "crying": "Trauer",
}


def format_row(
    row: Mapping[str, Any],
    target_emotion: str,
    steer_emotion: str,
    mapping_tier: str,
) -> dict[str, Any]:
    """Erstellt einen Eintrag für den gepaarten Intensitäts- und Rollenvergleich.

    Parameter:
        row: Quellzeile aus `annotations.csv`.
        target_emotion: Ziel-Emotion bei emotionalem Take (`medium`/`full`).
        steer_emotion: Ursprüngliche Steer-Emotion der Serie.
        mapping_tier: Zuordnungsebene (`strict` oder `extended`).

    Rückgabe:
        Formatierter Datensatz-Eintrag für `ood_paired.csv`.
    """
    is_neutral = row["intensity"] == "neutral"

    if not is_neutral:
        neutral_type = "not_neutral"
    elif row["steer"] == "bored":
        neutral_type = "unclassified_neutral" if has_emotional_text(row) else "concordant_neutral"
    else:
        neutral_type = "conflict_neutral"

    return {
        "path": str((WAV_DIR / row["wav_filename"]).resolve()),
        "emotion": "Neutral" if is_neutral else target_emotion,
        "speaker": row["speaker_id"],
        "gender": normalize_gender(row["gender"]),
        "text": row["given_line"],
        "original_steer": row["steer"],
        "original_intensity": row["intensity"],
        "neutral_type": neutral_type,
        "mapping_tier": mapping_tier,
        "steer_emotion": steer_emotion,
        "pair_id": row["series_id"],
        "take_role": "neutral" if is_neutral else "emotional",
        "series_id": row["series_id"],
        "recording_id": row["recording_id"],
        "nonverbal_cues": row["nonverbal_cues"],
        "duration_s": row["duration_s"],
        "nisqa_mos": row["nisqa_mos"],
        "nisqa_noise": row["nisqa_noise"],
        "age_band": row["age_band"],
        "situation": row["situation"],
    }


def main() -> None:
    """Gruppiert Aufnahmen nach `series_id`, prüft auf vollständige 3er-Takes und schreibt `ood_paired.csv`."""
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)

    paired_rows: list[dict[str, Any]] = []
    for _, group in df.groupby("series_id", sort=False):
        steer = group["steer"].iloc[0]

        if steer in STRICT_MAP:
            mapped_emotion, tier = STRICT_MAP[steer], "strict"
        elif INCLUDE_EXTENDED and steer in EXTENDED_MAP:
            mapped_emotion, tier = EXTENDED_MAP[steer], "extended"
        else:
            continue

        intensities = set(group["intensity"])
        has_neutral = "neutral" in intensities
        has_emotional = "full" in intensities and "medium" in intensities
        if not (has_neutral and has_emotional):
            continue

        for _, row in group.iterrows():
            paired_rows.append(format_row(row, mapped_emotion, mapped_emotion, tier))

    out_df = pd.DataFrame(paired_rows)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved {len(out_df)} paired rows ({out_df['pair_id'].nunique()} series) to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
