# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Erzeugt `data/ood_concordant.csv` (emotionale Clips sowie echt neutrale Aufnahmen)."""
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
OUTPUT_CSV: Path = DATA_DIR / "ood_concordant.csv"

INCLUDE_EXTENDED: bool = True
NEUTRAL_SAMPLE_SIZE: int = 35  # Orientiert an den größten Strict-Klassen (Wut/Freude je 34) bzw. Ø Extended (31)
SEED: int = 42

STRICT_MAP: dict[str, str] = {
    "angry": "Wut",
    "bored": "Langeweile",
    "disgusted": "Ekel",
    "afraid": "Angst",
    "happy": "Freude",
    "sad": "Trauer",
}
EXTENDED_MAP: dict[str, str] = {
    "excited": "Freude",
    "crying": "Trauer",
}

# Prioritätsstufen für echt neutrale Kandidaten (müssen zusätzlich `has_emotional_text` bestehen)
TIER_A_STEERS: list[str] = ["calm", "soothing", "bored"]
TIER_B_STEERS: list[str] = ["hesitant", "apologetic", "curious", "confused", "nostalgic", "mumbling"]
EXCLUDED_NEUTRAL_STEERS: list[str] = [
    "angry", "happy", "afraid", "disgusted", "sad", "excited", "crying",
    "screaming", "shouting", "frustrated", "laughing", "dramatic",
    "whispering", "singing",
]


def format_row(
    row: Mapping[str, Any],
    emotion: str,
    neutral_type: str,
    mapping_tier: str,
    neutral_tier: str = "",
) -> dict[str, Any]:
    """Erstellt ein bereinigtes Ausgabe-Dictionary mit Pflicht- und Analyse-Spalten.

    Parameter:
        row: Quellzeile aus `annotations.csv`.
        emotion: Ziel-Emotionslabel gemäß `C.LABELS`.
        neutral_type: Kategorie des Neutralitätsstatus (`not_neutral` / `concordant_neutral`).
        mapping_tier: Zuordnungsebene (`strict` oder `extended`).
        neutral_tier: Optionale Prioritätsstufe (`A`, `B`, `C`) bei neutralen Aufnahmen.

    Rückgabe:
        Formatierter Datensatz-Eintrag für die OOD-CSV.
    """
    return {
        "path": str((WAV_DIR / row["wav_filename"]).resolve()),
        "emotion": emotion,
        "speaker": row["speaker_id"],
        "gender": normalize_gender(row["gender"]),
        "text": row["given_line"],
        "original_steer": row["steer"],
        "original_intensity": row["intensity"],
        "neutral_type": neutral_type,
        "mapping_tier": mapping_tier,
        "neutral_tier": neutral_tier,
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
    """Filtert emotionale sowie echt neutrale Aufnahmen und speichert `ood_concordant.csv`."""
    df = pd.read_csv(INPUT_CSV, dtype=str, keep_default_na=False)

    # --- 2. Emotionale Aufnahmen sammeln (Intensität full / medium) ----------
    emotional_rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        if row["intensity"] not in ("full", "medium"):
            continue

        steer = row["steer"]
        if steer in STRICT_MAP:
            emotional_rows.append(format_row(row, STRICT_MAP[steer], "not_neutral", "strict"))
        elif INCLUDE_EXTENDED and steer in EXTENDED_MAP:
            emotional_rows.append(format_row(row, EXTENDED_MAP[steer], "not_neutral", "extended"))

    # --- 3. Echt neutrale Kandidaten sammeln (Priorität A -> B -> C) ---------
    tier_a: list[dict[str, Any]] = []
    tier_b: list[dict[str, Any]] = []
    tier_c: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        if row["intensity"] != "neutral":
            continue
        if has_emotional_text(row):
            continue

        steer = row["steer"]
        if steer in EXCLUDED_NEUTRAL_STEERS:
            continue

        if steer in TIER_A_STEERS:
            tier_a.append(format_row(row, "Neutral", "concordant_neutral", "strict", "A"))
        elif steer in TIER_B_STEERS:
            tier_b.append(format_row(row, "Neutral", "concordant_neutral", "strict", "B"))
        else:
            tier_c.append(format_row(row, "Neutral", "concordant_neutral", "strict", "C"))

    # Bis zu NEUTRAL_SAMPLE_SIZE in Prioritätsreihenfolge A -> B -> C ziehen (einzigartige Sätze bevorzugen)
    neutral_rows: list[dict[str, Any]] = []
    for tier_list in (tier_a, tier_b, tier_c):
        needed = NEUTRAL_SAMPLE_SIZE - len(neutral_rows)
        if needed <= 0 or not tier_list:
            continue
        tier_df = pd.DataFrame(tier_list)
        if len(tier_df) > needed:
            unique_df = tier_df.drop_duplicates(subset=["text"])
            if len(unique_df) >= needed:
                tier_df = unique_df.sample(n=needed, random_state=SEED)
            else:
                rest_df = tier_df.drop(index=unique_df.index).sample(n=needed - len(unique_df), random_state=SEED)
                tier_df = pd.concat([unique_df, rest_df], ignore_index=True)
        neutral_rows.extend(tier_df.to_dict("records"))

    # --- 4. Ergebnis speichern -----------------------------------------------
    out_df = pd.DataFrame(emotional_rows + neutral_rows)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved {len(out_df)} rows to {OUTPUT_CSV}")
    print(out_df["emotion"].value_counts().to_string())
    neut_tiers = out_df[out_df["emotion"] == "Neutral"]["neutral_tier"].value_counts().to_dict()
    print(f"Neutral tiers: {neut_tiers}")


if __name__ == "__main__":
    main()
