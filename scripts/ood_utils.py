# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Gemeinsame regelbasierte Textfilter- und Hilfsfunktionen für die OOD-Build-Skripte.

Bewusst rein regelbasiert (ohne Aufruf des Sentiment-Modells der Pipeline), um
Zirkelschlüsse bzw. einen Selektions-Bias gegenüber dem evaluierten Linguistik-Modul
auszuschließen.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# Stark valenzbehaftete / emotionale Wortstämme und Wendungen für deutsche Dialogzeilen,
# die auch ohne Ausrufezeichen ('!') oder Regieanweisungen ('[...]') eindeutig emotional sind.
EMOTIONAL_PATTERNS: list[str] = [
    # Trauer, Schmerz, Verlust, Weinen, Verzweiflung
    r"\bherz\s+zerbr",
    r"zerreißt\s+mir\s+das\s+herz",
    r"bricht\s+mir\s+das\s+herz",
    r"\bheul\w*",
    r"\bgeweint\b",
    r"\bwein\w*",
    r"\btränen\w*",
    r"\bverzweif\w*",
    r"am\s+boden\s+zerstört",
    r"kein\s+licht\s+mehr",
    r"schwere\s+zeit",
    r"\btot\b",
    r"\btod\b",
    r"\btote[nr]?\b",
    r"\bleiche\w*",
    r"\bschlacht\w*",
    r"am\s+ende\b",
    r"\babführ\w*",
    r"\bfehlt\s+mir\b",
    r"kind\s+verloren",
    r"nicht\s+wieder\s+aufgetaucht",
    r"\bfertiggemacht\b",
    r"endgültige\s+ende",
    r"zwischen\s+uns\s+ist\s+es\s+vorbei",
    r"kein\s+wir\s+mehr",
    # Wut, Ekel, Frust, Streit, Beleidigung
    r"\bkotzen\b",
    r"\bwiderlich\w*",
    r"\bekelhaft\w*",
    r"\bigitt\b",
    r"\bgestank\b",
    r"halt\s+das\s+nicht\s+aus",
    r"\briesenfehler\b",
    r"\bwütend\w*",
    r"\bärger\w*",
    r"\bzoff\b",
    r"\b(?:ge)?prügel\w*",
    r"\bauseinandersetzung\w*",
    r"\bidiot\w*",
    r"so\s+eine\s+null",
    r"\blüge\w*",
    r"\buntergehen\b",
    r"vor\s+den\s+kopf\s+gestoßen",
    r"\bmist\b",
    r"\bmies\b",
    r"\bkiller\b",
    r"\beinbruch\b",
    # Angst, Panik, Bedrohung
    r"\bpanik\w*",
    r"\bfurcht\w*",
    r"\bverstört\w*",
    r"\bangst\b",
    r"keine\s+luft\s+mehr",
    r"brust\s+zerschlagen",
    r"\bgeschnappt\b",
    # Starke Reue, Entschuldigung, Scham, Verletzung
    r"tut\s+mir\s+(?:echt\s+|wirklich\s+|sehr\s+)?leid",
    r"\bverzeih\w*",
    r"\bunverzeih\w*",
    r"\bentschuldig\w*",
    r"\bschäm\w*",
    r"\bscham\b",
    r"\bnarben\b",
    r"\btrennung\b",
    r"\bverletz\w*",
    r"\bverschlucken\b",
    # Starke Euphorie, Begeisterung, Romantik
    r"\bwahnsinn\w*",
    r"\bhammer\b",
    r"\btraumhaft\w*",
    r"\bfantastisch\w*",
    r"\briesengroß\w*",
    r"\bluxus\b",
    r"\bmega\b",
    r"\bgenial\w*",
    r"\bsuper\b",
    r"\bknaller\b",
    r"\babgeräumt\b",
    r"\bheftiger\b",
    r"\bwegfegen\b",
    r"\bplattgemacht\b",
    r"\bverrückt\w*",
    r"\bverliebt\w*",
    r"so\s+glücklich",
    r"gefühl\s+von\s+freiheit",
    r"frei\s+zu\s+sein",
    r"je\s+trennen",
    r"um\s+den\s+verstand",
    r"\bgelacht\b",
    r"\bkichern\b",
]

EMOTIONAL_TEXT_RE: re.Pattern[str] = re.compile("|".join(EMOTIONAL_PATTERNS), flags=re.IGNORECASE)


def has_emotional_text(row: Mapping[str, Any]) -> bool:
    """Prüft regelbasiert auf nonverbale Cues, `[Regieanweisungen]`, `'!'` oder emotionale Schlüsselwörter.

    Parameter:
        row: Datensatzzeile mit mindestens `given_line` und `nonverbal_cues`.

    Rückgabe:
        `True`, falls ein expliziter emotionaler Textmarker erkannt wurde.
    """
    text = str(row["given_line"])
    cues = str(row["nonverbal_cues"]).strip()
    has_cues = cues != "[]" and cues != ""
    has_brackets = "[" in text and "]" in text
    has_exclamation = "!" in text
    has_keywords = bool(EMOTIONAL_TEXT_RE.search(text))
    return has_cues or has_brackets or has_exclamation or has_keywords


def normalize_gender(raw: Any) -> str:
    """Mappt `'male'` / `'female'` (`basis-global-emotions`) auf `'m'` / `'f'` (Emo-DB-Konvention).

    Parameter:
        raw: Ursprünglicher Geschlechtswert aus der Metadatentabelle.

    Rückgabe:
        Normalisiertes Kürzel (`'m'`, `'f'` oder bereinigter Rohstring).
    """
    g = str(raw).strip().lower()
    return "m" if g == "male" else ("f" if g == "female" else g)
