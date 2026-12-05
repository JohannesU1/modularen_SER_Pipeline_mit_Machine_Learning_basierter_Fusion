"""Basisklasse der paralinguistischen Klassifikatoren (Prosodie, Spektral, Voice Quality).

Jede Unterklasse definiert lediglich ihre Regex-Merkmalsmuster (`features`), die
Hyperparameter-Varianten (`VARIANTS`) und den zugrunde liegenden scikit-learn-Schätzer
(`build_model()`). Merkmalsauswahl, Training, Klassenausrichtung auf `C.LABELS` sowie
Speichern/Laden sind hier einheitlich implementiert.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .. import config as C

# Kurz-Aliasse für CLI- und Konfigurations-Varianten
VARIANT_ALIASES: dict[str, str] = {
    "optimum": "cv_optimum",
    "opt": "cv_optimum",
    "konserv": "konservativ",
    "expr": "expressiv",
}


def normalize_variant(variant: str | None, default: str = "cv_optimum") -> str:
    """Löst Varianten-Aliasse (z. B. `'optimum'` -> `'cv_optimum'`) einheitlich auf.

    Parameter:
        variant: Gewünschter Variantenname oder Alias (`None` verwendet `default`).
        default: Rückfallwert bei `variant is None`.

    Rückgabe:
        Normalisierter Variantenname.
    """
    if variant is None:
        return default
    return VARIANT_ALIASES.get(str(variant).strip().lower(), str(variant))


def align_proba(model: Any, p: np.ndarray) -> np.ndarray:
    """Ordnet `predict_proba`-Spalten auf die feste Reihenfolge `C.LABELS` zu.

    Fehlende Klassen im Trainings-Split erhalten die Wahrscheinlichkeit `0.0`.

    Parameter:
        model: Trainierter Klassifikator mit Attribut `classes_`.
        p: Wahrscheinlichkeitsmatrix der Form `(n_samples, len(model.classes_))`.

    Rückgabe:
        Ausgerichtete Matrix der Form `(n_samples, len(C.LABELS))`.
    """
    out = np.zeros((len(p), len(C.LABELS)))
    out[:, [C.LABELS.index(c) for c in model.classes_]] = p
    return out


class BaseModule:
    """Abstrakte Basisklasse für ein paralinguistisches SER-Teilmodul."""

    name: str = "base"
    features: list[str] = []           # Regex-Muster (Match am Spaltenanfang) für die Modulmerkmale
    VARIANTS: dict[str, dict[str, Any]] = {}  # Hyperparameter-Presets: konservativ / cv_optimum / expressiv
    DEFAULT_VARIANT: str = "cv_optimum"

    def __init__(self, variant: str | None = None) -> None:
        """Initialisiert das Modul mit der gewählten Hyperparameter-Variante.

        Parameter:
            variant: Name oder Alias der Variante (Standard: `DEFAULT_VARIANT`).
        """
        self.variant: str = normalize_variant(variant, self.DEFAULT_VARIANT)
        if self.VARIANTS and self.variant not in self.VARIANTS:
            raise ValueError(f"{self.name}: unbekannte Variante '{self.variant}', erlaubt: {list(self.VARIANTS)}")
        self.model: Any = self.build_model()
        self.columns: list[str] | None = None  # Beim Training fixierte Spaltennamen für konsistente Inferenz

    @property
    def params(self) -> dict[str, Any]:
        """Liefert das Hyperparameter-Dictionary der aktivierten Variante."""
        return dict(self.VARIANTS.get(self.variant, {}))

    def build_model(self) -> Any:
        """Erzeugt den untrainierten scikit-learn-Klassifikator des Teilmoduls."""
        raise NotImplementedError

    def select(self, df: pd.DataFrame) -> np.ndarray:
        """Wählt die modulspezifischen Merkmalsspalten aus `df` aus und ersetzt NaN/Inf.

        Beim ersten Aufruf (im Training) werden die gematchten Spaltennamen gespeichert,
        sodass zur Laufzeit exakt dieselbe Spaltenreihenfolge verwendet wird.

        Parameter:
            df: Segment-Feature-Tabelle.

        Rückgabe:
            Numerische Feature-Matrix der Form `(n_segmente, n_features)`.
        """
        if self.columns is None:
            pattern = re.compile("|".join(self.features))
            self.columns = [c for c in df.columns if pattern.match(c)]
        return np.nan_to_num(df[self.columns].to_numpy(dtype=float))

    def fit(self, df: pd.DataFrame, y: Any) -> BaseModule:
        """Trainiert das Teilmodul auf der Feature-Tabelle `df` und den Ziel-Labels `y`.

        Parameter:
            df: Trainings-Feature-Tabelle.
            y: Ziel-Emotionslabels passend zu den Zeilen von `df`.

        Rückgabe:
            Trainierte Modulinstanz (`self`).
        """
        self.columns = None
        self.model.fit(self.select(df), np.asarray(y))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Berechnet ausgerichtete Klassenkonfidenzen der Form `(n_segmente, len(C.LABELS))`.

        Parameter:
            df: Feature-Tabelle (ein oder mehrere Segmente).

        Rückgabe:
            Wahrscheinlichkeitsmatrix in der Reihenfolge `C.LABELS`.
        """
        return align_proba(self.model, self.model.predict_proba(self.select(df)))

    def save(self, model_dir: Path = C.MODEL_DIR) -> None:
        """Persistiert das trainierte Modul als `<name>.joblib` in `model_dir`."""
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_dir / f"{self.name}.joblib")

    @classmethod
    def load(cls, model_dir: Path = C.MODEL_DIR) -> BaseModule:
        """Lädt ein gespeichertes Modul `<name>.joblib` aus `model_dir`."""
        return joblib.load(model_dir / f"{cls.name}.joblib")
