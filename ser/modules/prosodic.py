"""Modul 3 – Prosodie: Grundfrequenz (F0), Lautheit, Rhythmus und ZCR via Random Forest."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .. import config as C
from .base import BaseModule


class ProsodicModule(BaseModule):
    """Paralinguistischer Klassifikator für prosodische und zeitliche Sprachmerkmale."""

    name = "prosodic"

    features = [
        r"^F0semitone",                 # Grundfrequenz (Semitöne): Lage, Streuung, Perzentile, Steigungen
        r"^loudness",                   # Lautheit: Lage, Perzentile, Steigungen, PeaksPerSec
        r"^lr_rms_",                    # Kurzzeit-Energie (RMS: Mittelwert, Std)
        r"^VoicedSegmentsPerSec$",      # Sprechrhythmus: stimmhafte Abschnitte pro Sekunde
        r"^MeanUnvoicedSegmentLength$", # Pausen-/Stimmlos-Dauer
        r"^lr_zcr_",                    # Zero-Crossing-Rate (Mittelwert, Std)
    ]

    # Hyperparameter-Varianten aus dem sprechergetrennten CV-Tuning (scripts/tune_modules.py)
    VARIANTS = {
        "konservativ": {"max_depth": 20, "max_features": "sqrt", "min_samples_leaf": 20},  # UA=0.4393 ± 0.0478
        "cv_optimum": {"max_depth": 20, "max_features": "sqrt", "min_samples_leaf": 1},    # UA=0.4591 ± 0.0476
        "expressiv": {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 1},      # UA=0.4522 ± 0.0492
    }

    def build_model(self) -> RandomForestClassifier:
        """Erzeugt den klassengewichteten Random-Forest-Klassifikator gemäß gewählter Variante."""
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=C.SEED,
            **self.params,
        )
