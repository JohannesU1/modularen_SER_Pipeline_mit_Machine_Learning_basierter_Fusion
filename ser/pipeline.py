"""Laufzeit-Orchestrierung der SER-Pipeline: Audio -> Vorverarbeitung -> Module -> Late Fusion.

Dieses Modul lädt ausschließlich vortrainierte Modelle aus `models/` und verarbeitet
Audiosignale kausal Segment für Segment als simulierten Stream.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config as C
from .features import extract
from .fusion import FusionModule
from .modules import PARALINGUISTIC, LinguisticModule
from .preprocessing import load_audio, segment


def resolve_model_dir(model_dir: Path | str = C.MODEL_DIR) -> Path:
    """Löst das Modellverzeichnis auf.

    Liegen in `model_dir` keine direkten `*.joblib`-Dateien (wie im ausgelieferten
    Referenzpaket mit Unterordnern `ref_01_baseline` … `ref_07_ood_ling`), wird
    automatisch auf `model_dir / "ref_01_baseline"` zurückgefallen.

    Parameter:
        model_dir: Gewünschtes Basis- oder Referenzmodellverzeichnis.

    Rückgabe:
        Aufgelöster Pfad zu den zu ladenden `*.joblib`-Modellen.
    """
    p = Path(model_dir)
    if not (p / "prosodic.joblib").is_file() and (p / "ref_01_baseline" / "prosodic.joblib").is_file():
        return p / "ref_01_baseline"
    return p


class SERPipeline:
    """End-to-End-Laufzeitpipeline für segmentweise und äußerungsweise Emotionserkennung."""

    def __init__(
        self,
        model_dir: Path | str = C.MODEL_DIR,
        disabled: Iterable[str] = (),
        async_linguistic: bool = False,
    ) -> None:
        """Lädt trainierte Teilmodule sowie die Fusion aus `model_dir`.

        Parameter:
            model_dir: Ordner mit trainierten Modellen (oder übergeordneter `models/`-Ordner
                mit automatischem Fallback auf `ref_01_baseline`).
            disabled: Namen abzuschaltender Module (z. B. `("linguistic",)`).
            async_linguistic: `True` für nicht-blockierende Hintergrund-Transkription,
                `False` für deterministische Offline-Ausführung.
        """
        self.model_dir: Path = resolve_model_dir(model_dir)
        self.disabled: set[str] = set(disabled)
        self.modules = {name: cls.load(self.model_dir) for name, cls in PARALINGUISTIC.items()}
        self.fusion: FusionModule = FusionModule.load(self.model_dir)
        self.linguistic: LinguisticModule | None = (
            None if "linguistic" in self.disabled else LinguisticModule(async_mode=async_linguistic)
        )

    def _uniform(self, n: int) -> np.ndarray:
        """Erzeugt eine Gleichverteilung der Form `(1, n)` als Platzhalter für deaktivierte Module."""
        return np.full((1, n), 1.0 / n)

    def stream(
        self,
        y: np.ndarray,
        sr: int = C.SR,
        hop_sec: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Verarbeitet ein Audiosignal kausal Segment für Segment als simulierten Stream.

        Parameter:
            y: Einkanaliges Audiosignal.
            sr: Abtastrate in Hz (Standard: `C.SR`).
            hop_sec: Optionale Schrittweite zwischen Segmenten in Sekunden.

        Yields:
            Dictionary pro Segment mit Schlüsseln `t`, `emotion`, `proba` und `modules`.
        """
        self.fusion.reset()
        if self.linguistic is not None:
            self.linguistic.reset()

        segs = list(segment(y, sr, hop_sec=hop_sec))
        for i, (t, seg, _) in enumerate(segs):
            feats = pd.DataFrame([extract(seg, sr)])
            # Abgeschaltete Akustik-Module erhalten Gleichverteilung -> Gewicht 0 bei DYNAMIC_WEIGHTS=True
            probs: dict[str, Any] = {
                n: self._uniform(len(C.LABELS)) if n in self.disabled else m.predict_proba(feats)
                for n, m in self.modules.items()
            }

            if self.linguistic is None:
                probs["linguistic"] = None
            else:
                is_last = i == len(segs) - 1
                end_idx = len(y) if is_last else min(len(y), int(round((t + C.SEGMENT_SEC) * sr)))
                ling_p = self.linguistic.predict_proba(y[:end_idx], sr)
                if is_last:
                    # Restpuffer am Dateiende auswerten & auf Hintergrund-Thread warten (Reproduzierbarkeit)
                    ling_p = self.linguistic.flush(sr)
                probs["linguistic"] = ling_p

            p = self.fusion.step(probs, t=t)
            yield {"t": t, "emotion": C.LABELS[p.argmax()], "proba": p, "modules": probs}

    def predict_file(
        self,
        path: Path | str,
        hop_sec: float | None = None,
        rule: str = "mean",
    ) -> tuple[str | None, np.ndarray | None, list[dict[str, Any]]]:
        """Klassifiziert eine komplette Audiodatei und aggregiert über die gewählte Regel.

        Parameter:
            path: Pfad zur Audiodatei.
            hop_sec: Optionale Schrittweite in Sekunden.
            rule: Aggregationsregel (`mean`, `last`, `last5`, `voting`).

        Rückgabe:
            Tupel `(emotion, proba, segment_results)`.
        """
        results = list(self.stream(load_audio(path), hop_sec=hop_sec))
        return (*decide(results, rule=rule), results)


def decide_all(results: list[dict[str, Any]]) -> dict[str, tuple[str | None, np.ndarray | None]]:
    """Berechnet alle vier Entscheidungsregeln (`mean`, `last`, `last5`, `voting`) auf Äußerungsebene.

    Parameter:
        results: Liste der Segment-Ergebnis-Dictionaries aus `SERPipeline.stream()`.

    Rückgabe:
        Mapping `{regel: (emotion, konfidenzvektor)}`.
    """
    if not results:
        return {r: (None, None) for r in ("mean", "last", "last5", "voting")}

    mean_p = np.mean([r["proba"] for r in results], axis=0)
    last_p = results[-1]["proba"].copy()
    last5_p = np.mean([r["proba"] for r in results[-5:]], axis=0)

    counts = Counter(r["emotion"] for r in results)
    vote_p = np.array([counts[label] / len(results) for label in C.LABELS], dtype=float)
    # Bei Gleichstand im Mehrheitsentscheid entscheidet die höhere mittlere Konfidenz
    best_idx = max(range(len(C.LABELS)), key=lambda idx: (vote_p[idx], mean_p[idx]))

    return {
        "mean": (C.LABELS[int(mean_p.argmax())], mean_p),
        "last": (C.LABELS[int(last_p.argmax())], last_p),
        "last5": (C.LABELS[int(last5_p.argmax())], last5_p),
        "voting": (C.LABELS[best_idx], vote_p),
    }


def decide(results: list[dict[str, Any]], rule: str = "mean") -> tuple[str | None, np.ndarray | None]:
    """Bestimmt die Gesamtentscheidung auf Äußerungsebene gemäß einer einzelnen Aggregationsregel.

    Parameter:
        results: Liste der Segment-Ergebnis-Dictionaries.
        rule: Gewünschte Aggregationsregel (`mean`, `last`, `last5`, `voting`).

    Rückgabe:
        Tupel `(emotion, konfidenzvektor)`.
    """
    all_res = decide_all(results)
    if rule not in all_res:
        raise ValueError(f"Unbekannte Entscheidungsregel '{rule}', erlaubt: {list(all_res)}")
    return all_res[rule]
