"""Modul 6 – Zweistufige Late Fusion: Akustische Fusion mit Temporal Smoothing + Linguistik-Skalierung.

Architektur der Fusion:
  1. **Stufe 1 (Akustische Fusion)**: Kombiniert die Konfidenzen der paralinguistischen
     Module (`prosodic`, `spectral`, `voice_quality`) über eine entropiegewichtete Mittelung
     (`_mean_probs`) sowie deren kausalen exponentiell geglätteten Verlauf (`TemporalSmoother`)
     mittels Entscheidungsbaum (`konservativ`, `cv_optimum`, `expressiv`) oder trainingsfreier
     EMA-Glättung (`ema`).
  2. **Stufe 2 (Linguistische Integration)**: Falls gültige Sentiment-Wahrscheinlichkeiten
     vorliegen, skaliert `_apply_linguistics` die akustische Verteilung multiplikativ gemäß
     akustischer Unsicherheit (Entropie) und linguistischer Konfidenz.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .modules.base import align_proba, normalize_variant


class TemporalSmoother:
    """Exponentiell geglätteter Mittelwert (EMA) über vergangene Konfidenzvektoren eines Streams.

    `step(p, t)` liefert jeweils den geglätteten Verlauf *vor* dem aktuellen Segment zurück
    und aktualisiert anschließend den internen Zustand kausal.
    """

    def __init__(
        self,
        dim: int,
        alpha: float = C.SMOOTHING_ALPHA,
        pause_sec: float | None = C.SMOOTHING_PAUSE_SEC,
    ) -> None:
        """Initialisiert den EMA-Glätter.

        Parameter:
            dim: Anzahl der Emotionsklassen (`len(C.LABELS)`).
            alpha: Gewichtungsfaktor `[0, 1]` für das jeweils neu hinzukommende Segment.
            pause_sec: Zeitschwelle in Sekunden; überschreitet `t - last_t` diesen Wert,
                wird der Verlauf zurückgesetzt (`None` deaktiviert den Pausen-Reset).
        """
        self.dim = dim
        self.alpha = alpha
        self.pause_sec = pause_sec
        self.reset()

    def reset(self) -> None:
        """Setzt den Verlauf auf die Gleichverteilung über alle Klassen zurück."""
        self.state: np.ndarray = np.full(self.dim, 1.0 / self.dim)
        self.last_t: float | None = None

    def step(self, p: np.ndarray, t: float | None = None) -> np.ndarray:
        """Gibt die bisherige Verlaufshistorie zurück und aktualisiert den EMA-Zustand mit `p`.

        Parameter:
            p: Aktueller Konfidenzvektor der Form `(dim,)`.
            t: Optionaler Startzeitpunkt des Segments in Sekunden (für Pausen-Reset).

        Rückgabe:
            Historienvektor der Form `(dim,)` vor Einbeziehung von `p`.
        """
        if (
            self.pause_sec is not None
            and t is not None
            and self.last_t is not None
            and (t - self.last_t) > self.pause_sec
        ):
            self.reset()
        history = self.state.copy()
        self.state = self.alpha * p + (1.0 - self.alpha) * self.state
        self.last_t = t
        return history


class FusionModule:
    """Zweistufiges Late-Fusion-Modul (akustischer Fusionsbaum bzw. EMA + linguistische Skalierung)."""

    name: str = "fusion"
    DEFAULT_VARIANT: str = "cv_optimum"
    VARIANTS: dict[str, dict[str, Any] | None] = {
        "konservativ": {"max_depth": 5, "min_samples_leaf": 250, "criterion": "gini", "class_weight": "balanced"},
        "cv_optimum": {"max_depth": 10, "min_samples_leaf": 80, "criterion": "gini", "class_weight": "balanced"},
        "expressiv": {"max_depth": 10, "min_samples_leaf": 5, "criterion": "gini", "class_weight": "balanced"},
        "ema": None,  # Trainingsfreie direkte EMA-Glättung auf _mean_probs (ohne Entscheidungsbaum)
    }

    def __init__(
        self,
        module_names: Iterable[str],
        use_linguistic: bool = C.USE_LINGUISTIC,
        alpha: float = C.SMOOTHING_ALPHA,
        pause_sec: float | None = C.SMOOTHING_PAUSE_SEC,
        variant: str | None = None,
    ) -> None:
        """Initialisiert die Fusionsinstanz mit gewünschter Variante und Glättungsparametern.

        Parameter:
            module_names: Namen der beteiligten paralinguistischen Module.
            use_linguistic: Aktiviert Stufe 2 (multiplikative Sentiment-Skalierung).
            alpha: EMA-Glättungsfaktor für den `TemporalSmoother`.
            pause_sec: Pausen-Reset-Schwelle in Sekunden (`None` deaktiviert Reset).
            variant: Fusionsvariante (`konservativ`, `cv_optimum`, `expressiv` oder `ema`).
        """
        self.module_names: list[str] = list(module_names)
        self.use_linguistic = use_linguistic
        self.alpha = alpha
        self.pause_sec = pause_sec
        self.variant: str = normalize_variant(variant, self.DEFAULT_VARIANT)
        self.dynamic_weights: bool = C.DYNAMIC_WEIGHTS
        self.weights: dict[str, float] = dict(C.BASE_WEIGHTS or {})
        self.ling_max_weight: float = C.LING_MAX_WEIGHT
        if self.variant not in self.VARIANTS:
            raise ValueError(f"{self.name}: unbekannte Variante '{self.variant}', erlaubt: {list(self.VARIANTS)}")
        self.model: DecisionTreeClassifier | None = (
            None
            if self.variant == "ema"
            else DecisionTreeClassifier(random_state=C.SEED, **{"class_weight": "balanced", **self.params})
        )
        self.smoother = TemporalSmoother(len(C.LABELS), alpha=alpha, pause_sec=pause_sec)

    @property
    def params(self) -> dict[str, Any]:
        """Liefert die Hyperparameter des Entscheidungsbaums (leer bei `ema`)."""
        p = self.VARIANTS[self.variant]
        return {} if p is None else dict(p)

    def _features(self, probs: dict[str, np.ndarray], history: np.ndarray) -> np.ndarray:
        """Bildet den 14-dimensionalen Meta-Feature-Vektor `[gemittelte Akustik | EMA-Verlauf]`."""
        parts = [self._mean_probs(probs)]
        return np.hstack(parts + [history])

    def _mean_probs(self, probs: dict[str, np.ndarray]) -> np.ndarray:
        """Aggregiert die Konfidenzmatrizen der Akustik-Module (optional entropiegewichtet).

        Bei `dynamic_weights=True` wird jedes Modul anhand seiner normalisierten Gewissheit
        `1 - H(p)/log(K)` gewichtet; abgeschaltete Module mit Gleichverteilung erhalten so
        automatisch das Gewicht `0`.
        """
        P = np.stack([probs[m] for m in self.module_names], axis=0)
        base = np.array([self.weights.get(m, 1.0) for m in self.module_names], dtype=float)[:, None]
        if self.dynamic_weights:
            p_clip = np.clip(P, 1e-12, 1.0)
            certainty = 1.0 + np.sum(p_clip * np.log(p_clip), axis=-1) / np.log(P.shape[-1])
            w = base * np.maximum(certainty, 0.0)
        else:
            w = np.broadcast_to(base, P.shape[:2]).copy()

        s = w.sum(axis=0, keepdims=True)
        fallback = base / base.sum()
        w = np.where(s > 0, w / np.where(s > 0, s, 1.0), fallback)

        return np.sum(w[..., None] * P, axis=0)

    def _apply_linguistics(self, p_acoustic: np.ndarray, ling_proba: np.ndarray | None) -> np.ndarray:
        """Stufe 2: Skaliert `p_acoustic` multiplikativ nach Sentiment-Valenz, Entropie und Sicherheit.

        Die Stärke `w` wächst mit der akustischen Entropie (Unsicherheit) sowie der linguistischen
        Sicherheit und bleibt durch `self.ling_max_weight` begrenzt.
        """
        if not self.use_linguistic or ling_proba is None or self.ling_max_weight <= 0.0:
            return p_acoustic

        ling = np.atleast_2d(np.asarray(ling_proba, dtype=float))
        valid = ~np.isnan(ling).any(axis=-1)
        if not np.any(valid):
            return p_acoustic

        p_sub = p_acoustic[valid]
        l_sub = ling[valid]
        p_clip = np.clip(p_sub, 1e-12, 1.0)
        entropy_ac = -np.sum(p_clip * np.log(p_clip), axis=-1, keepdims=True) / np.log(len(C.LABELS))
        l_clip = np.clip(l_sub, 1e-12, 1.0)
        certainty_ling = 1.0 + np.sum(l_clip * np.log(l_clip), axis=-1, keepdims=True) / np.log(len(C.SENTIMENTS))
        w = self.ling_max_weight * np.clip(entropy_ac, 0.0, 1.0) * np.clip(certainty_ling, 0.0, 1.0)

        pos, neu, neg = [C.SENTIMENTS.index(s) for s in ("positiv", "neutral", "negativ")]
        valence = np.zeros_like(p_sub, dtype=float)
        valence[:, C.LABELS.index("Freude")] = l_sub[:, pos]
        valence[:, C.LABELS.index("Neutral")] = l_sub[:, neu]
        valence[:, C.LABELS.index("Langeweile")] = 0.5 * l_sub[:, neu] + 0.5 * l_sub[:, neg]
        for emo in ("Wut", "Ekel", "Angst", "Trauer"):
            valence[:, C.LABELS.index(emo)] = l_sub[:, neg]

        factors = (1.0 - w) + w * (len(C.SENTIMENTS) * valence)
        scaled = p_sub * factors
        s = scaled.sum(axis=-1, keepdims=True)
        out = p_acoustic.copy()
        out[valid] = np.where(s > 0, scaled / np.where(s > 0, s, 1.0), p_sub)
        return out

    def _batch_history(
        self,
        probs: dict[str, np.ndarray],
        streams: Sequence[Any] | np.ndarray,
        times: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Berechnet den EMA-Verlauf für zeitlich sortierte Segmente mehrerer Streams."""
        mean, out, last = self._mean_probs(probs), [], None
        t_iter: Iterable[float | None] = [None] * len(mean) if times is None else times
        for p, stream, t in zip(mean, streams, t_iter):
            if stream != last:
                self.smoother.reset()
                last = stream
            out.append(self.smoother.step(p, t=t))
        self.smoother.reset()
        return np.array(out)

    # --- Training & Batch-Auswertung ----------------------------------------
    def fit(
        self,
        probs: dict[str, np.ndarray],
        y: Sequence[str] | np.ndarray,
        streams: Sequence[Any] | np.ndarray,
        times: Sequence[float] | np.ndarray | None = None,
    ) -> FusionModule:
        """Trainiert den Fusions-Entscheidungsbaum auf Out-of-Fold-Konfidenzen der Akustik-Module.

        Parameter:
            probs: Dictionary `{modulname: (n_segmente, n_klassen)}`.
            y: Ziel-Emotionslabels je Segment.
            streams: Stream-ID je Segment (zeitlich sortiert).
            times: Optionale Segment-Startzeiten in Sekunden für den Pausen-Reset.

        Rückgabe:
            Trainierte Fusionsinstanz (`self`).
        """
        if self.model is not None:
            self.model.fit(self._features(probs, self._batch_history(probs, streams, times=times)), np.asarray(y))
        return self

    def predict_proba(
        self,
        probs: dict[str, np.ndarray],
        streams: Sequence[Any] | np.ndarray,
        times: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Berechnet fusionierte Klassenkonfidenzen im Batch-Modus für alle Segmente.

        Parameter:
            probs: Dictionary `{modulname: (n_segmente, n_klassen)}` (optional `"linguistic"`).
            streams: Stream-ID je Segment.
            times: Optionale Startzeiten je Segment in Sekunden.

        Rückgabe:
            Wahrscheinlichkeitsmatrix der Form `(n_segmente, len(C.LABELS))`.
        """
        history = self._batch_history(probs, streams, times=times)
        if self.model is None:
            p_ac = self.alpha * self._mean_probs(probs) + (1.0 - self.alpha) * history
        else:
            X = self._features(probs, history)
            p_ac = align_proba(self.model, self.model.predict_proba(X))
        return self._apply_linguistics(p_ac, probs.get("linguistic"))

    # --- Zustandsbehaftete Streaming-Laufzeit -------------------------------
    def reset(self) -> None:
        """Setzt den internen `TemporalSmoother` für eine neue Audiodatei zurück."""
        self.smoother.reset()

    def step(self, probs: dict[str, np.ndarray | None], t: float | None = None) -> np.ndarray:
        """Führt genau einen kausalen Fusionsschritt für ein einzelnes Laufzeitsegment aus.

        Parameter:
            probs: Dictionary `{modulname: (1, n_klassen)}` (und optional `"linguistic"`).
            t: Optionaler Segment-Startzeitpunkt in Sekunden.

        Rückgabe:
            Eindimensionaler Konfidenzvektor der Form `(len(C.LABELS),)`.
        """
        mean_p = self._mean_probs(probs)[0]
        history = self.smoother.step(mean_p, t=t)[None, :]
        if self.model is None:
            p_ac = self.alpha * mean_p[None, :] + (1.0 - self.alpha) * history
        else:
            p_ac = align_proba(self.model, self.model.predict_proba(self._features(probs, history)))
        return self._apply_linguistics(p_ac, probs.get("linguistic"))[0]

    def save(self, model_dir: Path = C.MODEL_DIR) -> None:
        """Speichert das Fusionsmodell als `fusion.joblib` in `model_dir`."""
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_dir / f"{self.name}.joblib")

    @classmethod
    def load(cls, model_dir: Path = C.MODEL_DIR) -> FusionModule:
        """Lädt `fusion.joblib` aus `model_dir` und übernimmt aktuelle Linguistik-Gewichte."""
        obj = joblib.load(model_dir / f"{cls.name}.joblib")
        obj.use_linguistic = C.USE_LINGUISTIC
        obj.ling_max_weight = C.LING_MAX_WEIGHT
        return obj
