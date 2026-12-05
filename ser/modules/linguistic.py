"""Modul 2 – Linguistik: Inkrementelles Speech-to-Text (`faster-whisper`) und Sentiment-Analyse.

Das Modul puffert neu eintreffendes Audio eines Streams bis `min_chunk_sec` (bzw. `min_end_sec`
am Äußerungsende), transkribiert den jeweiligen Abschnitt ins Deutsche und bewertet den
kumulativen Gesamttext mittels `oliverguhr/german-sentiment-bert` auf den drei Klassen
`["positiv", "neutral", "negativ"]`.

Hinweis zur Cache-Konsistenz: Parameter wie `temperature=0.0`, `beam_size=1`, `vad_filter=True`
sowie die Puffer-Schwellen bestimmen den Inhalt von `cache/linguistic_hop*.parquet`.
"""
from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import librosa
import numpy as np
from transformers.utils import logging as hf_logging

from .. import config as C

# Zuordnung der Modellausgaben von oliverguhr/german-sentiment-bert auf Indizes in C.SENTIMENTS
_LABEL_MAP: dict[str, int] = {
    "positive": C.SENTIMENTS.index("positiv"),
    "neutral": C.SENTIMENTS.index("neutral"),
    "negative": C.SENTIMENTS.index("negativ"),
}


class LinguisticModule:
    """Inkrementelles Speech-to-Text- und deutsches Sentiment-Modul (Stufe 2 der Fusion)."""

    name: str = "linguistic"

    def __init__(
        self,
        model_size: str = C.WHISPER_MODEL,
        sentiment_model: str = C.SENTIMENT_MODEL,
        min_chunk_sec: float = C.LING_MIN_CHUNK_SEC,
        min_end_sec: float = C.LING_MIN_END_SEC,
        async_mode: bool = True,
        lazy: bool = True,
    ) -> None:
        """Initialisiert Pufferung, Thread-Executor und Modellkonfiguration.

        Parameter:
            model_size: Größe/Name des Whisper-Modells (Standard: `C.WHISPER_MODEL`).
            sentiment_model: Hugging-Face-ID des Sentiment-Modells (Standard: `C.SENTIMENT_MODEL`).
            min_chunk_sec: Mindestdauer in s bis zum Auslösen eines STT-Schritts.
            min_end_sec: Mindestdauer des Restpuffers am Stream-Ende beim `flush()`.
            async_mode: `True` für nicht-blockierende Hintergrundverarbeitung; `False` für
                deterministische Offline-Auswertung.
            lazy: Lädt Whisper- und BERT-Modell erst bei tatsächlichem Bedarf (`True`).
        """
        self.model_size = model_size
        self.sentiment_model_name = sentiment_model
        self.min_chunk_sec = min_chunk_sec
        self.min_end_sec = min_end_sec
        self.async_mode = async_mode

        self.stt: Any = None
        self.sentiment_model: Any = None
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1) if async_mode else None
        self._futures: list[Future[None]] = []

        self.reset()
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        """Lädt STT- und Sentiment-Modell bei Bedarf (Lazy Initialization)."""
        hf_logging.disable_progress_bar()
        if self.stt is None:
            from faster_whisper import WhisperModel

            self.stt = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        if self.sentiment_model is None:
            from transformers import pipeline

            self.sentiment_model = pipeline(
                "sentiment-analysis",
                model=self.sentiment_model_name,
                top_k=None,
                device=-1,  # CPU-Inferenz
            )

    def reset(self) -> None:
        """Setzt den Stream-Zustand (Cursor, Audiopuffer, Transkript und Cache) zurück."""
        self.wait()
        with self._lock:
            self._cursor: int = 0
            self._buffer: np.ndarray = np.zeros(0, dtype=np.float32)
            self.transcript: str = ""
            self._cached_proba: np.ndarray | None = None

    def transcribe(self, y: np.ndarray | None, sr: int = C.SR) -> str:
        """Transkribiert einen deutschen Audio-Chunk mittels `faster-whisper`.

        Parameter:
            y: Audio-Chunk als 1D-Array.
            sr: Abtastrate des Audio-Chunks in Hz.

        Rückgabe:
            Erkannter deutscher Text (leer bei fehlender Sprache).
        """
        if y is None or len(y) == 0:
            return ""
        self._ensure_loaded()
        audio = np.asarray(y, dtype=np.float32)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        segments, _ = self.stt.transcribe(
            audio,
            language="de",
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    def sentiment(self, text: str | None) -> np.ndarray | None:
        """Berechnet die normierte Sentiment-Verteilung `[positiv, neutral, negativ]` für `text`.

        Parameter:
            text: Bisheriges Gesamttranskript.

        Rückgabe:
            Wahrscheinlichkeitsvektor der Form `(3,)` gemäß `C.SENTIMENTS` oder `None`.
        """
        text = (text or "").strip()
        if not text:
            return None
        self._ensure_loaded()
        preds = self.sentiment_model(text, truncation=True, max_length=512)[0]
        vec = np.zeros(len(C.SENTIMENTS), dtype=float)
        for item in preds:
            idx = _LABEL_MAP.get(item["label"].lower())
            if idx is not None:
                vec[idx] = float(item["score"])
        s = vec.sum()
        return vec / s if s > 0 else None

    def _process_chunk(self, chunk: np.ndarray, sr: int) -> None:
        """Verarbeitet einen gepufferten Audio-Chunk (STT + aktualisierte Gesamttext-Sentiment-Analyse)."""
        new_text = self.transcribe(chunk, sr)
        if not new_text:
            return
        with self._lock:
            full_text = f"{self.transcript} {new_text}".strip()
        proba_1d = self.sentiment(full_text)
        with self._lock:
            self.transcript = full_text
            if proba_1d is not None:
                self._cached_proba = proba_1d[None, :]  # Form (1, 3)

    def _submit_chunk(self, chunk: np.ndarray, sr: int) -> None:
        """Übergibt einen Audio-Chunk synchron oder asynchron an `_process_chunk`."""
        if self.async_mode and self._executor is not None:
            self._futures.append(self._executor.submit(self._process_chunk, chunk, sr))
        else:
            self._process_chunk(chunk, sr)

    def predict_proba(self, y_stream: np.ndarray | None, sr: int = C.SR) -> np.ndarray | None:
        """Verarbeitet neu hinzugekommene Samples des laufenden Streams inkrementell.

        Parameter:
            y_stream: Bisheriges Gesamtsignal `y[:aktuelles_ende]`.
            sr: Abtastrate in Hz.

        Rückgabe:
            Aktuell gecachte Sentiment-Konfidenzen der Form `(1, 3)` oder `None`,
            solange noch kein verwertbares Transkript vorliegt.
        """
        if y_stream is None or len(y_stream) == 0:
            return None
        # Sicherheits-Reset, falls ohne explizites reset() ein kürzerer Stream beginnt
        if len(y_stream) < self._cursor:
            self.reset()

        new_samples = np.asarray(y_stream[self._cursor:], dtype=np.float32)
        self._cursor = len(y_stream)
        if len(new_samples) > 0:
            self._buffer = np.concatenate([self._buffer, new_samples])

        if len(self._buffer) >= int(self.min_chunk_sec * sr):
            chunk, self._buffer = self._buffer, np.zeros(0, dtype=np.float32)
            self._submit_chunk(chunk, sr)

        with self._lock:
            return None if self._cached_proba is None else self._cached_proba.copy()

    def flush(self, sr: int = C.SR) -> np.ndarray | None:
        """Wertet verbleibendes Rest-Audio am Stream-Ende aus und wartet auf offene Threads.

        Parameter:
            sr: Abtastrate in Hz.

        Rückgabe:
            Finale Sentiment-Konfidenzen der Form `(1, 3)` oder `None`.
        """
        if len(self._buffer) >= int(self.min_end_sec * sr):
            chunk, self._buffer = self._buffer, np.zeros(0, dtype=np.float32)
            self._submit_chunk(chunk, sr)
        self.wait()
        with self._lock:
            return None if self._cached_proba is None else self._cached_proba.copy()

    def wait(self) -> None:
        """Wartet auf den Abschluss aller asynchron gestarteten Hintergrund-Jobs."""
        for fut in self._futures:
            fut.result()
        self._futures.clear()

    def close(self) -> None:
        """Beendet den Hintergrund-Executor und gibt geladene Modelle explizit frei."""
        self.wait()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self.stt = None
        self.sentiment_model = None
