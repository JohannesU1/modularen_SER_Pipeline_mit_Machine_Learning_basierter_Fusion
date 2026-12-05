"""Datensätze indexieren sowie segmentweise Feature- und Linguistik-Tabellen cachen."""
from __future__ import annotations

import gc
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ser import config as C
from ser.features import extract
from ser.preprocessing import load_audio, preprocess
from training.augmentation import augment

# Hinweis zur Cache-Konsistenz: Spaltenschema und Sortierreihenfolge in `index_emodb()`
# sowie `_file_rows()` bestimmen die Zeilenpositionen der gecachten Parquets und NPZ-Archive.
META: list[str] = ["path", "file", "speaker", "gender", "emotion", "aug", "stream", "t"]
LING_COLS: list[str] = ["ling_positiv", "ling_neutral", "ling_negativ"]


def _atomic_to_parquet(df: pd.DataFrame, path: Path | str, **kwargs: Any) -> None:
    """Schreibt einen DataFrame atomar über eine temporäre Datei und `os.replace` als Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp.parquet")
    try:
        df.to_parquet(tmp_path, **kwargs)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> None:
    """Schreibt eine Text- oder JSON-Datei atomar über eine temporäre Datei und `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding=encoding)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def index_emodb(emodb_dir: Path | str = C.EMODB_DIR) -> pd.DataFrame:
    """Indexiert alle WAV-Dateien der Berliner Emo-DB anhand der Dateinamen-Konvention.

    Beispiel: `03a01Fa.wav` -> Sprecher `03`, Geschlecht `m`, Emotion `Freude` (`F`).

    Parameter:
        emodb_dir: Verzeichnis der Emo-DB-WAV-Dateien.

    Rückgabe:
        Index-DataFrame mit Spalten `path`, `file`, `speaker`, `gender`, `emotion`.
    """
    rows = [
        {
            "path": str(p),
            "file": p.name,
            "speaker": p.name[:2],
            "gender": "m" if p.name[:2] in C.EMODB_MALE else "f",
            "emotion": C.EMOTIONS[p.name[5]],
        }
        for p in sorted(Path(emodb_dir).glob("*.wav"))
        if p.name[5] in C.EMOTIONS
    ]
    if not rows:
        raise FileNotFoundError(f"Keine Emo-DB-Dateien in {emodb_dir}")
    return pd.DataFrame(rows)


REQUIRED_CSV_COLS: set[str] = {"path", "emotion", "speaker", "gender"}
_NUMERIC_OOD_COLS: tuple[str, ...] = ("duration_s", "nisqa_mos", "nisqa_noise")


def _resolve_audio_path(raw_path: str, csv_dir: Path) -> str:
    """Löst Audio-Pfade aus OOD-CSVs robust gegen relative oder verschobene Basisverzeichnisse auf."""
    p = Path(str(raw_path).strip())
    candidates = [
        p,
        csv_dir / p,
        C.ROOT / p,
        C.ROOT.parent / p,
        C.ROOT / "data" / "basis-global-emotions" / "wavs" / p.name,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    return str(p)


def index_csv(
    csv_path: Path | str,
    include_extended: bool = True,
    intensity: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Indexiert einen Out-of-Domain-Datensatz (`ood_concordant`, `ood_conflict_stress`, `ood_paired`).

    Erwartete Pflichtspalten: `path`, `emotion`, `speaker`, `gender` (`m`/`f` oder `male`/`female`).

    Parameter:
        csv_path: Pfad zur vorbereiteten Index-CSV.
        include_extended: `False` behält nur Einträge mit `mapping_tier == 'strict'`.
        intensity: Optionaler Filter auf `original_intensity` (z. B. `'full'` oder `'medium'`).

    Rückgabe:
        Validierter und aufgelöster Index-DataFrame.
    """
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Index-CSV nicht gefunden: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing_cols = REQUIRED_CSV_COLS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Pflichtspalten fehlen in {csv_path}: {sorted(missing_cols)}")

    if not include_extended and "mapping_tier" in df.columns:
        df = df[df["mapping_tier"] == "strict"]
    if intensity is not None and "original_intensity" in df.columns:
        allowed = {intensity} if isinstance(intensity, str) else set(intensity)
        df = df[df["original_intensity"].isin(allowed)]

    df = df.copy().reset_index(drop=True)
    if df.empty:
        raise ValueError(f"Keine Einträge in {csv_path} (include_extended={include_extended}, intensity={intensity})")

    csv_dir = csv_path.resolve().parent
    df["path"] = df["path"].map(lambda p: _resolve_audio_path(p, csv_dir))
    missing_files = [p for p in df["path"] if not Path(p).is_file()]
    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} Audio-Datei(en) aus {csv_path} nicht gefunden, z.B.: {missing_files[0]}"
        )

    df["file"] = df["path"].map(lambda p: Path(p).name)
    df["speaker"] = df["speaker"].astype(str).str.strip()
    df["gender"] = df["gender"].map(
        lambda g: "m"
        if str(g).strip().lower() in ("m", "male")
        else ("f" if str(g).strip().lower() in ("f", "female") else str(g).strip().lower())
    )
    bad_gender = set(df["gender"]) - {"m", "f"}
    if bad_gender:
        raise ValueError(f"Ungültige gender-Werte in {csv_path}: {bad_gender} (erwartet m/f oder male/female)")

    unknown = set(df["emotion"]) - set(C.LABELS)
    if unknown:
        raise ValueError(f"Unbekannte Labels in {csv_path}: {unknown}")

    for col in _NUMERIC_OOD_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "has_text_markers" in df.columns:
        df["has_text_markers"] = df["has_text_markers"].map(lambda v: str(v).strip().lower() == "true")

    return df


def _file_rows(meta: dict[str, Any], augs: Sequence[str], hop_sec: float | None = None) -> list[dict[str, Any]]:
    """Extrahiert alle Segment-Zeilen einer Audiodatei (Original + alle angegebenen Augmentationen)."""
    y, rows = load_audio(meta["path"]), []
    for aug in ["none", *augs]:
        y_aug = y if aug == "none" else augment(y, C.SR, aug)
        for t, seg, _ in preprocess(y_aug, hop_sec=hop_sec):
            rows.append({**meta, "aug": aug, "stream": f"{meta['file']}|{aug}", "t": t, **extract(seg, C.SR)})
    return rows


def build_features(
    index: pd.DataFrame,
    augs: Sequence[str] = tuple(C.AUGMENTATIONS),
    cache: Path | str | None = None,
    rebuild: bool = False,
    hop_sec: float | None = None,
) -> pd.DataFrame:
    """Erstellt oder lädt eine Segment-Feature-Tabelle für alle Dateien des Index.

    Parameter:
        index: Datei-Index aus `index_emodb()` oder `index_csv()`.
        augs: Zu erzeugende Signal-Augmentationen (zusätzlich zu `"none"`).
        cache: Optionaler Parquet-Cachepfad.
        rebuild: `True` erzwingt die Neuberechnung trotz vorhandenem Cache.
        hop_sec: Optionale Schrittweite in Sekunden.

    Rückgabe:
        Segment-Feature-Tabelle mit Metadaten und 140 akustischen Merkmalen.
    """
    if cache and Path(cache).exists() and not rebuild:
        print(f"[cache] lade {cache}")
        return pd.read_parquet(cache)
    print(f"[features] {len(index)} Dateien x {1 + len(augs)} Varianten ...")
    rows = Parallel(n_jobs=C.N_JOBS, verbose=1)(
        delayed(_file_rows)(m, augs, hop_sec=hop_sec) for m in index.to_dict("records")
    )
    df = pd.DataFrame([r for file_rows in rows for r in file_rows])
    if cache:
        _atomic_to_parquet(df, cache)
    return df


def load_emodb_features(
    emodb_dir: Path | str = C.EMODB_DIR,
    rebuild: bool = False,
    hop_sec: float | None = None,
) -> pd.DataFrame:
    """Lädt bzw. erzeugt die gecachte Emo-DB-Feature-Tabelle (Original + Augmentationen)."""
    h = C.HOP_SEC if hop_sec is None else hop_sec
    cache_name = f"emodb_features_hop{h}.parquet"
    return build_features(index_emodb(emodb_dir), cache=C.CACHE_DIR / cache_name, rebuild=rebuild, hop_sec=h)


def _extract_unaug_wav(path: str, hop_sec: float | None = None) -> list[dict[str, Any]]:
    """Extrahiert alle unaugmentierten Segmente einer einzelnen WAV-Datei (für OOD-Pool-Cache)."""
    y = load_audio(path)
    return [
        {"path": path, "seg_idx": idx, "t": t, **extract(seg, C.SR)}
        for idx, (t, seg, _) in enumerate(preprocess(y, hop_sec=hop_sec))
    ]


def load_ood_features(
    csv_path: Path | str,
    rebuild: bool = False,
    hop_sec: float | None = None,
    include_extended: bool = True,
    intensity: str | Sequence[str] | None = None,
    n_jobs: int = C.N_JOBS,
) -> pd.DataFrame:
    """Lädt oder extrahiert unaugmentierte Segment-Features für einen OOD-Datensatz.

    Nutzt einen gemeinsamen WAV-Pool-Cache (`ood_wav_pool_hop<h>.parquet`), sodass
    überschneidende Dateien zwischen `ood_concordant`, `ood_conflict_stress` und
    `ood_paired` nur einmal extrahiert werden müssen.
    """
    h = C.HOP_SEC if hop_sec is None else hop_sec
    stem = Path(csv_path).stem
    cache_path = C.CACHE_DIR / f"{stem}_features_hop{h}.parquet"

    if cache_path.exists() and not rebuild:
        print(f"[cache] lade {cache_path}")
        df = pd.read_parquet(cache_path)
    else:
        index = index_csv(csv_path)
        pool_path = C.CACHE_DIR / f"ood_wav_pool_hop{h}.parquet"
        pool_df = pd.read_parquet(pool_path) if (pool_path.exists() and not rebuild) else pd.DataFrame()
        known_paths = set(pool_df["path"].unique()) if not pool_df.empty else set()
        missing_paths = [p for p in dict.fromkeys(index["path"]) if p not in known_paths]

        if missing_paths:
            print(f"[features] extrahiere {len(missing_paths)} neue OOD-Dateien (hop={h}, n_jobs={n_jobs}) ...")
            new_batches = Parallel(n_jobs=n_jobs, verbose=1)(
                delayed(_extract_unaug_wav)(p, hop_sec=h) for p in missing_paths
            )
            new_rows = [r for batch in new_batches for r in batch]
            if new_rows:
                new_df = pd.DataFrame(new_rows)
                pool_df = pd.concat([pool_df, new_df], ignore_index=True) if not pool_df.empty else new_df
                _atomic_to_parquet(pool_df, pool_path, index=False)

        if pool_df.empty:
            df = pd.DataFrame()
        else:
            meta_df = index.assign(
                _row_order=np.arange(len(index)),
                aug="none",
                stream=index["file"].astype(str) + "|none",
            )
            df = meta_df.merge(pool_df, on="path", how="inner")
            df = df.sort_values(["_row_order", "seg_idx"]).drop(columns=["_row_order", "seg_idx"]).reset_index(drop=True)

        _atomic_to_parquet(df, cache_path, index=False)

    if not include_extended and "mapping_tier" in df.columns:
        df = df[df["mapping_tier"] == "strict"]
    if intensity is not None and "original_intensity" in df.columns:
        allowed = {intensity} if isinstance(intensity, str) else set(intensity)
        df = df[df["original_intensity"].isin(allowed)]
    return df.reset_index(drop=True)


def load_linguistic_cache(
    df: pd.DataFrame,
    hop_sec: float | None = None,
    rebuild: bool = False,
) -> np.ndarray:
    """Lädt bzw. berechnet inkrementelle `LinguisticModule`-Konfidenzen passend zu `df`.

    Verhält sich exakt äquivalent zu `SERPipeline.stream(..., async_linguistic=False)`,
    cacht Ergebnisse pro `(path, aug, hop_sec)` in `cache/linguistic_hop<h>.parquet` und
    teilt Transkript-/Sentiment-Resultate über Hop-Größen hinweg via `linguistic_memo.json`.

    Parameter:
        df: Feature-Tabelle mit Spalten `path`, `stream`, `t` (optional `aug`).
        hop_sec: Schrittweite in Sekunden.
        rebuild: `True` erzwingt die Neuberechnung der Linguistik-Ausgaben.

    Rückgabe:
        Konfidenzmatrix der Form `(len(df), 3)` gemäß `C.SENTIMENTS` (`NaN` = kein Text).
    """
    if df.empty:
        return np.full((0, len(C.SENTIMENTS)), np.nan, dtype=float)

    h = C.HOP_SEC if hop_sec is None else hop_sec
    cache_path = C.CACHE_DIR / f"linguistic_hop{h}.parquet"
    memo_path = C.CACHE_DIR / "linguistic_memo.json"

    work = df[["path", "stream", "t"]].copy()
    work["aug"] = df["aug"].astype(str).to_numpy() if "aug" in df.columns else "none"
    work["seg_idx"] = work.groupby("stream", sort=False).cumcount()
    needed_pairs = list(dict.fromkeys(zip(work["path"], work["aug"])))

    cached_df = pd.read_parquet(cache_path) if (cache_path.exists() and not rebuild) else pd.DataFrame()
    if not cached_df.empty and "aug" not in cached_df.columns:
        cached_df["aug"] = "none"
    cached_pairs = set(zip(cached_df["path"], cached_df["aug"])) if not cached_df.empty else set()
    todo_pairs = [pa for pa in needed_pairs if pa not in cached_pairs]

    if todo_pairs:
        from ser.modules.linguistic import LinguisticModule

        memo: dict[str, dict[str, Any]] = {"chunks": {}, "sentiments": {}}
        if memo_path.exists() and not rebuild:
            try:
                memo = json.loads(memo_path.read_text(encoding="utf-8"))
            except Exception:
                memo = {"chunks": {}, "sentiments": {}}

        ling = LinguisticModule(async_mode=False, lazy=True)
        min_chunk = int(C.LING_MIN_CHUNK_SEC * C.SR)
        min_end = int(C.LING_MIN_END_SEC * C.SR)
        pending_rows: list[dict[str, Any]] = []
        dirty_memo = False

        try:
            print(f"[linguistic-cache] berechne {len(todo_pairs)} Datei-Streams (hop={h}) ...")
            for idx_f, (path, aug_name) in enumerate(todo_pairs, 1):
                y_raw = load_audio(path, sr=C.SR)
                y = (
                    y_raw
                    if aug_name == "none"
                    else (augment(y_raw, C.SR, aug_name) if aug_name in C.AUGMENTATIONS else y_raw)
                )
                times = [t for t, _, _ in preprocess(y, hop_sec=h)]
                buf_start = 0
                transcript = ""
                cur_proba: list[float] = [np.nan, np.nan, np.nan]
                key_prefix = path if aug_name == "none" else f"{path}|{aug_name}"

                def _eval_slice(start_s: int, end_s: int) -> None:
                    nonlocal transcript, cur_proba, dirty_memo
                    ckey = f"{key_prefix}:{start_s}:{end_s}"
                    if ckey in memo["chunks"]:
                        new_text = memo["chunks"][ckey]
                    else:
                        new_text = ling.transcribe(y[start_s:end_s], sr=C.SR)
                        memo["chunks"][ckey] = new_text
                        dirty_memo = True
                    if not new_text:
                        return
                    transcript = f"{transcript} {new_text}".strip()
                    if transcript in memo["sentiments"]:
                        vec = memo["sentiments"][transcript]
                    else:
                        p1d = ling.sentiment(transcript)
                        vec = None if p1d is None else [float(x) for x in p1d]
                        memo["sentiments"][transcript] = vec
                        dirty_memo = True
                    if vec is not None:
                        cur_proba = vec

                for seg_i, t in enumerate(times):
                    is_last = seg_i == len(times) - 1
                    end_idx = len(y) if is_last else min(len(y), int(round((float(t) + C.SEGMENT_SEC) * C.SR)))
                    if (end_idx - buf_start) >= min_chunk:
                        _eval_slice(buf_start, end_idx)
                        buf_start = end_idx
                    if is_last and (end_idx - buf_start) >= min_end:
                        _eval_slice(buf_start, end_idx)
                        buf_start = end_idx
                    pending_rows.append(
                        {
                            "path": path,
                            "aug": aug_name,
                            "seg_idx": seg_i,
                            "ling_positiv": cur_proba[0],
                            "ling_neutral": cur_proba[1],
                            "ling_negativ": cur_proba[2],
                            "transcript": transcript,
                        }
                    )

                if idx_f % 50 == 0 or idx_f == len(todo_pairs):
                    if pending_rows:
                        add_df = pd.DataFrame(pending_rows)
                        cached_df = pd.concat([cached_df, add_df], ignore_index=True) if not cached_df.empty else add_df
                        _atomic_to_parquet(cached_df, cache_path, index=False)
                        pending_rows.clear()
                    if dirty_memo:
                        _atomic_write_text(memo_path, json.dumps(memo, ensure_ascii=False))
                        dirty_memo = False
                    print(f"  [{idx_f}/{len(todo_pairs)}] verarbeitet & gecacht")
        finally:
            ling.close()
            del ling
            gc.collect()

    merged = work.merge(cached_df[["path", "aug", "seg_idx", *LING_COLS]], on=["path", "aug", "seg_idx"], how="left")
    return merged[LING_COLS].to_numpy(dtype=float)
