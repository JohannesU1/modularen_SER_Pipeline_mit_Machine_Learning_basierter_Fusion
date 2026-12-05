# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Etappe C10 – Hochgeschwindigkeits-Sweep über alle Modell-, Linguistik- und Hop-Varianten.

Modell-Raum (Standard):
  * Akustik-Module: 3 Module (prosodic, spectral, voice_quality) × je 3 Varianten
      (konservativ, cv_optimum, expressiv) -> 9 gecachte Basismodelle -> 3³ = 27 Kombinationen
  * Fusion:         3 Baum-Varianten (konservativ, cv_optimum, expressiv) + ema -> 4 × 27 = 108 Systemvarianten
  * Linguistik:     ohne vs. mit LinguisticModule -> 2 × 108 = 216 Varianten je Hop
  * Hop-Größe:      0.25 s / 0.5 s / 0.75 s -> 3 × 216 = 648 Systemvarianten je Datensatz
  * Optional zusätzlich die 9 Einzelmodule (`--no-single-modules` zum Abschalten) zum direkten Vergleich (Etappe T1)

Mehrstufiges Caching & Ausfallsicherheit (in `Pipeline/cache/`):
  1. Akustik-Features (atomar gespeichert):
       - `emodb_features_hop<h>.parquet`
       - `<ood_stem>_features_hop<h>.parquet` + geteilter WAV-Pool `ood_wav_pool_hop<h>.parquet`
  2. Linguistik-Ausgaben (Whisper + German-Sentiment-BERT, alle 50 Dateien atomar zwischengespeichert):
       - `linguistic_hop<h>.parquet` + Chunk-Memo `linguistic_memo.json` (kein doppeltes STT über Hops/CSVs!)
  3. 9 Basismodelle & OOF-Konfidenzen (atomar + Fold-weises Resume):
       - Voll-Emo-DB (für OOD): `base_models/hop<h>/<modul>_<variante>.joblib` + `sweep_full_oof_hop<h>_folds<f>.npz`
       - Emo-DB LOSO (10 Folds): `sweep_loso_base_hop<h>_folds<f>.npz` (Checkpoint nach jedem Sprecher-Fold)
  4. Ergebnis-CSV (`results/sweep_variants.csv`):
       - Inkrementelles atomares Wegschreiben nach jedem abgeschlossenen Datensatz-/Hop-Block (`--resume` möglich)

Aufruf-Beispiele (im Ordner Pipeline/):
  # Kompletter Über-Nacht-Sweep (Emo-DB LOSO + alle OOD-Datensätze, alle 3 Hops, mit & ohne Linguistik):
  python -m scripts.sweep_variants --resume

  # Schneller Teil-Sweep (z.B. nur hop=0.5 auf OOD Concordant, ohne Linguistik):
  python -m scripts.sweep_variants --hops 0.5 --datasets ood_concordant --linguistic off

  # Emo-DB LOSO inkl. Rausch-Testvariante:
  python -m scripts.sweep_variants --datasets emodb --emodb-augs none noise_10db --linguistic off
"""
from __future__ import annotations

import argparse
import gc
import itertools
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Thread-Oversubscription in BLAS/OpenMP verhindern, wenn joblib mehrere Prozesse/Threads startet
for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import config as C  # noqa: E402
from ser.fusion import FusionModule  # noqa: E402
from ser.modules import PARALINGUISTIC  # noqa: E402
from ser.modules.base import align_proba  # noqa: E402
from training.augmentation import augment_features  # noqa: E402
from training.dataset import (  # noqa: E402
    index_csv,
    load_emodb_features,
    load_linguistic_cache,
    load_ood_features,
)
from training.evaluate import compute_metrics  # noqa: E402

VARIANTS = ("konservativ", "cv_optimum", "expressiv")
FUSION_VARIANTS = (*VARIANTS, "ema")
MOD_NAMES = tuple(PARALINGUISTIC.keys())  # ('prosodic', 'spectral', 'voice_quality')
DEFAULT_SWEEP_JOBS = min(4, os.cpu_count() or 4)


def _now() -> str:
    """Gibt die aktuelle Uhrzeit als kompakten String (`HH:MM:SS`) für Log-Ausgaben zurück."""
    return time.strftime("%H:%M:%S")


def _atomic_savez_compressed(path: Path | str, **arrays: np.ndarray) -> None:
    """Schreibt ein komprimiertes `.npz`-Archiv atomar (temporäre `.npz` im Zielordner + `os.replace`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_joblib_dump(obj: Any, path: Path | str) -> None:
    """Speichert ein joblib-Artefakt atomar via temporärer Datei + `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_to_csv(df: pd.DataFrame, path: Path | str) -> None:
    """Schreibt eine Ergebnis-CSV atomar via temporärer Datei + `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp.csv")
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _safe_load_npz_dict(path: Path | str) -> dict[str, np.ndarray] | None:
    """Lädt alle Einträge eines `.npz`-Archivs sauber in ein Dict und schließt das Datei-Handle sofort."""
    try:
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    except Exception as exc:
        print(f"[cache-warn] Konnte {path} nicht lesen ({exc}) -> ignoriere beschädigten Cache.")
        return None

OOD_PRESETS = {
    "ood_concordant_strict": ("ood_concordant.csv", {"include_extended": False, "intensity": None}),
    "ood_standard": ("ood_concordant.csv", {"include_extended": False, "intensity": None}),
    "ood_concordant": ("ood_concordant.csv", {"include_extended": True, "intensity": None}),
    "ood_extended": ("ood_concordant.csv", {"include_extended": True, "intensity": None}),
    "ood_full": ("ood_concordant.csv", {"include_extended": True, "intensity": ("full", "neutral")}),
    "ood_medium": ("ood_concordant.csv", {"include_extended": True, "intensity": ("medium", "neutral")}),
    "ood_conflict_stress": ("ood_conflict_stress.csv", {"include_extended": True, "intensity": None}),
    "ood_paired": ("ood_paired.csv", {"include_extended": True, "intensity": None}),
}


# ---------------------------------------------------------------------------
# Schnelle vektorisierte Stream-Auswertung (identisch zu evaluate.py)
# ---------------------------------------------------------------------------

def prepare_stream_index(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sortiert `df` bei Bedarf nach zusammenhängenden `(stream, t)`-Blöcken und berechnet Slice-Grenzen."""
    if df.empty:
        raise ValueError("Leere Feature-Tabelle übergeben.")

    # Reihenfolge der ersten Stream-Sichtung beibehalten, innerhalb jedes Streams nach `t` sortieren
    stream_order = {s: i for i, s in enumerate(dict.fromkeys(df["stream"]))}
    df_sorted = (
        df.assign(_so=df["stream"].map(stream_order))
        .sort_values(["_so", "t"], kind="mergesort")
        .drop(columns=["_so"])
        .reset_index(drop=True)
    )

    streams = df_sorted["stream"].to_numpy()
    change = np.nonzero(streams[1:] != streams[:-1])[0] + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(df_sorted)]))
    lengths = ends - starts

    seg_emotions = df_sorted["emotion"].to_numpy(dtype=str)
    utt_emotions = seg_emotions[starts]
    times = df_sorted["t"].to_numpy(dtype=float)

    utt_meta = {"stream": streams[starts]}
    for col in ("steer_emotion", "pair_id", "take_role"):
        if col in df_sorted.columns:
            utt_meta[col] = df_sorted[col].to_numpy()[starts]

    return df_sorted, {
        "starts": starts,
        "ends": ends,
        "lengths": lengths,
        "seg_y": seg_emotions,
        "utt_y": utt_emotions,
        "streams": streams,
        "times": times,
        "utt_meta": utt_meta,
    }


def evaluate_proba_matrix(P: np.ndarray, sidx: dict[str, Any]) -> dict[str, Any]:
    """Bewertet eine Segment-Konfidenzmatrix `P` (N_seg, 7) über alle Regeln + Konvergenzkennzahlen."""
    starts = sidx["starts"]
    ends = sidx["ends"]
    lengths = sidx["lengths"]
    seg_y = sidx["seg_y"]
    utt_y = sidx["utt_y"]
    times = sidx["times"]
    utt_meta = sidx["utt_meta"]
    labels = np.asarray(C.LABELS)
    n_labels = len(labels)
    n_utt = len(starts)

    seg_pred_idx = P.argmax(axis=1)
    seg_pred = labels[seg_pred_idx]
    m_seg = compute_metrics(seg_y, seg_pred)

    # Vektorisierte Äußerungs-Mittelwerte und End-Segmente
    mean_P = np.add.reduceat(P, starts, axis=0) / lengths[:, None]
    mean_pred = labels[mean_P.argmax(axis=1)]
    last_pred_idx = seg_pred_idx[ends - 1]
    last_pred = labels[last_pred_idx]

    last5_starts = np.maximum(starts, ends - 5)
    last5_P = np.array([P[s:e].mean(axis=0) for s, e in zip(last5_starts, ends)])
    last5_pred = labels[last5_P.argmax(axis=1)]

    vote_pred_idx = np.empty(n_utt, dtype=int)
    k_stab = np.empty(n_utt, dtype=int)
    t_stab_sec = np.empty(n_utt, dtype=float)
    n_flips = np.empty(n_utt, dtype=int)

    for u, (s, e) in enumerate(zip(starts, ends)):
        p_seq = seg_pred_idx[s:e]
        cnt = np.bincount(p_seq, minlength=n_labels)
        vote_p = cnt / len(p_seq)
        # Tie-Break identisch zu ser.pipeline.decide_all: (vote_p[idx], mean_P[u, idx])
        best_i = 0
        best_key = (vote_p[0], mean_P[u, 0])
        for c_i in range(1, n_labels):
            cand_key = (vote_p[c_i], mean_P[u, c_i])
            if cand_key > best_key:
                best_key = cand_key
                best_i = c_i
        vote_pred_idx[u] = best_i

        fin = p_seq[-1]
        ks = len(p_seq)
        while ks > 1 and p_seq[ks - 2] == fin:
            ks -= 1
        k_stab[u] = ks
        t_stab_sec[u] = times[s + ks - 1] + C.SEGMENT_SEC
        n_flips[u] = int(np.sum(p_seq[1:] != p_seq[:-1])) if len(p_seq) > 1 else 0

    vote_pred = labels[vote_pred_idx]

    m_mean = compute_metrics(utt_y, mean_pred)
    m_last = compute_metrics(utt_y, last_pred)
    m_last5 = compute_metrics(utt_y, last5_pred)
    m_vote = compute_metrics(utt_y, vote_pred)

    multi_mask = lengths >= 2
    corr_mask = (last_pred == utt_y)
    rel_pos = k_stab / lengths

    out = {
        "n_utterances": int(n_utt),
        "n_segments": int(len(P)),
        "seg_WA": m_seg["WA"], "seg_UA": m_seg["UA"], "seg_F1": m_seg["macro_F1"],
        "mean_WA": m_mean["WA"], "mean_UA": m_mean["UA"], "mean_F1": m_mean["macro_F1"],
        "last_WA": m_last["WA"], "last_UA": m_last["UA"], "last_F1": m_last["macro_F1"],
        "last5_WA": m_last5["WA"], "last5_UA": m_last5["UA"], "last5_F1": m_last5["macro_F1"],
        "voting_WA": m_vote["WA"], "voting_UA": m_vote["UA"], "voting_F1": m_vote["macro_F1"],
        "settled_before_end_pct": float(np.mean(k_stab[multi_mask] < lengths[multi_mask])) if np.any(multi_mask) else 0.0,
        "mean_k_stab": float(np.mean(k_stab)),
        "mean_t_stab_sec": float(np.mean(t_stab_sec)),
        "mean_rel_stab_pos": float(np.mean(rel_pos)),
        "correct_mean_k_stab": float(np.mean(k_stab[corr_mask])) if np.any(corr_mask) else np.nan,
        "correct_mean_t_stab_sec": float(np.mean(t_stab_sec[corr_mask])) if np.any(corr_mask) else np.nan,
        "mean_n_flips": float(np.mean(n_flips)),
        "text_pull_mean": np.nan,
        "text_pull_last": np.nan,
        "text_pull_voting": np.nan,
        "pair_switch_mean": np.nan,
        "pair_both_correct_mean": np.nan,
        "pair_switch_last": np.nan,
        "pair_both_correct_last": np.nan,
    }

    # Test 9: Conflict-Stress Text-Pull-Rate
    if "steer_emotion" in utt_meta and set(utt_y) == {"Neutral"}:
        steer = utt_meta["steer_emotion"]
        out["text_pull_mean"] = float(np.mean(mean_pred == steer))
        out["text_pull_last"] = float(np.mean(last_pred == steer))
        out["text_pull_voting"] = float(np.mean(vote_pred == steer))

    # Test 9.1: Paired-Konsistenz / Wechselrate
    if "pair_id" in utt_meta and "take_role" in utt_meta:
        pids = utt_meta["pair_id"]
        roles = utt_meta["take_role"]
        sw_m, bc_m, sw_l, bc_l = [], [], [], []
        for pid in dict.fromkeys(pids):
            n_idx = np.nonzero((pids == pid) & (roles == "neutral"))[0]
            e_idx = np.nonzero((pids == pid) & (roles == "emotional"))[0]
            if len(n_idx) == 0 or len(e_idx) == 0:
                continue
            ni = n_idx[0]
            for ei in e_idx:
                sw_m.append(mean_pred[ni] != mean_pred[ei])
                bc_m.append((mean_pred[ni] == "Neutral") and (mean_pred[ei] == utt_y[ei]))
                sw_l.append(last_pred[ni] != last_pred[ei])
                bc_l.append((last_pred[ni] == "Neutral") and (last_pred[ei] == utt_y[ei]))
        if sw_m:
            out["pair_switch_mean"] = float(np.mean(sw_m))
            out["pair_both_correct_mean"] = float(np.mean(bc_m))
            out["pair_switch_last"] = float(np.mean(sw_l))
            out["pair_both_correct_last"] = float(np.mean(bc_l))

    return out


# ---------------------------------------------------------------------------
# Basismodell- & OOF-Caching (9 Basismodelle je Hop)
# ---------------------------------------------------------------------------

def _resolve_mod_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Löst die Feature-Spaltennamen je paralinguistischem Modul einmalig auf."""
    cols = {}
    for name, cls in PARALINGUISTIC.items():
        m = cls()
        m.select(df.iloc[:1])
        cols[name] = m.columns
    return cols


def _fit_single_base(
    mod_name: str,
    var_name: str,
    cols: Sequence[str],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray | None = None,
) -> Any:
    """Trainiert ein einzelnes Basismodell auf bereits vorbereiteten NumPy-Arrays (exakt wie `BaseModule.fit`)."""
    m = PARALINGUISTIC[mod_name](variant=var_name)
    m.columns = list(cols)
    m.model.fit(X_tr, y_tr)
    if X_va is None:
        return m
    return align_proba(m.model, m.model.predict_proba(X_va))


def load_or_build_full_base(
    df_emodb: pd.DataFrame,
    hop_sec: float,
    n_folds: int = C.FUSION_INNER_FOLDS,
    rebuild: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> tuple[dict[tuple[str, str], Any], dict[tuple[str, str], np.ndarray]]:
    """Lädt bzw. berechnet die 9 Basismodelle + 9 OOF-Konfidenzmatrizen auf der gesamten Emo-DB (für OOD)."""
    model_dir = C.CACHE_DIR / "base_models" / f"hop{hop_sec}"
    oof_path = C.CACHE_DIR / f"sweep_full_oof_hop{hop_sec}_folds{n_folds}.npz"
    expected_models = {(m, v): model_dir / f"{m}_{v}.joblib" for m in MOD_NAMES for v in VARIANTS}

    if not rebuild and oof_path.exists() and all(p.exists() for p in expected_models.values()):
        data = _safe_load_npz_dict(oof_path)
        if data is not None and all(
            f"{m}__{v}" in data and len(data[f"{m}__{v}"]) == len(df_emodb) for m, v in expected_models
        ):
            print(f"[base-cache] lade 9 Vollmodelle & OOF aus {model_dir} / {oof_path.name}")
            models = {k: joblib.load(p) for k, p in expected_models.items()}
            oof = {(m, v): data[f"{m}__{v}"].astype(float) for m, v in expected_models}
            return models, oof

    print(f"[base-build] trainiere 9 Vollmodelle + {9 * n_folds} OOF-Fits (hop={hop_sec}, folds={n_folds}, n_jobs={n_jobs}) ...")
    t0 = time.perf_counter()
    mod_cols = _resolve_mod_columns(df_emodb)

    # 1) Voll-Emo-DB (inkl. Merkmals-Augmentation) einmalig vorbereiten
    df_full_aug = augment_features(df_emodb)
    y_full = df_full_aug["emotion"].to_numpy()
    X_full = {m: np.nan_to_num(df_full_aug[mod_cols[m]].to_numpy(dtype=float)) for m in MOD_NAMES}
    del df_full_aug

    # 2) Folds einmalig augmentieren (5 Splits statt 45x)
    splits = list(GroupKFold(n_splits=n_folds).split(df_emodb, groups=df_emodb["speaker"]))
    fold_X_tr, fold_y_tr, fold_X_va = [], [], []
    for tr, va in splits:
        tr_aug = augment_features(df_emodb.iloc[tr])
        fold_y_tr.append(tr_aug["emotion"].to_numpy())
        fold_X_tr.append({m: np.nan_to_num(tr_aug[mod_cols[m]].to_numpy(dtype=float)) for m in MOD_NAMES})
        fold_X_va.append({m: np.nan_to_num(df_emodb.iloc[va][mod_cols[m]].to_numpy(dtype=float)) for m in MOD_NAMES})
        del tr_aug

    full_tasks = [("full", m, v, -1) for m in MOD_NAMES for v in VARIANTS]
    oof_tasks = [("oof", m, v, f_i) for f_i in range(n_folds) for m in MOD_NAMES for v in VARIANTS]

    def _run_task(kind, m, v, f_i):
        if kind == "full":
            return kind, m, v, f_i, _fit_single_base(m, v, mod_cols[m], X_full[m], y_full)
        p = _fit_single_base(m, v, mod_cols[m], fold_X_tr[f_i][m], fold_y_tr[f_i], fold_X_va[f_i][m])
        return kind, m, v, f_i, p

    results = Parallel(n_jobs=n_jobs, verbose=1)(delayed(_run_task)(*t) for t in (full_tasks + oof_tasks))

    models = {}
    oof = {(m, v): np.zeros((len(df_emodb), len(C.LABELS)), dtype=float) for m in MOD_NAMES for v in VARIANTS}
    for kind, m, v, f_i, payload in results:
        if kind == "full":
            models[(m, v)] = payload
            _atomic_joblib_dump(payload, expected_models[(m, v)])
        else:
            _, va = splits[f_i]
            oof[(m, v)][va] = payload

    del y_full, X_full, fold_X_tr, fold_y_tr, fold_X_va, results
    gc.collect()

    _atomic_savez_compressed(oof_path, **{f"{m}__{v}": arr for (m, v), arr in oof.items()})
    print(f"[base-build] 9 Vollmodelle & OOF atomar gecacht in {time.perf_counter() - t0:.1f}s")
    return models, oof


def load_or_build_loso_base(
    df_emodb: pd.DataFrame,
    hop_sec: float,
    n_folds: int = C.FUSION_INNER_FOLDS,
    rebuild: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
    variants: Sequence[str] = VARIANTS,
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str, str], np.ndarray]]:
    """Lädt bzw. berechnet Basis-Konfidenzen für die 10 Emo-DB LOSO-Folds.

    Unterstützt sowohl partielle Modul/Varianten-Caches als auch Fold-weises Checkpointing & Resume:
    Nach jedem fertig berechneten Sprecher-Fold wird das `.npz`-Archiv atomar aktualisiert.
    """
    cache_path = C.CACHE_DIR / f"sweep_loso_base_hop{hop_sec}_folds{n_folds}.npz"
    speakers = sorted(df_emodb["speaker"].unique())
    spk_arr = df_emodb["speaker"].to_numpy()
    req_pairs = [(m, v) for m in MOD_NAMES for v in variants]

    cache_arrays = {}
    if not rebuild and cache_path.exists():
        loaded = _safe_load_npz_dict(cache_path)
        if loaded is not None:
            cache_arrays = loaded

    def _pair_fully_cached_legacy(m, v):
        t_key = f"test__{m}__{v}"
        if t_key not in cache_arrays or len(cache_arrays[t_key]) != len(df_emodb):
            return False
        return all(
            f"oof__{sp}__{m}__{v}" in cache_arrays
            and len(cache_arrays[f"oof__{sp}__{m}__{v}"]) == int(np.sum(spk_arr != sp))
            for sp in speakers
        )

    legacy_ok = {(m, v): _pair_fully_cached_legacy(m, v) for m, v in req_pairs}

    def _is_fold_done(s, m, v):
        if legacy_ok[(m, v)]:
            return True
        t_key = f"test__{m}__{v}"
        o_key = f"oof__{s}__{m}__{v}"
        d_key = f"done__{s}__{m}__{v}"
        return (
            d_key in cache_arrays and bool(cache_arrays[d_key])
            and t_key in cache_arrays and len(cache_arrays[t_key]) == len(df_emodb)
            and o_key in cache_arrays and len(cache_arrays[o_key]) == int(np.sum(spk_arr != s))
        )

    test_probs, inner_oof = {}, {}
    for m, v in req_pairs:
        t_key = f"test__{m}__{v}"
        if t_key in cache_arrays and len(cache_arrays[t_key]) == len(df_emodb):
            test_probs[(m, v)] = cache_arrays[t_key].astype(float, copy=True)
        else:
            test_probs[(m, v)] = np.zeros((len(df_emodb), len(C.LABELS)), dtype=float)
        for s in speakers:
            if _is_fold_done(s, m, v):
                inner_oof[(s, m, v)] = cache_arrays[f"oof__{s}__{m}__{v}"].astype(float)

    pending_by_speaker = {s: [(m, v) for m, v in req_pairs if not _is_fold_done(s, m, v)] for s in speakers}
    total_pending = sum(len(v) for v in pending_by_speaker.values())
    if total_pending == 0:
        print(f"[loso-cache] lade vollständige LOSO-Basis-Konfidenzen ({len(req_pairs)} Paare) aus {cache_path.name}")
        del cache_arrays
        return test_probs, inner_oof

    n_folds_todo = sum(1 for v in pending_by_speaker.values() if v)
    print(f"[{_now()}] [loso-build] berechne {total_pending} offene (Sprecher, Modul, Variante)-Einträge "
          f"in {n_folds_todo}/{len(speakers)} Folds (hop={hop_sec}, n_jobs={n_jobs}) ...")
    t0 = time.perf_counter()
    mod_cols = _resolve_mod_columns(df_emodb)
    X_raw_all = {m: np.nan_to_num(df_emodb[mod_cols[m]].to_numpy(dtype=float)) for m in MOD_NAMES}
    done_times = []

    for s_idx, s in enumerate(speakers, 1):
        fold_pairs = pending_by_speaker[s]
        if not fold_pairs:
            print(f"  [{_now()}] [LOSO Fold {s_idx:2d}/{len(speakers)} Sprecher {s}] bereits im Checkpoint -> übersprungen")
            continue

        ts = time.perf_counter()
        n_tasks = len(fold_pairs) * (1 + n_folds)
        print(f"  [{_now()}] [LOSO Fold {s_idx:2d}/{len(speakers)} Sprecher {s}] starte {n_tasks} Modell-Fits ...")
        te_mask = (spk_arr == s)
        tr_df = df_emodb[~te_mask]
        needed_mods = sorted({m for m, _ in fold_pairs})

        tr_outer_aug = augment_features(tr_df)
        y_outer = tr_outer_aug["emotion"].to_numpy()
        X_outer_tr = {m: np.nan_to_num(tr_outer_aug[mod_cols[m]].to_numpy(dtype=float)) for m in needed_mods}
        X_outer_te = {m: X_raw_all[m][te_mask] for m in needed_mods}
        del tr_outer_aug

        in_splits = list(GroupKFold(n_splits=n_folds).split(tr_df, groups=tr_df["speaker"]))
        in_X_tr, in_y_tr, in_X_va = [], [], []
        for itr, iva in in_splits:
            itr_aug = augment_features(tr_df.iloc[itr])
            in_y_tr.append(itr_aug["emotion"].to_numpy())
            in_X_tr.append({m: np.nan_to_num(itr_aug[mod_cols[m]].to_numpy(dtype=float)) for m in needed_mods})
            in_X_va.append({m: np.nan_to_num(tr_df.iloc[iva][mod_cols[m]].to_numpy(dtype=float)) for m in needed_mods})
            del itr_aug

        tasks = ([("outer", m, v, -1) for m, v in fold_pairs] +
                 [("inner", m, v, fi) for fi in range(n_folds) for m, v in fold_pairs])

        def _fold_task(kind, m, v, fi):
            if kind == "outer":
                p = _fit_single_base(m, v, mod_cols[m], X_outer_tr[m], y_outer, X_outer_te[m])
            else:
                p = _fit_single_base(m, v, mod_cols[m], in_X_tr[fi][m], in_y_tr[fi], in_X_va[fi][m])
            return kind, m, v, fi, p

        res = Parallel(n_jobs=n_jobs, verbose=1)(delayed(_fold_task)(*t) for t in tasks)
        for m, v in fold_pairs:
            inner_oof[(s, m, v)] = np.zeros((len(tr_df), len(C.LABELS)), dtype=float)

        for kind, m, v, fi, p in res:
            if kind == "outer":
                test_probs[(m, v)][te_mask] = p
            else:
                _, iva = in_splits[fi]
                inner_oof[(s, m, v)][iva] = p

        for m, v in fold_pairs:
            cache_arrays[f"test__{m}__{v}"] = test_probs[(m, v)]
            cache_arrays[f"oof__{s}__{m}__{v}"] = inner_oof[(s, m, v)]
            cache_arrays[f"done__{s}__{m}__{v}"] = np.array(True)

        del y_outer, X_outer_tr, X_outer_te, in_X_tr, in_y_tr, in_X_va, res
        gc.collect()

        _atomic_savez_compressed(cache_path, **cache_arrays)
        fold_dt = time.perf_counter() - ts
        done_times.append(fold_dt)
        rem_folds = n_folds_todo - len(done_times)
        eta_min = (np.mean(done_times) * rem_folds) / 60.0
        print(f"  [{_now()}] [LOSO Fold {s_idx:2d}/{len(speakers)} Sprecher {s}] fertig & atomar gesichert in "
              f"{fold_dt:.1f}s (Rest LOSO hop={hop_sec}: {rem_folds} Folds, ETA ~{eta_min:.1f} min)")

    del X_raw_all, cache_arrays
    gc.collect()
    print(f"[loso-build] alle {len(speakers)} Folds komplett in {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return test_probs, inner_oof


# ---------------------------------------------------------------------------
# Sweep-Ausführung (OOD & Emo-DB LOSO)
# ---------------------------------------------------------------------------

def _variant_id(model_type: str, vp: str, vs: str, vv: str, vf: str) -> str:
    """Erzeugt den kompakten Varianten-Bezeichner (z. B. `PO_SO_VO_FO` oder `spectral:konservativ`)."""
    short = {"konservativ": "K", "cv_optimum": "O", "expressiv": "E", "ema": "EMA", "-": "-"}
    if model_type != "fusion":
        return f"{model_type}:{vp}"
    return f"P{short[vp]}_S{short[vs]}_V{short[vv]}_F{short[vf]}"


def _ling_modes_for(dataset_name: str, ling_arg: str) -> list[bool]:
    """Bestimmt die zu evaluierenden Linguistik-Modi (`[False]`, `[True]` oder `[False, True]`) je Datensatz."""
    if ling_arg == "off":
        return [False]
    if ling_arg == "on":
        return [True]
    if ling_arg == "ood_only":
        return [False] if dataset_name == "emodb" else [False, True]
    return [False, True]


def sweep_emodb_loso(
    df_emodb: pd.DataFrame,
    hop_sec: float,
    test_augs: Sequence[str],
    alphas: Sequence[float],
    ling_modes: Sequence[bool],
    test_probs: dict[tuple[str, str], np.ndarray],
    inner_oof: dict[tuple[str, str, str], np.ndarray],
    include_single: bool = True,
    rebuild_ling: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> list[dict[str, Any]]:
    """Wertet alle 108 Systemvarianten (× Linguistic × Test-Augs × Alphas) + optional 9 Einzelmodule per LOSO aus."""
    rows = []
    speakers = sorted(df_emodb["speaker"].unique())
    spk_arr = df_emodb["speaker"].to_numpy()
    aug_arr = df_emodb["aug"].to_numpy()
    y_all = df_emodb["emotion"].to_numpy()
    streams_all = df_emodb["stream"].to_numpy()
    times_all = df_emodb["t"].to_numpy(dtype=float)

    # Test-Subsets + ggf. Linguistik-Cache je test_aug vorbereiten
    aug_views = {}
    for t_aug in test_augs:
        mask_aug = (aug_arr == t_aug)
        sub_df = df_emodb[mask_aug].copy()
        # Originale Zeilenpositionen merken, um Test-Konfidenzen exakt zuzuordnen
        sub_df["_orig_pos"] = np.nonzero(mask_aug)[0]
        sub_sorted, sidx = prepare_stream_index(sub_df)
        pos_map = sub_sorted["_orig_pos"].to_numpy()
        ling_arr = load_linguistic_cache(sub_sorted, hop_sec=hop_sec, rebuild=rebuild_ling) if True in ling_modes else None
        aug_views[t_aug] = (pos_map, sidx, ling_arr)

    # 1) Optional: 9 Einzelmodule (unabhängig von alpha und Linguistic)
    if include_single:
        for t_aug, (pos_map, sidx, _) in aug_views.items():
            for m in MOD_NAMES:
                for v in VARIANTS:
                    ts = time.perf_counter()
                    P = test_probs[(m, v)][pos_map]
                    metrics = evaluate_proba_matrix(P, sidx)
                    rows.append({
                        "dataset": "emodb",
                        "test_aug": t_aug,
                        "model_type": m,
                        "variant_id": _variant_id(m, v, "-", "-", "-"),
                        "hop_sec": hop_sec,
                        "alpha": np.nan,
                        "use_linguistic": False,
                        "prosodic_variant": v if m == "prosodic" else "-",
                        "spectral_variant": v if m == "spectral" else "-",
                        "vq_variant": v if m == "voice_quality" else "-",
                        "fusion_variant": "-",
                        **metrics,
                        "eval_time_s": round(time.perf_counter() - ts, 4),
                    })

    # 2) 27 Akustik-Kombinationen × 3 Fusions-Varianten über alle 10 LOSO-Folds
    acoustic_combos = list(itertools.product(VARIANTS, VARIANTS, VARIANTS))
    tr_meta_by_spk = {}
    for s in speakers:
        tr_mask = (spk_arr != s)
        tr_meta_by_spk[s] = (
            tr_mask,
            y_all[tr_mask],
            streams_all[tr_mask],
            times_all[tr_mask],
        )

    for alpha in alphas:
        print(f"[sweep emodb] hop={hop_sec} | alpha={alpha} | berechne {27 * len(FUSION_VARIANTS)} Fusions-Varianten über 10 LOSO-Folds ...")

        def _eval_acoustic_combo(vp, vs, vv):
            # P_ac_all sammelt die Stufe-1-Akustik-Fusion für alle Segmente in df_emodb je Fusionsvariante
            P_ac_by_vf = {vf: np.zeros((len(df_emodb), len(C.LABELS)), dtype=float) for vf in FUSION_VARIANTS}
            t_combo = time.perf_counter()
            fm_helper = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha)
            fm_ema = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha, variant="ema")

            for s in speakers:
                tr_mask, y_tr, str_tr, tim_tr = tr_meta_by_spk[s]
                te_mask = ~tr_mask
                probs_tr = {
                    "prosodic": inner_oof[(s, "prosodic", vp)],
                    "spectral": inner_oof[(s, "spectral", vs)],
                    "voice_quality": inner_oof[(s, "voice_quality", vv)],
                }
                probs_te = {
                    "prosodic": test_probs[("prosodic", vp)][te_mask],
                    "spectral": test_probs[("spectral", vs)][te_mask],
                    "voice_quality": test_probs[("voice_quality", vv)][te_mask],
                }
                X_tr = fm_helper._features(probs_tr, fm_helper._batch_history(probs_tr, str_tr, times=tim_tr))
                X_te = fm_helper._features(
                    probs_te, fm_helper._batch_history(probs_te, streams_all[te_mask], times=times_all[te_mask])
                )

                for vf in VARIANTS:
                    clf = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha, variant=vf).model
                    clf.fit(X_tr, y_tr)
                    P_ac_by_vf[vf][te_mask] = align_proba(clf, clf.predict_proba(X_te))
                P_ac_by_vf["ema"][te_mask] = fm_ema.predict_proba(
                    probs_te, streams_all[te_mask], times=times_all[te_mask]
                )

            dt_share = (time.perf_counter() - t_combo) / len(P_ac_by_vf)
            return vp, vs, vv, P_ac_by_vf, dt_share

        # Threads teilen sich die großen Arrays ohne Pickling-Kopien; sklearn DecisionTree gibt das GIL frei
        combo_results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_eval_acoustic_combo)(vp, vs, vv) for vp, vs, vv in acoustic_combos
        )

        fm_ling = FusionModule(PARALINGUISTIC, use_linguistic=True, alpha=alpha)
        for vp, vs, vv, P_ac_by_vf, dt_share in combo_results:
            for vf in FUSION_VARIANTS:
                P_ac_full = P_ac_by_vf[vf]
                for t_aug, (pos_map, sidx, ling_arr) in aug_views.items():
                    P_ac_sub = P_ac_full[pos_map]
                    for use_ling in ling_modes:
                        t_eval = time.perf_counter()
                        P_final = fm_ling._apply_linguistics(P_ac_sub, ling_arr) if use_ling else P_ac_sub
                        metrics = evaluate_proba_matrix(P_final, sidx)
                        rows.append({
                            "dataset": "emodb",
                            "test_aug": t_aug,
                            "model_type": "fusion",
                            "variant_id": _variant_id("fusion", vp, vs, vv, vf),
                            "hop_sec": hop_sec,
                            "alpha": alpha,
                            "use_linguistic": use_ling,
                            "prosodic_variant": vp,
                            "spectral_variant": vs,
                            "vq_variant": vv,
                            "fusion_variant": vf,
                            **metrics,
                            "eval_time_s": round(dt_share + (time.perf_counter() - t_eval), 4),
                        })
        del combo_results
        gc.collect()

    return rows


def _resolve_ood_spec(ds_spec: str) -> tuple[str, Path, dict[str, Any]]:
    """Löst einen OOD-Preset-Namen oder Dateipfad zu `(dataset_name, csv_path, index_kwargs)` auf."""
    if ds_spec in OOD_PRESETS:
        csv_name, kwargs = OOD_PRESETS[ds_spec]
        return ds_spec, C.ROOT / "data" / csv_name, kwargs
    p = Path(ds_spec)
    if not p.is_file():
        p = C.ROOT / ds_spec
    if not p.is_file():
        raise ValueError(f"Unbekannter Datensatz '{ds_spec}'. Erlaubt: 'emodb', {list(OOD_PRESETS)}, oder CSV-Pfad.")
    return p.stem, p, {}


def _load_ood_preset_or_path(
    ds_spec: str,
    hop_sec: float,
    rebuild_features: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> tuple[str, pd.DataFrame]:
    """Lädt die Segment-Feature-Tabelle für einen OOD-Preset-Namen oder direkten CSV-Pfad."""
    ds_name, csv_path, kwargs = _resolve_ood_spec(ds_spec)
    df = load_ood_features(csv_path, rebuild=rebuild_features, hop_sec=hop_sec, n_jobs=n_jobs, **kwargs)
    return ds_name, df


def sweep_ood_datasets(
    df_emodb: pd.DataFrame,
    hop_sec: float,
    ood_specs: Sequence[str],
    alphas: Sequence[float],
    ling_arg: str,
    full_models: dict[tuple[str, str], Any],
    full_oof: dict[tuple[str, str], np.ndarray],
    include_single: bool = True,
    rebuild_features: bool = False,
    rebuild_ling: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> list[dict[str, Any]]:
    """Trainiert alle 108 Fusionsvarianten auf Voll-Emo-DB (~1.5s) und wertet sie auf allen OOD-Datensätzen aus."""
    rows = []
    y_emodb = df_emodb["emotion"].to_numpy()
    streams_emodb = df_emodb["stream"].to_numpy()
    times_emodb = df_emodb["t"].to_numpy(dtype=float)

    # OOD-Tabellen + Basismodell-Konfidenzen + ggf. Linguistik-Cache einmalig je Datensatz laden
    ood_prepared = []
    for spec in ood_specs:
        ds_name, raw_df = _load_ood_preset_or_path(
            spec, hop_sec=hop_sec, rebuild_features=rebuild_features, n_jobs=n_jobs
        )
        df_sorted, sidx = prepare_stream_index(raw_df)
        ling_modes = _ling_modes_for(ds_name, ling_arg)
        ling_arr = load_linguistic_cache(df_sorted, hop_sec=hop_sec, rebuild=rebuild_ling) if True in ling_modes else None
        base_ood_probs = {(m, v): full_models[(m, v)].predict_proba(df_sorted) for m in MOD_NAMES for v in VARIANTS}
        ood_prepared.append((ds_name, sidx, ling_modes, ling_arr, base_ood_probs))

    # 1) Optional: 9 Einzelmodule auf jedem OOD-Datensatz
    if include_single:
        for ds_name, sidx, _, _, base_ood_probs in ood_prepared:
            for m in MOD_NAMES:
                for v in VARIANTS:
                    ts = time.perf_counter()
                    metrics = evaluate_proba_matrix(base_ood_probs[(m, v)], sidx)
                    rows.append({
                        "dataset": ds_name,
                        "test_aug": "none",
                        "model_type": m,
                        "variant_id": _variant_id(m, v, "-", "-", "-"),
                        "hop_sec": hop_sec,
                        "alpha": np.nan,
                        "use_linguistic": False,
                        "prosodic_variant": v if m == "prosodic" else "-",
                        "spectral_variant": v if m == "spectral" else "-",
                        "vq_variant": v if m == "voice_quality" else "-",
                        "fusion_variant": "-",
                        **metrics,
                        "eval_time_s": round(time.perf_counter() - ts, 4),
                    })

    # 2) 108 Fusionsvarianten (81 Bäume + 27 EMA) auf Emo-DB fitten & auf allen OOD-Sets auswerten
    acoustic_combos = list(itertools.product(VARIANTS, VARIANTS, VARIANTS))
    for alpha in alphas:
        print(f"[sweep ood] hop={hop_sec} | alpha={alpha} | trainiere {27 * len(FUSION_VARIANTS)} Fusionsvarianten "
              f"& werte {len(ood_prepared)} OOD-Sets aus ...")
        fm_helper = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha)
        fm_ling = FusionModule(PARALINGUISTIC, use_linguistic=True, alpha=alpha)

        for vp, vs, vv in acoustic_combos:
            probs_oof = {
                "prosodic": full_oof[("prosodic", vp)],
                "spectral": full_oof[("spectral", vs)],
                "voice_quality": full_oof[("voice_quality", vv)],
            }
            X_tr = fm_helper._features(probs_oof, fm_helper._batch_history(probs_oof, streams_emodb, times=times_emodb))

            # OOD-Meta-Features pro Datensatz nur 1x pro Akustik-Kombination (27x statt 81x) bilden
            fm_ema = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha, variant="ema")
            ood_X_list = []
            for ds_name, sidx, ling_modes, ling_arr, base_ood_probs in ood_prepared:
                probs_ood = {
                    "prosodic": base_ood_probs[("prosodic", vp)],
                    "spectral": base_ood_probs[("spectral", vs)],
                    "voice_quality": base_ood_probs[("voice_quality", vv)],
                }
                hist_ood = fm_helper._batch_history(probs_ood, sidx["streams"], times=sidx["times"])
                X_ood = fm_helper._features(probs_ood, hist_ood)
                P_ema_ood = fm_ema.predict_proba(probs_ood, sidx["streams"], times=sidx["times"])
                ood_X_list.append((ds_name, sidx, ling_modes, ling_arr, X_ood, P_ema_ood))

            for vf in FUSION_VARIANTS:
                t_fit = time.perf_counter()
                clf = None
                if vf != "ema":
                    clf = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha, variant=vf).model
                    clf.fit(X_tr, y_emodb)
                fit_dt = time.perf_counter() - t_fit

                for ds_name, sidx, ling_modes, ling_arr, X_ood, P_ema_ood in ood_X_list:
                    P_ac = P_ema_ood if vf == "ema" else align_proba(clf, clf.predict_proba(X_ood))
                    for use_ling in ling_modes:
                        t_ev = time.perf_counter()
                        P_final = fm_ling._apply_linguistics(P_ac, ling_arr) if use_ling else P_ac
                        metrics = evaluate_proba_matrix(P_final, sidx)
                        rows.append({
                            "dataset": ds_name,
                            "test_aug": "none",
                            "model_type": "fusion",
                            "variant_id": _variant_id("fusion", vp, vs, vv, vf),
                            "hop_sec": hop_sec,
                            "alpha": alpha,
                            "use_linguistic": use_ling,
                            "prosodic_variant": vp,
                            "spectral_variant": vs,
                            "vq_variant": vv,
                            "fusion_variant": vf,
                            **metrics,
                            "eval_time_s": round(fit_dt + (time.perf_counter() - t_ev), 4),
                        })

    return rows


def print_summary(res_df: pd.DataFrame) -> None:
    """Gibt eine kompakte Übersicht der Top-Varianten, Entscheidungsregeln, Hops und Linguistik-Effekte aus."""
    fus = res_df[res_df["model_type"] == "fusion"].copy()
    if fus.empty:
        return

    print("\n" + "=" * 88)
    print(f"SWEEP-ZUSAMMENFASSUNG ({len(fus)} Fusions-Läufe, {len(res_df)} Zeilen gesamt)")
    print("=" * 88)

    cols_show = [
        "variant_id", "hop_sec", "use_linguistic",
        "mean_UA", "last_UA", "voting_UA", "mean_WA",
        "settled_before_end_pct", "mean_t_stab_sec",
    ]
    for (ds, t_aug), grp in fus.groupby(["dataset", "test_aug"], sort=False):
        label = f"{ds} ({t_aug})" if ds == "emodb" else ds
        top = grp.sort_values("mean_UA", ascending=False).head(5)[cols_show]
        print(f"\n--- Top-5 nach mean_UA auf [{label}] (n_runs={len(grp)}) ---")
        print(top.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        rule_means = grp[["mean_UA", "last_UA", "last5_UA", "voting_UA", "seg_UA"]].mean()
        print("  Ø UA über alle Varianten: " + " | ".join(f"{k}={v:.4f}" for k, v in rule_means.items()))

        if grp["use_linguistic"].nunique() > 1:
            ling_cmp = grp.groupby("use_linguistic")[["mean_UA", "mean_WA", "last_UA"]].mean()
            d_ua = ling_cmp.loc[True, "mean_UA"] - ling_cmp.loc[False, "mean_UA"]
            d_wa = ling_cmp.loc[True, "mean_WA"] - ling_cmp.loc[False, "mean_WA"]
            print(f"  Linguistik-Effekt (mit - ohne): Δmean_UA={d_ua:+.4f} | Δmean_WA={d_wa:+.4f}")


def _expected_block_rows(
    dataset_name: str,
    ling_arg: str,
    alphas: Sequence[float],
    include_single: bool,
) -> int:
    """Erwartete Zeilenanzahl eines vollständig ausgewerteten `(hop_sec, dataset, test_aug)`-Blocks."""
    n_ling = len(_ling_modes_for(dataset_name, ling_arg))
    n_fus = 27 * len(FUSION_VARIANTS) * len(alphas) * n_ling
    return n_fus + (9 if include_single else 0)


def _preflight_validate(
    want_emodb: bool,
    emodb_augs: Sequence[str],
    ood_specs: Sequence[str],
) -> None:
    """Prüft alle angeforderten Augmentationsnamen & OOD-Index-CSVs VOR dem mehrstündigen Lauf."""
    if want_emodb:
        allowed_augs = {"none", *C.AUGMENTATIONS.keys()}
        bad_augs = [a for a in emodb_augs if a not in allowed_augs]
        if bad_augs:
            raise ValueError(f"Unbekannte --emodb-augs {bad_augs}. Erlaubt: {sorted(allowed_augs)}")
    for spec in ood_specs:
        _, csv_path, kwargs = _resolve_ood_spec(spec)
        index_csv(csv_path, **kwargs)


def main() -> None:
    """CLI-Einstiegspunkt für den vollständigen oder teilweisen Varianten-Sweep."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hops", type=float, nargs="+", default=[0.25, 0.5, 0.75],
                    help="Zu testende Hop-Größen in s (Default: 0.25 0.5 0.75)")
    ap.add_argument("--datasets", nargs="+",
                    default=["emodb", "ood_concordant_strict", "ood_concordant", "ood_conflict_stress", "ood_paired"],
                    help=f"Datensätze: 'emodb', Presets {list(OOD_PRESETS)}, oder CSV-Pfade")
    ap.add_argument("--emodb-augs", nargs="+", default=["none"],
                    help="Emo-DB Test-Augmentationen im LOSO-Sweep (z.B. `none noise_10db`)")
    ap.add_argument("--linguistic", choices=["both", "ood_only", "off", "on"], default="both",
                    help="Linguistik-Modus: both (mit & ohne = Standard), ood_only, off, on")
    ap.add_argument("--alphas", type=float, nargs="+", default=[C.SMOOTHING_ALPHA],
                    help="EMA-Alpha-Werte (Default: C.SMOOTHING_ALPHA = 0.2; optional 0.2 0.5 0.8)")
    ap.add_argument("--folds", type=int, default=C.FUSION_INNER_FOLDS,
                    help="FUSION_INNER_FOLDS für OOF-Konfidenzen (Default: 5)")
    ap.add_argument("--no-single-modules", action="store_true",
                    help="Die 9 Einzelmodule nicht zusätzlich in die Ergebnis-CSV aufnehmen")
    ap.add_argument("--out", type=Path, default=C.RESULTS_DIR / "sweep_variants.csv",
                    help="Zentrale Ergebnis-CSV (Default: results/sweep_variants.csv)")
    ap.add_argument("--resume", action="store_true",
                    help="Bereits vollständige (hop_sec, dataset, test_aug)-Blöcke aus --out übernehmen")
    ap.add_argument("--rebuild-models", action="store_true", help="Basismodell- und OOF-Caches neu berechnen")
    ap.add_argument("--rebuild-features", action="store_true", help="OOD-Feature-Parquets neu berechnen")
    ap.add_argument("--rebuild-linguistic", action="store_true", help="Linguistik-Cache neu berechnen")
    ap.add_argument("--n-jobs", type=int, default=DEFAULT_SWEEP_JOBS,
                    help=f"Parallelisierung (Default: {DEFAULT_SWEEP_JOBS} physische Kerne zum RAM/Swap-Schutz)")
    args = ap.parse_args()

    n_jobs = DEFAULT_SWEEP_JOBS if args.n_jobs < 0 else max(1, args.n_jobs)
    t_start = time.perf_counter()
    want_emodb = "emodb" in args.datasets
    ood_specs = [d for d in args.datasets if d != "emodb"]
    include_single = not args.no_single_modules

    _preflight_validate(want_emodb, args.emodb_augs, ood_specs)

    all_rows = []
    done_blocks = set()
    any_rebuild = args.rebuild_models or args.rebuild_features or args.rebuild_linguistic
    if args.resume and not any_rebuild and args.out.exists():
        try:
            prev_df = pd.read_csv(args.out)
            if {"hop_sec", "dataset", "test_aug", "alpha", "use_linguistic", "model_type"}.issubset(prev_df.columns):
                kept_parts = []
                req_alphas = {round(float(a), 6) for a in args.alphas}
                for (h_val, ds_val, aug_val), grp in prev_df.groupby(["hop_sec", "dataset", "test_aug"], sort=False):
                    exp_n = _expected_block_rows(str(ds_val), args.linguistic, args.alphas, include_single)
                    fus_grp = grp[grp["model_type"] == "fusion"]
                    alphas_ok = set(fus_grp["alpha"].dropna().round(6)) == req_alphas
                    ling_ok = set(fus_grp["use_linguistic"].astype(bool)) == set(_ling_modes_for(str(ds_val), args.linguistic))
                    single_ok = ((grp["model_type"] != "fusion").sum() == (9 if include_single else 0))
                    if len(grp) == exp_n and alphas_ok and ling_ok and single_ok:
                        done_blocks.add((round(float(h_val), 6), str(ds_val), str(aug_val)))
                        kept_parts.append(grp)
                if kept_parts:
                    all_rows.extend(pd.concat(kept_parts, ignore_index=True).to_dict("records"))
                    print(f"[resume] {len(done_blocks)} fertige Ergebnisblöcke ({len(all_rows)} Zeilen) aus {args.out} geladen")
        except Exception as exc:
            print(f"[resume-warn] Konnte {args.out} nicht wiederaufnehmen ({exc}) -> starte Ergebnis-CSV neu.")

    def _flush_out(stage_label):
        if not all_rows:
            return
        _atomic_to_csv(pd.DataFrame(all_rows), args.out)
        print(f"[{_now()}] [checkpoint] {len(all_rows)} Ergebniszeilen atomar gesichert in {args.out} ({stage_label})")

    for hop_idx, hop in enumerate(args.hops, 1):
        hop_key = round(float(hop), 6)
        todo_emodb_augs = [a for a in args.emodb_augs if (hop_key, "emodb", a) not in done_blocks] if want_emodb else []
        todo_ood_specs = [s for s in ood_specs if (hop_key, _resolve_ood_spec(s)[0], "none") not in done_blocks]

        if not todo_emodb_augs and not todo_ood_specs:
            print(f"\n[{_now()}] [resume] HOP {hop_idx}/{len(args.hops)} ({hop}s) bereits vollständig in {args.out} -> übersprungen")
            continue

        print(f"\n{'#' * 88}\n# [{_now()}] HOP {hop_idx}/{len(args.hops)}: hop={hop}s (n_jobs={n_jobs})\n{'#' * 88}")
        df_emodb = load_emodb_features(hop_sec=hop)

        if todo_emodb_augs:
            ling_modes_emodb = _ling_modes_for("emodb", args.linguistic)
            test_probs, inner_oof = load_or_build_loso_base(
                df_emodb, hop_sec=hop, n_folds=args.folds, rebuild=args.rebuild_models, n_jobs=n_jobs
            )
            all_rows.extend(sweep_emodb_loso(
                df_emodb, hop_sec=hop, test_augs=todo_emodb_augs, alphas=args.alphas,
                ling_modes=ling_modes_emodb, test_probs=test_probs, inner_oof=inner_oof,
                include_single=include_single, rebuild_ling=args.rebuild_linguistic, n_jobs=n_jobs,
            ))
            del test_probs, inner_oof
            gc.collect()
            _flush_out(f"hop={hop} emodb")

        if todo_ood_specs:
            full_models, full_oof = load_or_build_full_base(
                df_emodb, hop_sec=hop, n_folds=args.folds, rebuild=args.rebuild_models, n_jobs=n_jobs
            )
            all_rows.extend(sweep_ood_datasets(
                df_emodb, hop_sec=hop, ood_specs=todo_ood_specs, alphas=args.alphas, ling_arg=args.linguistic,
                full_models=full_models, full_oof=full_oof, include_single=include_single,
                rebuild_features=args.rebuild_features, rebuild_ling=args.rebuild_linguistic, n_jobs=n_jobs,
            ))
            del full_models, full_oof
            gc.collect()
            _flush_out(f"hop={hop} ood")

        del df_emodb
        gc.collect()

    res_df = pd.DataFrame(all_rows)
    _atomic_to_csv(res_df, args.out)
    print_summary(res_df)
    print(f"\n[sweep] {len(res_df)} Ergebniszeilen gespeichert in {args.out} "
          f"(Gesamtlaufzeit: {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
