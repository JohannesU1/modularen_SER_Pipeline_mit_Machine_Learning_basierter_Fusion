# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Etappe 1.6: Rauschempfindlichkeit (Emo-DB LOSO) mit ungesehenem Störgeräusch `test_noise.wav`.

Vergleicht über Clean -> 20 dB -> 10 dB -> 5 dB:
  - Stärkstes Einzelmodul: `spectral:konservativ` (`hop=0.5`)
  - Baseline:             `ref_01_baseline` (`PO_SO_VO_FO`, `hop=0.5`, `alpha=0.2`)
  - Top 4 Emo-Modelle:    `ref_02_emo_tree_orig`, `ref_03_emo_tree_noise`,
                          `ref_04_emo_ema_orig`, `ref_05_emo_ema_noise`
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import classification_report  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import config as C  # noqa: E402
from ser.features import extract  # noqa: E402
from ser.fusion import FusionModule  # noqa: E402
from ser.modules import PARALINGUISTIC  # noqa: E402
from ser.preprocessing import load_audio, preprocess  # noqa: E402
from scripts.export_reference_models import REFERENCE_ROSTER  # noqa: E402
from scripts.sweep_variants import (  # noqa: E402
    DEFAULT_SWEEP_JOBS,
    _atomic_savez_compressed,
    _atomic_to_csv,
    _fit_single_base,
    _resolve_mod_columns,
    _safe_load_npz_dict,
    evaluate_proba_matrix,
    prepare_stream_index,
)
from training.augmentation import add_noise, augment_features  # noqa: E402
from training.dataset import _atomic_to_parquet, index_emodb, load_emodb_features  # noqa: E402

NOISE_WAV_DEFAULT: Path = C.ROOT / "data" / "Eigene_Noise" / "test_noise.wav"
SNR_LEVELS: tuple[int, ...] = (20, 10, 5)
TARGET_MODEL_IDS: tuple[str, ...] = (
    "ref_01_baseline",
    "ref_02_emo_tree_orig",
    "ref_03_emo_tree_noise",
    "ref_04_emo_ema_orig",
    "ref_05_emo_ema_noise",
)


def _extract_speaker_snr(
    speaker_df: pd.DataFrame,
    snr_db: float,
    noise_wav: Path | str,
    hop_sec: float,
) -> list[dict[str, Any]]:
    """Erzeugt deterministische Test-Segmente für alle Dateien eines Sprechers bei gegebener SNR."""
    rng = np.random.default_rng(C.SEED)
    tag = f"test_noise_{snr_db:g}db"
    rows: list[dict[str, Any]] = []
    for meta in speaker_df.to_dict("records"):
        y = load_audio(meta["path"])
        y_noisy = add_noise(y, snr_db=snr_db, rng=rng, noise_path=noise_wav)
        for t, seg, _ in preprocess(y_noisy, hop_sec=hop_sec):
            rows.append({**meta, "aug": tag, "stream": f"{meta['file']}|{tag}", "t": t, **extract(seg, C.SR)})
    return rows


def load_or_build_ext_noise_features(
    hop_sec: float,
    noise_wav: Path | str = NOISE_WAV_DEFAULT,
    snr_levels: Sequence[int] = SNR_LEVELS,
    rebuild: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> pd.DataFrame:
    """Lädt bzw. extrahiert Emo-DB-Testsegmente mit externem Störgeräusch (`emodb_test_noise_hop<h>.parquet`)."""
    cache_path = C.CACHE_DIR / f"emodb_test_noise_hop{hop_sec}.parquet"
    if cache_path.exists() and not rebuild:
        print(f"[ext-cache] lade {cache_path}")
        return pd.read_parquet(cache_path)

    if not Path(noise_wav).is_file():
        raise FileNotFoundError(f"Externe Störgeräusch-Datei fehlt: {noise_wav}")

    emodb_idx = index_emodb()
    speakers = sorted(emodb_idx["speaker"].unique())
    tasks = [(snr, sp, emodb_idx[emodb_idx["speaker"] == sp].copy()) for snr in snr_levels for sp in speakers]
    print(f"[ext-features] extrahiere {len(tasks)} (SNR, Sprecher)-Batches (hop={hop_sec}, noise={Path(noise_wav).name}) ...")
    t0 = time.perf_counter()
    batches = Parallel(n_jobs=n_jobs, verbose=1)(
        delayed(_extract_speaker_snr)(sp_df, snr, noise_wav, hop_sec) for snr, _, sp_df in tasks
    )
    rows = [r for batch in batches for r in batch]
    df = pd.DataFrame(rows)
    _atomic_to_parquet(df, cache_path, index=False)
    print(f"[ext-features] {len(df)} Segmente gecacht in {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return df


def required_pairs_for_hop(hop_sec: float) -> list[tuple[str, str]]:
    """Liefert exakt die `(modul, variante)`-Paare, die für Abschnitt 1.6 bei `hop_sec` nötig sind."""
    pairs: set[tuple[str, str]] = set()
    if np.isclose(hop_sec, 0.5):
        pairs.add(("spectral", "konservativ"))
    for spec in REFERENCE_ROSTER:
        if spec["model_id"] in TARGET_MODEL_IDS and np.isclose(spec["hop_sec"], hop_sec):
            for m, v in spec["variants"].items():
                pairs.add((m, v))
    return sorted(pairs)


def load_or_build_ext_loso_probs(
    df_emodb: pd.DataFrame,
    df_ext: pd.DataFrame,
    hop_sec: float,
    rebuild: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> dict[tuple[str, str], np.ndarray]:
    """Trainiert je Sprecherfold nur die benötigten äußeren Basismodelle und sagt auf `df_ext` vorher."""
    req_pairs = required_pairs_for_hop(hop_sec)
    cache_path = C.CACHE_DIR / f"emodb_test_noise_loso_hop{hop_sec}.npz"

    if not rebuild and cache_path.exists():
        loaded = _safe_load_npz_dict(cache_path)
        if loaded is not None and all(
            f"test__{m}__{v}" in loaded and len(loaded[f"test__{m}__{v}"]) == len(df_ext)
            for m, v in req_pairs
        ):
            print(f"[ext-loso] lade {len(req_pairs)} Konfidenzmatrizen aus {cache_path.name}")
            return {(m, v): loaded[f"test__{m}__{v}"].astype(float) for m, v in req_pairs}

    print(f"[ext-loso] berechne {len(req_pairs)} (Modul, Variante)-Paare über 10 LOSO-Folds (hop={hop_sec}) ...")
    t0 = time.perf_counter()
    mod_cols = _resolve_mod_columns(df_emodb)
    speakers = sorted(df_emodb["speaker"].unique())
    tr_spk_arr = df_emodb["speaker"].to_numpy()
    ext_spk_arr = df_ext["speaker"].to_numpy()

    needed_mods = sorted({m for m, _ in req_pairs})
    X_ext_all = {m: np.nan_to_num(df_ext[mod_cols[m]].to_numpy(dtype=float)) for m in needed_mods}
    out_probs = {(m, v): np.zeros((len(df_ext), len(C.LABELS)), dtype=float) for m, v in req_pairs}

    for s_idx, sp in enumerate(speakers, 1):
        ts = time.perf_counter()
        tr_df = df_emodb[tr_spk_arr != sp]
        ext_mask = ext_spk_arr == sp
        tr_aug = augment_features(tr_df)
        y_tr = tr_aug["emotion"].to_numpy()
        X_tr = {m: np.nan_to_num(tr_aug[mod_cols[m]].to_numpy(dtype=float)) for m in needed_mods}
        X_te = {m: X_ext_all[m][ext_mask] for m in needed_mods}
        del tr_aug

        res = Parallel(n_jobs=n_jobs)(
            delayed(lambda m, v: (m, v, _fit_single_base(m, v, mod_cols[m], X_tr[m], y_tr, X_te[m])))(m, v)
            for m, v in req_pairs
        )
        for m, v, p in res:
            out_probs[(m, v)][ext_mask] = p

        del y_tr, X_tr, X_te, res
        gc.collect()
        print(f"  [LOSO {s_idx:2d}/{len(speakers)} Sprecher {sp}] fertig in {time.perf_counter() - ts:.1f}s")

    _atomic_savez_compressed(cache_path, **{f"test__{m}__{v}": arr for (m, v), arr in out_probs.items()})
    print(f"[ext-loso] gespeichert in {cache_path} ({time.perf_counter() - t0:.1f}s)")
    return out_probs


def _emotion_recalls_mean(P: np.ndarray, sidx: dict[str, Any]) -> dict[str, float]:
    """Berechnet klassenweise Recalls und F1-Scores (`mean` auf Äußerungsebene) passend zu `evaluate_proba_matrix`."""
    starts = sidx["starts"]
    lengths = sidx["lengths"]
    utt_y = sidx["utt_y"]
    mean_P = np.add.reduceat(P, starts, axis=0) / lengths[:, None]
    mean_pred = np.asarray(C.LABELS)[mean_P.argmax(axis=1)]
    rep = classification_report(utt_y, mean_pred, labels=C.LABELS, output_dict=True, zero_division=0)
    return {
        **{f"recall_{lbl}": float(rep[lbl]["recall"]) for lbl in C.LABELS},
        **{f"f1_{lbl}": float(rep[lbl]["f1-score"]) for lbl in C.LABELS},
    }


def run_section_1_6(
    noise_wav: Path | str = NOISE_WAV_DEFAULT,
    rebuild: bool = False,
    n_jobs: int = DEFAULT_SWEEP_JOBS,
) -> pd.DataFrame:
    """Führt Abschnitt 1.6 komplett aus und schreibt `results/tables/raw_1_6_external_noise.csv`."""
    hops = (0.5, 0.25)
    roster_by_id = {s["model_id"]: s for s in REFERENCE_ROSTER}
    rows: list[dict[str, Any]] = []

    for hop in hops:
        df_emodb = load_emodb_features(hop_sec=hop)
        df_ext = load_or_build_ext_noise_features(hop_sec=hop, noise_wav=noise_wav, rebuild=rebuild, n_jobs=n_jobs)
        ext_probs = load_or_build_ext_loso_probs(df_emodb, df_ext, hop_sec=hop, rebuild=rebuild, n_jobs=n_jobs)

        base_cache_path = C.CACHE_DIR / f"sweep_loso_base_hop{hop}_folds{C.FUSION_INNER_FOLDS}.npz"
        with np.load(base_cache_path) as base_npz:
            base_arrays = {k: base_npz[k] for k in base_npz.files}

        # Clean ('none') vs externe SNRs vorbereiten
        clean_mask = (df_emodb["aug"] == "none").to_numpy()
        clean_sub = df_emodb[clean_mask].copy()
        clean_sub["_orig_pos"] = np.nonzero(clean_mask)[0]
        clean_sorted, clean_sidx = prepare_stream_index(clean_sub)
        clean_pos = clean_sorted["_orig_pos"].to_numpy()

        ext_views: dict[int, tuple[str, np.ndarray, dict[str, Any]]] = {}
        for snr in SNR_LEVELS:
            tag = f"test_noise_{snr:g}db"
            m_snr = (df_ext["aug"] == tag).to_numpy()
            sub = df_ext[m_snr].copy()
            sub["_orig_pos"] = np.nonzero(m_snr)[0]
            sub_sorted, sidx = prepare_stream_index(sub)
            ext_views[snr] = (tag, sub_sorted["_orig_pos"].to_numpy(), sidx)

        speakers = sorted(df_emodb["speaker"].unique())
        emodb_spk = df_emodb["speaker"].to_numpy()
        emodb_y = df_emodb["emotion"].to_numpy()
        emodb_str = df_emodb["stream"].to_numpy()
        emodb_tim = df_emodb["t"].to_numpy(dtype=float)

        # 1) Stärkstes Einzelmodul auf hop=0.5 (spectral:konservativ)
        if np.isclose(hop, 0.5):
            p_clean = base_arrays["test__spectral__konservativ"].astype(float)[clean_pos]
            m_clean = evaluate_proba_matrix(p_clean, clean_sidx)
            rows.append(
                {
                    "model_id": "single_spectral_konservativ",
                    "short_name": "Einzelmodul Spectral (K)",
                    "variant_id": "spectral:konservativ",
                    "model_type": "spectral",
                    "hop_sec": hop,
                    "alpha": np.nan,
                    "condition": "Clean",
                    "snr_db": np.inf,
                    **m_clean,
                    **_emotion_recalls_mean(p_clean, clean_sidx),
                }
            )
            for snr, (_, pos_map, sidx) in ext_views.items():
                p_snr = ext_probs[("spectral", "konservativ")][pos_map]
                m_snr = evaluate_proba_matrix(p_snr, sidx)
                rows.append(
                    {
                        "model_id": "single_spectral_konservativ",
                        "short_name": "Einzelmodul Spectral (K)",
                        "variant_id": "spectral:konservativ",
                        "model_type": "spectral",
                        "hop_sec": hop,
                        "alpha": np.nan,
                        "condition": f"{snr} dB",
                        "snr_db": float(snr),
                        **m_snr,
                        **_emotion_recalls_mean(p_snr, sidx),
                    }
                )

        # 2) Relevante Fusionsmodelle bei diesem hop
        for mid in TARGET_MODEL_IDS:
            spec = roster_by_id[mid]
            if not np.isclose(spec["hop_sec"], hop):
                continue
            v_map = spec["variants"]
            f_var = spec["fusion_variant"]
            alpha = spec["alpha"]

            P_clean_full = np.zeros((len(df_emodb), len(C.LABELS)), dtype=float)
            P_ext_full = np.zeros((len(df_ext), len(C.LABELS)), dtype=float)
            ext_spk = df_ext["speaker"].to_numpy()

            for sp in speakers:
                tr_mask = emodb_spk != sp
                te_clean_mask = ~tr_mask
                te_ext_mask = ext_spk == sp

                fm = FusionModule(
                    PARALINGUISTIC,
                    use_linguistic=False,
                    alpha=alpha,
                    pause_sec=C.SMOOTHING_PAUSE_SEC,
                    variant=f_var,
                )
                if f_var != "ema":
                    probs_oof = {m: base_arrays[f"oof__{sp}__{m}__{v_map[m]}"].astype(float) for m in PARALINGUISTIC}
                    fm.fit(probs_oof, emodb_y[tr_mask], emodb_str[tr_mask], times=emodb_tim[tr_mask])

                probs_te_clean = {
                    m: base_arrays[f"test__{m}__{v_map[m]}"].astype(float)[te_clean_mask]
                    for m in PARALINGUISTIC
                }
                P_clean_full[te_clean_mask] = fm.predict_proba(
                    probs_te_clean, emodb_str[te_clean_mask], times=emodb_tim[te_clean_mask]
                )

                probs_te_ext = {m: ext_probs[(m, v_map[m])][te_ext_mask] for m in PARALINGUISTIC}
                P_ext_full[te_ext_mask] = fm.predict_proba(
                    probs_te_ext,
                    df_ext.loc[te_ext_mask, "stream"].to_numpy(),
                    times=df_ext.loc[te_ext_mask, "t"].to_numpy(dtype=float),
                )

            p_clean = P_clean_full[clean_pos]
            m_clean = evaluate_proba_matrix(p_clean, clean_sidx)
            rows.append(
                {
                    "model_id": mid,
                    "short_name": spec["short_name"],
                    "variant_id": spec["variant_id"],
                    "model_type": "fusion",
                    "hop_sec": hop,
                    "alpha": alpha,
                    "condition": "Clean",
                    "snr_db": np.inf,
                    **m_clean,
                    **_emotion_recalls_mean(p_clean, clean_sidx),
                }
            )

            for snr, (_, pos_map, sidx) in ext_views.items():
                p_snr = P_ext_full[pos_map]
                m_snr = evaluate_proba_matrix(p_snr, sidx)
                rows.append(
                    {
                        "model_id": mid,
                        "short_name": spec["short_name"],
                        "variant_id": spec["variant_id"],
                        "model_type": "fusion",
                        "hop_sec": hop,
                        "alpha": alpha,
                        "condition": f"{snr} dB",
                        "snr_db": float(snr),
                        **m_snr,
                        **_emotion_recalls_mean(p_snr, sidx),
                    }
                )

        del base_arrays, df_emodb, df_ext, ext_probs
        gc.collect()

    out_df = pd.DataFrame(rows)
    out_csv = C.RESULTS_DIR / "tables" / "raw_1_6_external_noise.csv"
    _atomic_to_csv(out_df, out_csv)
    print(f"[1.6] {len(out_df)} Ergebniszeilen gespeichert in {out_csv}")
    return out_df


def main() -> None:
    """CLI-Einstiegspunkt für die externe Rausch-Evaluation (Abschnitt 1.6)."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--noise-wav", type=Path, default=NOISE_WAV_DEFAULT)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=DEFAULT_SWEEP_JOBS)
    args = ap.parse_args()
    run_section_1_6(noise_wav=args.noise_wav, rebuild=args.rebuild, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
