"""Evaluation gemäß Proposal (Abschnitt 6) & Varianten-Tests. Ergebnisse -> results/.

Aufruf-Beispiele (im Ordner Pipeline/):
  Exp. 1-3  Einzelmodule, LOSO:   python -m training.evaluate loso --module prosodic --variant konservativ
  Exp. 4    Gesamtsystem, LOSO:   python -m training.evaluate loso --module fusion --rules mean last voting
  Exp. 5    Out-of-Domain:        python -m training.evaluate ood --index data/ood_concordant.csv [--disable linguistic]
  Exp. 6    Rauschen, LOSO:       python -m training.evaluate loso --module fusion --test-aug noise_10db
  Test 5    Externes Rauschen:    python -m training.evaluate loso --module spectral --noise-wav noise.wav --snr-db 10
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)

from ser import config as C
from ser.features import extract
from ser.fusion import FusionModule
from ser.modules import PARALINGUISTIC
from ser.modules.base import normalize_variant
from ser.preprocessing import load_audio, preprocess
from training.augmentation import add_noise, augment_features
from training.dataset import (
    index_csv,
    index_emodb,
    load_emodb_features,
    load_linguistic_cache,
)
from training.train import FUSION_VARIANT_CHOICES, VARIANT_CHOICES, module_probs, resolve_variants, train_all

matplotlib.use("Agg")

ALL_RULES = ("mean", "last", "last5", "voting")
DEFAULT_RULES = ("mean", "last", "last5", "voting")


def compute_metrics(y_true: Sequence[str] | np.ndarray, y_pred: Sequence[str] | np.ndarray) -> dict[str, Any]:
    """Berechnet WA, UA (balanced_accuracy) und Macro-F1 warnungsfrei (auch bei 1-Klassen-OOD-Subsets)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        warnings.filterwarnings("ignore", message="A single label was found in 'y_true' and 'y_pred'")
        ua = float(balanced_accuracy_score(y_true, y_pred))
    return {
        "n": int(len(y_true)),
        "WA": float(accuracy_score(y_true, y_pred)),
        "UA": ua,
        "macro_F1": float(f1_score(y_true, y_pred, labels=C.LABELS, average="macro", zero_division=0)),
    }


def report(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    name: str,
    save_cm: bool = True,
    results_csv: Path | str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Berechnet WA, UA und Macro-F1, speichert optional die Konfusionsmatrix und hängt an `results.csv` an."""
    res = {"experiment": name, **compute_metrics(y_true, y_pred)}
    if verbose:
        print(f"\n=== {name} ===  WA={res['WA']:.3f}  UA={res['UA']:.3f}  F1={res['macro_F1']:.3f}  (n={res['n']})")
        print(classification_report(y_true, y_pred, labels=C.LABELS, zero_division=0))

    out_csv = Path(results_csv) if results_csv is not None else (C.RESULTS_DIR / "results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if save_cm:
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        disp = ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=C.LABELS, normalize="true",
            values_format=".2f", xticks_rotation=45, colorbar=False,
        )
        disp.ax_.set_title(name)
        disp.figure_.tight_layout()
        disp.figure_.savefig(C.RESULTS_DIR / f"cm_{name}.png", dpi=150)
        plt.close(disp.figure_)

    pd.DataFrame([res]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    return res


def utterance_decisions(seg_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregiert Segment-Konfidenzen je `stream` exakt wie `ser.pipeline.decide_all`.

    Rückgabe:
        DataFrame mit Spalten `stream`, `emotion`, `n_segments`, `mean`, `last`, `last5`, `voting`.
    """
    extra_cols = [c for c in ("pair_id", "take_role", "steer_emotion", "original_intensity", "mapping_tier")
                  if c in seg_df.columns]
    rows = []
    for stream, grp in seg_df.groupby("stream", sort=False):
        P = grp[C.LABELS].to_numpy(dtype=float)
        seg_preds = [C.LABELS[idx] for idx in P.argmax(axis=1)]
        mean_p = P.mean(axis=0)
        last_p = P[-1]
        last5_p = P[-5:].mean(axis=0)
        counts = Counter(seg_preds)
        vote_p = np.array([counts[lbl] / len(seg_preds) for lbl in C.LABELS], dtype=float)
        best_vote_idx = max(range(len(C.LABELS)), key=lambda idx: (vote_p[idx], mean_p[idx]))

        row = {
            "stream": stream,
            "emotion": grp["emotion"].iloc[0],
            "n_segments": len(P),
            "mean": C.LABELS[int(mean_p.argmax())],
            "last": C.LABELS[int(last_p.argmax())],
            "last5": C.LABELS[int(last5_p.argmax())],
            "voting": C.LABELS[best_vote_idx],
        }
        for c in extra_cols:
            row[c] = grp[c].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_convergence(
    seg_df: pd.DataFrame,
    name: str | None = None,
    out_dir: Path | str = C.RESULTS_DIR,
    save_files: bool = True,
    verbose: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Exp. 4.1 & Test 10: Frühklassifikation & Stabilität des Last-Segment-Verfahrens.

    1) Kumulative Genauigkeit nach k = 1, 2, ... Segmenten (`last@k`, `mean@k`, `voting@k`),
       sowohl auf allen noch aktiven Streams (Länge >= k) als auch über alle Äußerungen (kürzere Streams
       behalten ihr finales Ergebnis = `held_*`).
    2) Stabilitätspunkt `k_stab` je Äußerung: frühestes Segment k (1-basiert), ab dem die Segment-Vorhersage
       bis zum Ende unverändert gleich der finalen `last`-Vorhersage bleibt (`k_stab < n_segments` bedeutet:
       finales Ergebnis steht bereits VOR dem Ende stabil fest).
    """
    if seg_df.empty:
        return {}, pd.DataFrame(), pd.DataFrame()

    streams_data = []
    utt_rows = []
    for stream, grp in seg_df.groupby("stream", sort=False):
        P = grp[C.LABELS].to_numpy(dtype=float)
        T = grp["t"].to_numpy(dtype=float) if "t" in grp.columns else np.arange(len(P), dtype=float) * C.HOP_SEC
        y_true = grp["emotion"].iloc[0]
        preds = [C.LABELS[idx] for idx in P.argmax(axis=1)]
        n_seg = len(preds)
        final_pred = preds[-1]

        k_stab = n_seg
        while k_stab > 1 and preds[k_stab - 2] == final_pred:
            k_stab -= 1

        k_first_true = next((i + 1 for i, p in enumerate(preds) if p == y_true), None)
        t_stab_end = float(T[k_stab - 1]) + C.SEGMENT_SEC
        t_total_end = float(T[-1]) + C.SEGMENT_SEC
        n_flips = sum(1 for a, b in zip(preds[:-1], preds[1:]) if a != b)

        streams_data.append((y_true, P, preds, final_pred))
        utt_rows.append({
            "stream": stream,
            "emotion": y_true,
            "final_last": final_pred,
            "final_correct": final_pred == y_true,
            "n_segments": n_seg,
            "k_stab": k_stab,
            "settled_before_end": k_stab < n_seg,
            "t_stab_start_s": float(T[k_stab - 1]),
            "t_stab_audio_s": t_stab_end,
            "t_total_audio_s": t_total_end,
            "saved_segments": n_seg - k_stab,
            "saved_sec": max(0.0, t_total_end - t_stab_end),
            "rel_stab_pos": k_stab / n_seg,
            "n_flips": n_flips,
            "k_first_true": k_first_true if k_first_true is not None else np.nan,
            "t_first_true_audio_s": (float(T[k_first_true - 1]) + C.SEGMENT_SEC) if k_first_true is not None else np.nan,
        })

    utt_conv = pd.DataFrame(utt_rows)
    multi = utt_conv[utt_conv["n_segments"] >= 2]
    corr = utt_conv[utt_conv["final_correct"]]
    corr_multi = corr[corr["n_segments"] >= 2]
    wrong = utt_conv[~utt_conv["final_correct"]]

    summary = {
        "experiment": name or "",
        "n_utterances": int(len(utt_conv)),
        "n_multi_seg": int(len(multi)),
        "settled_before_end_pct": float(multi["settled_before_end"].mean()) if len(multi) else 0.0,
        "mean_n_segments": float(utt_conv["n_segments"].mean()),
        "mean_k_stab": float(utt_conv["k_stab"].mean()),
        "median_k_stab": float(utt_conv["k_stab"].median()),
        "mean_t_stab_sec": float(utt_conv["t_stab_audio_s"].mean()),
        "mean_saved_sec": float(utt_conv["saved_sec"].mean()),
        "mean_rel_stab_pos": float(utt_conv["rel_stab_pos"].mean()),
        "mean_n_flips": float(utt_conv["n_flips"].mean()),
        "n_correct_last": int(len(corr)),
        "correct_settled_before_end_pct": float(corr_multi["settled_before_end"].mean()) if len(corr_multi) else np.nan,
        "correct_mean_k_stab": float(corr["k_stab"].mean()) if len(corr) else np.nan,
        "correct_mean_t_stab_sec": float(corr["t_stab_audio_s"].mean()) if len(corr) else np.nan,
        "correct_mean_rel_stab_pos": float(corr["rel_stab_pos"].mean()) if len(corr) else np.nan,
        "correct_mean_t_first_true_sec": float(corr["t_first_true_audio_s"].mean()) if len(corr) else np.nan,
        "wrong_mean_k_stab": float(wrong["k_stab"].mean()) if len(wrong) else np.nan,
        "wrong_mean_t_stab_sec": float(wrong["t_stab_audio_s"].mean()) if len(wrong) else np.nan,
        "wrong_mean_n_flips": float(wrong["n_flips"].mean()) if len(wrong) else np.nan,
    }

    # Kumulative Auswertung nach k = 1 .. K_max Segmenten
    max_k = int(utt_conv["n_segments"].max())
    k_rows = []
    y_all = [d[0] for d in streams_data]
    final_all = [d[3] for d in streams_data]

    for k in range(1, max_k + 1):
        act_y, act_last, act_mean, act_vote, act_final = [], [], [], [], []
        held_last, held_mean, held_vote = [], [], []

        for y_true, P, preds, final_pred in streams_data:
            kk = min(k, len(preds))
            p_sub = P[:kk]
            preds_sub = preds[:kk]
            m_p = p_sub.mean(axis=0)
            m_pred = C.LABELS[int(m_p.argmax())]
            l_pred = preds_sub[-1]
            cnt = Counter(preds_sub)
            v_idx = max(range(len(C.LABELS)), key=lambda idx: (cnt[C.LABELS[idx]] / kk, m_p[idx]))
            v_pred = C.LABELS[v_idx]

            held_last.append(l_pred)
            held_mean.append(m_pred)
            held_vote.append(v_pred)

            if len(preds) >= k:
                act_y.append(y_true)
                act_last.append(l_pred)
                act_mean.append(m_pred)
                act_vote.append(v_pred)
                act_final.append(final_pred)

        m_held_last = compute_metrics(y_all, held_last)
        m_held_mean = compute_metrics(y_all, held_mean)
        m_held_vote = compute_metrics(y_all, held_vote)
        m_act_last = compute_metrics(act_y, act_last)
        m_act_mean = compute_metrics(act_y, act_mean)
        m_act_vote = compute_metrics(act_y, act_vote)

        k_rows.append({
            "k": k,
            "n_active": len(act_y),
            "active_last_WA": m_act_last["WA"],
            "active_last_UA": m_act_last["UA"],
            "active_mean_WA": m_act_mean["WA"],
            "active_mean_UA": m_act_mean["UA"],
            "active_voting_WA": m_act_vote["WA"],
            "active_voting_UA": m_act_vote["UA"],
            "active_agree_final_last": float(np.mean([a == b for a, b in zip(act_last, act_final)])),
            "held_last_WA": m_held_last["WA"],
            "held_last_UA": m_held_last["UA"],
            "held_last_F1": m_held_last["macro_F1"],
            "held_mean_WA": m_held_mean["WA"],
            "held_mean_UA": m_held_mean["UA"],
            "held_voting_WA": m_held_vote["WA"],
            "held_voting_UA": m_held_vote["UA"],
            "held_agree_final_last": float(np.mean([a == b for a, b in zip(held_last, final_all)])),
        })

    k_df = pd.DataFrame(k_rows)

    # Früh-Einrast-Verteilung: wie viele Dateien rasten >= m Segmente vor Ende ununterbrochen ein?
    early_rows = []
    for m in range(max_k):
        elig = utt_conv[utt_conv["n_segments"] >= m + 1]
        if elig.empty:
            break
        n_settled = int((elig["saved_segments"] >= m).sum())
        corr_elig = elig[elig["final_correct"]]
        n_corr_settled = int((corr_elig["saved_segments"] >= m).sum()) if len(corr_elig) else 0
        early_rows.append({
            "min_saved_segments": m,
            "n_eligible": int(len(elig)),
            "n_settled": n_settled,
            "pct_of_eligible": float(n_settled / len(elig)),
            "pct_of_all": float(n_settled / len(utt_conv)),
            "n_correct_eligible": int(len(corr_elig)),
            "n_correct_settled": n_corr_settled,
            "correct_pct_of_eligible": float(n_corr_settled / len(corr_elig)) if len(corr_elig) else np.nan,
        })
    early_df = pd.DataFrame(early_rows)

    if save_files and name:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        k_df.to_csv(out_dir / f"convergence_k_{name}.csv", index=False)
        early_df.to_csv(out_dir / f"convergence_early_{name}.csv", index=False)
        sum_csv = out_dir / "convergence_summary.csv"
        pd.DataFrame([summary]).to_csv(sum_csv, mode="a", header=not sum_csv.exists(), index=False)

    if verbose:
        print(
            f"\n[Konvergenz {name}] Vor Ende stabil (N>=2): {summary['settled_before_end_pct']*100:.1f}% "
            f"({int(round(summary['settled_before_end_pct']*summary['n_multi_seg']))}/{summary['n_multi_seg']}) | "
            f"Ø k_stab={summary['mean_k_stab']:.2f}/{summary['mean_n_segments']:.2f} Seg. "
            f"({summary['mean_t_stab_sec']:.2f}s Audio, Ø {summary['mean_saved_sec']:.2f}s vor Ende)"
        )
        if len(corr):
            print(
                f"  Korrekte Last-Vorhersagen (n={len(corr)}): "
                f"vor Ende stabil={summary['correct_settled_before_end_pct']*100:.1f}% | "
                f"Ø stabil ab k={summary['correct_mean_k_stab']:.2f} ({summary['correct_mean_t_stab_sec']:.2f}s), "
                f"erster Treffer Ø {summary['correct_mean_t_first_true_sec']:.2f}s"
            )
        preview_ks = sorted({1, 2, 3, 5, max_k} & set(k_df["k"]))
        sub_k = k_df[k_df["k"].isin(preview_ks)][
            ["k", "n_active", "held_last_UA", "held_mean_UA", "held_voting_UA", "held_agree_final_last"]
        ]
        print("  Kumulative Entwicklung (held over all utterances):\n" + sub_k.to_string(index=False))
        sub_early = early_df[early_df["min_saved_segments"].between(1, 6)]
        if not sub_early.empty:
            print("  Frühes Einrasten (>= m Segmente vor Ende stabil):\n"
                  + sub_early[["min_saved_segments", "n_eligible", "n_settled",
                               "pct_of_eligible", "pct_of_all", "correct_pct_of_eligible"]].to_string(index=False))

    return summary, k_df, utt_conv


def _build_external_noise_test(
    speaker_files: pd.DataFrame,
    snr_db: float,
    noise_wav: Path | str | None = None,
    hop_sec: float | None = None,
    ling: Any = None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Erzeugt Test-Segmente mit ungesehenem externem Störgeräusch (Test 5) für die Dateien eines Sprechers."""
    rows = []
    ling_rows = []
    rng = np.random.default_rng(C.SEED)
    sr = C.SR
    tag = f"extnoise_{snr_db:g}db" if noise_wav else f"whitenoise_{snr_db:g}db"
    for meta in speaker_files.to_dict("records"):
        y = load_audio(meta["path"])
        y_noisy = add_noise(y, snr_db=snr_db, rng=rng, noise_path=noise_wav)
        segs = list(preprocess(y_noisy, hop_sec=hop_sec))
        if ling is not None:
            ling.reset()
        for i, (t, seg, _) in enumerate(segs):
            rows.append({**meta, "aug": tag, "stream": f"{meta['file']}|{tag}", "t": t, **extract(seg, sr)})
            if ling is not None:
                is_last = (i == len(segs) - 1)
                end_idx = len(y_noisy) if is_last else min(len(y_noisy), int(round((t + C.SEGMENT_SEC) * sr)))
                lp = ling.predict_proba(y_noisy[:end_idx], sr)
                if is_last:
                    lp = ling.flush(sr)
                ling_rows.append([np.nan, np.nan, np.nan] if lp is None else [float(x) for x in lp[0]])
    ext_df = pd.DataFrame(rows)
    if ling is None:
        return ext_df, None
    ling_arr = np.array(ling_rows, dtype=float) if ling_rows else np.full((0, len(C.SENTIMENTS)), np.nan, dtype=float)
    return ext_df, ling_arr


def _loso_fold(
    df: pd.DataFrame,
    speaker: str,
    module: str,
    test_aug: str,
    v_map: Mapping[str, str],
    fusion_variant: str,
    alpha: float,
    pause_sec: float | None,
    disabled: Sequence[str] = (),
    external_test_df: pd.DataFrame | None = None,
    test_ling: np.ndarray | None = None,
) -> pd.DataFrame:
    """Training auf allen anderen Sprechern (inkl. Augmentation), Test auf `speaker`."""
    train = df[df["speaker"] != speaker]
    test = external_test_df if external_test_df is not None else df[(df["speaker"] == speaker) & (df["aug"] == test_aug)]
    if test.empty:
        return pd.DataFrame()

    if module == "fusion":
        modules, fusion = train_all(
            train, n_jobs=1, alpha=alpha, pause_sec=pause_sec,
            variant=fusion_variant, variants=v_map,
        )
        probs = {
            n: np.full((len(test), len(C.LABELS)), 1.0 / len(C.LABELS)) if n in disabled else m.predict_proba(test)
            for n, m in modules.items()
        }
        if test_ling is not None:
            fusion.use_linguistic = True
            probs["linguistic"] = test_ling
        else:
            fusion.use_linguistic = False
        p = fusion.predict_proba(probs, test["stream"].to_numpy(), times=test["t"].to_numpy())
    else:
        tr_aug = augment_features(train)
        p = PARALINGUISTIC[module](variant=v_map[module]).fit(tr_aug, tr_aug["emotion"]).predict_proba(test)

    return pd.DataFrame(p, columns=C.LABELS).assign(
        stream=test["stream"].to_numpy(),
        t=test["t"].to_numpy(),
        emotion=test["emotion"].to_numpy(),
    )


def _variant_tag(
    module: str,
    v_map: Mapping[str, str],
    fusion_variant: str,
    alpha: float,
    explicit_variant: bool = False,
) -> str:
    """Erzeugt ein kompaktes Namens-Suffix für Varianten abseits von `cv_optimum`."""
    if module != "fusion":
        v = v_map[module]
        return f"_{v}" if (explicit_variant or v != "cv_optimum") else ""
    parts = []
    all_same = (len({*v_map.values(), fusion_variant}) == 1)
    if explicit_variant or not (all_same and fusion_variant == "cv_optimum"):
        if all_same:
            parts.append(fusion_variant)
        else:
            short = {"konservativ": "k", "cv_optimum": "o", "expressiv": "e", "ema": "ema"}
            code = (f"p{short[v_map['prosodic']]}_s{short[v_map['spectral']]}"
                    f"_v{short[v_map['voice_quality']]}_f{short[fusion_variant]}")
            parts.append(code)
    if alpha != C.SMOOTHING_ALPHA:
        parts.append(f"a{alpha:g}")
    return ("_" + "_".join(parts)) if parts else ""


def _loso_from_cache(
    df: pd.DataFrame,
    module: str,
    test_aug: str,
    v_map: Mapping[str, str],
    f_var: str,
    alpha: float,
    pause_sec: float | None,
    disabled: set[str],
    use_linguistic: bool,
    ling_by_speaker: Mapping[str, np.ndarray],
    cache_path: Path,
) -> pd.DataFrame | None:
    """Schneller LOSO-Pfad über `cache/sweep_loso_base_hop<h>_folds<f>.npz`."""
    with np.load(cache_path) as data:
        if module != "fusion":
            key = f"test__{module}__{v_map[module]}"
            if key not in data or len(data[key]) != len(df):
                return None
            te_mask = (df["aug"] == test_aug).to_numpy()
            return pd.DataFrame(data[key][te_mask], columns=C.LABELS).assign(
                stream=df.loc[te_mask, "stream"].to_numpy(),
                t=df.loc[te_mask, "t"].to_numpy(),
                emotion=df.loc[te_mask, "emotion"].to_numpy(),
            )

        speakers = sorted(df["speaker"].unique())
        for m in PARALINGUISTIC:
            if m not in disabled and (f"test__{m}__{v_map[m]}" not in data or len(data[f"test__{m}__{v_map[m]}"]) != len(df)):
                return None
            if f_var != "ema" and any(f"oof__{s}__{m}__{v_map[m]}" not in data for s in speakers):
                return None

        print(f"[loso-cache] nutze gecachte Basis-Konfidenzen aus {cache_path.name}")
        parts = []
        for s in speakers:
            tr_mask = (df["speaker"] != s).to_numpy()
            te_mask = ((df["speaker"] == s) & (df["aug"] == test_aug)).to_numpy()
            if not np.any(te_mask):
                continue
            probs_te = {
                m: np.full((int(te_mask.sum()), len(C.LABELS)), 1.0 / len(C.LABELS))
                if m in disabled else data[f"test__{m}__{v_map[m]}"][te_mask].astype(float)
                for m in PARALINGUISTIC
            }
            fm = FusionModule(PARALINGUISTIC, use_linguistic=False, alpha=alpha, pause_sec=pause_sec, variant=f_var)
            if f_var != "ema":
                # Konsistent zu _loso_fold & ood(): Fusionsbaum trainiert auf allen 3 Akustik-Modulen;
                # `disabled` greift erst zur Test-/Laufzeit über Gleichverteilungs-Konfidenzen.
                probs_tr = {
                    m: data[f"oof__{s}__{m}__{v_map[m]}"].astype(float)
                    for m in PARALINGUISTIC
                }
                fm.fit(probs_tr, df.loc[tr_mask, "emotion"].to_numpy(),
                       df.loc[tr_mask, "stream"].to_numpy(), times=df.loc[tr_mask, "t"].to_numpy())
            if use_linguistic and "linguistic" not in disabled:
                fm.use_linguistic = True
                probs_te["linguistic"] = ling_by_speaker[s]
            p = fm.predict_proba(probs_te, df.loc[te_mask, "stream"].to_numpy(), times=df.loc[te_mask, "t"].to_numpy())
            parts.append(pd.DataFrame(p, columns=C.LABELS).assign(
                stream=df.loc[te_mask, "stream"].to_numpy(),
                t=df.loc[te_mask, "t"].to_numpy(),
                emotion=df.loc[te_mask, "emotion"].to_numpy(),
            ))
        return pd.concat(parts, ignore_index=True)


def loso(
    module: str,
    gender: str = "all",
    test_aug: str = "none",
    rebuild: bool = False,
    hop_sec: float | None = None,
    variants: str | Mapping[str, str] | None = None,
    fusion_variant: str | None = None,
    explicit_variant: bool = False,
    alpha: float = C.SMOOTHING_ALPHA,
    pause_sec: float | None = C.SMOOTHING_PAUSE_SEC,
    use_linguistic: bool = False,
    disabled: Sequence[str] = (),
    rules: Sequence[str] = DEFAULT_RULES,
    snr_db: float | None = None,
    noise_wav: Path | str | None = None,
    save_cm: bool = True,
    results_csv: Path | str | None = None,
    tag: str | None = None,
    use_base_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Führt eine sprechergetrennte Leave-One-Speaker-Out-Evaluation (LOSO) auf Emo-DB durch.

    Unterstützt Einzelmodule sowie die Gesamt-Fusion (optional inkl. Linguistik,
    Augmentations-Tests, externem Störgeräusch und Caching über `sweep_loso_base_*.npz`).
    """
    h = C.HOP_SEC if hop_sec is None else hop_sec
    df = load_emodb_features(rebuild=rebuild, hop_sec=h)
    if snr_db is None and test_aug not in set(df["aug"]):
        raise ValueError(f"Variante '{test_aug}' fehlt im Feature-Cache -> in C.AUGMENTATIONS ergänzen, --rebuild")
    if gender != "all":
        df = df[df["gender"] == gender]

    v_map = resolve_variants(variants)
    f_var = normalize_variant(fusion_variant)
    disabled = set(disabled)
    speakers = sorted(df["speaker"].unique())

    # Optional: externes Störgeräusch auf den Test-Folds (Test 5) + ggf. gecachte Linguistik-Konfidenzen
    want_ling = (module == "fusion" and use_linguistic and "linguistic" not in disabled)
    ext_by_speaker = {}
    ling_by_speaker = {}
    eff_aug_name = test_aug
    if snr_db is not None:
        from ser.modules.linguistic import LinguisticModule

        emodb_idx = index_emodb()
        if gender != "all":
            emodb_idx = emodb_idx[emodb_idx["gender"] == gender]
        eff_aug_name = f"{Path(noise_wav).stem}_{snr_db:g}db" if noise_wav else f"whitenoise_{snr_db:g}db"
        print(f"[loso] erzeuge externe Rausch-Testsegmente ({eff_aug_name}) ...")
        ext_ling = LinguisticModule(async_mode=False, lazy=True) if want_ling else None
        try:
            for s in speakers:
                ext_df, l_arr = _build_external_noise_test(
                    emodb_idx[emodb_idx["speaker"] == s], snr_db=snr_db, noise_wav=noise_wav,
                    hop_sec=h, ling=ext_ling,
                )
                ext_by_speaker[s] = ext_df
                if want_ling:
                    ling_by_speaker[s] = l_arr
        finally:
            if ext_ling is not None:
                ext_ling.close()
    elif want_ling:
        for s in speakers:
            sub_t = df[(df["speaker"] == s) & (df["aug"] == test_aug)]
            ling_by_speaker[s] = load_linguistic_cache(sub_t, hop_sec=h)

    print(f"[loso] {module} | gender={gender} | test={eff_aug_name} | hop={h} | "
          f"variants={v_map if module == 'fusion' else v_map[module]} | "
          f"fusion={f_var if module == 'fusion' else '-'} | alpha={alpha} | ling={use_linguistic} | {len(speakers)} Folds")

    seg = None
    cache_path = C.CACHE_DIR / f"sweep_loso_base_hop{h}_folds{C.FUSION_INNER_FOLDS}.npz"
    if use_base_cache and not rebuild and gender == "all" and snr_db is None and cache_path.exists():
        seg = _loso_from_cache(
            df, module, test_aug, v_map, f_var, alpha, pause_sec, disabled,
            use_linguistic, ling_by_speaker, cache_path,
        )

    if seg is None:
        fold_dfs = Parallel(n_jobs=C.N_JOBS)(
            delayed(_loso_fold)(
                df, s, module, test_aug, v_map, f_var, alpha, pause_sec,
                disabled=disabled,
                external_test_df=ext_by_speaker.get(s),
                test_ling=ling_by_speaker.get(s),
            )
            for s in speakers
        )
        seg = pd.concat(fold_dfs, ignore_index=True)

    v_tag = _variant_tag(module, v_map, f_var, alpha, explicit_variant=explicit_variant)
    ling_tag = "_mit_ling" if (module == "fusion" and use_linguistic and "linguistic" not in disabled) else ""
    dis_tag = ("_ohne_" + "_".join(sorted(disabled))) if disabled else ""
    hop_tag = f"_hop{hop_sec}" if hop_sec is not None else ""
    extra_tag = f"_{tag}" if tag else ""
    name = f"{module}{v_tag}_{gender}_{eff_aug_name}{ling_tag}{dis_tag}{hop_tag}{extra_tag}"

    report(seg["emotion"], seg[C.LABELS].idxmax(axis=1), f"{name}_segment", save_cm=save_cm, results_csv=results_csv)

    utt = utterance_decisions(seg)
    for r in rules:
        # Für Rückwärtskompatibilität heißt 'mean' zusätzlich klar `<name>_utt_<rule>`
        report(utt["emotion"], utt[r], f"{name}_utt_{r}", save_cm=save_cm, results_csv=results_csv)

    analyze_convergence(seg, name=name, save_files=True, verbose=True)
    return seg, utt


def _analyze_ood_special(
    utt_df: pd.DataFrame,
    rules: Sequence[str],
    name: str,
    out_dir: Path | str = C.RESULTS_DIR,
) -> None:
    """Zusatzauswertungen für Test 9 (`ood_conflict_stress`: Text-Pull) und Test 9.1 (`ood_paired`: Gruppenverhalten)."""
    if "steer_emotion" in utt_df.columns and set(utt_df["emotion"]) == {"Neutral"}:
        print(f"\n[Conflict-Stress-Analyse {name}] (Soll=Neutral trotz emotionalem Text):")
        for r in rules:
            stay_neutral = float((utt_df[r] == "Neutral").mean())
            pulled_to_steer = float((utt_df[r] == utt_df["steer_emotion"]).mean())
            print(f"  {r:<7}: Neutral gehalten={stay_neutral*100:5.1f}% | "
                  f"in Text-Ziel-Emotion gezogen={pulled_to_steer*100:5.1f}% | "
                  f"andere Emotion={(1.0 - stay_neutral - pulled_to_steer)*100:5.1f}%")

    if {"pair_id", "take_role"}.issubset(utt_df.columns):
        pair_rows = []
        for pid, grp in utt_df.groupby("pair_id", sort=False):
            neu = grp[grp["take_role"] == "neutral"]
            emo = grp[grp["take_role"] == "emotional"]
            if neu.empty or emo.empty:
                continue
            for _, erow in emo.iterrows():
                nrow = neu.iloc[0]
                entry = {"pair_id": pid, "target_emotion": erow["emotion"]}
                for r in rules:
                    entry[f"{r}_neutral_pred"] = nrow[r]
                    entry[f"{r}_emotional_pred"] = erow[r]
                    entry[f"{r}_switches"] = (nrow[r] != erow[r])
                    entry[f"{r}_both_correct"] = (nrow[r] == "Neutral") and (erow[r] == erow["emotion"])
                pair_rows.append(entry)
        if pair_rows:
            pdf = pd.DataFrame(pair_rows)
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            pdf.to_csv(out_dir / f"paired_analysis_{name}.csv", index=False)
            print(f"\n[Paired-Gruppenanalyse {name}] ({len(pdf)} Neutral/Emotional-Paare bei identischem Text):")
            for r in rules:
                sw = pdf[f"{r}_switches"].mean() * 100
                bc = pdf[f"{r}_both_correct"].mean() * 100
                nc = (pdf[f"{r}_neutral_pred"] == "Neutral").mean() * 100
                ec = (pdf[f"{r}_emotional_pred"] == pdf["target_emotion"]).mean() * 100
                print(f"  {r:<7}: Vorhersage wechselt={sw:5.1f}% | beide korrekt={bc:5.1f}% "
                      f"(Neutral korrekt={nc:5.1f}%, Emotional korrekt={ec:5.1f}%)")


def ood(
    index_path: Path | str,
    disabled: Sequence[str] = (),
    hop_sec: float | None = None,
    model_dir: Path | str = C.MODEL_DIR,
    rules: Sequence[str] = DEFAULT_RULES,
    include_extended: bool = True,
    intensity: str | Sequence[str] | None = None,
    gender: str = "all",
    save_cm: bool = True,
    results_csv: Path | str | None = None,
    tag: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wertet eine trainierte Gesamtpipeline (`model_dir`) auf einem OOD-Datensatz aus."""
    from ser.pipeline import SERPipeline

    index = index_csv(index_path, include_extended=include_extended, intensity=intensity)
    if gender != "all":
        index = index[index["gender"] == gender].reset_index(drop=True)

    pipe = SERPipeline(model_dir=Path(model_dir), disabled=disabled)
    seg_rows = []
    skipped = 0
    extra_cols = [c for c in ("pair_id", "take_role", "steer_emotion", "original_intensity", "mapping_tier")
                  if c in index.columns]

    for row in index.to_dict("records"):
        res_list = list(pipe.stream(load_audio(row["path"]), hop_sec=hop_sec))
        if not res_list:
            skipped += 1
            continue
        stream_id = f"{row['file']}|none"
        meta_extra = {c: row[c] for c in extra_cols}
        for r in res_list:
            seg_rows.append({
                **{lbl: float(r["proba"][i]) for i, lbl in enumerate(C.LABELS)},
                "stream": stream_id,
                "t": float(r["t"]),
                "emotion": row["emotion"],
                **meta_extra,
            })

    print(f"[ood] {Path(index_path).name}: {len(index) - skipped}/{len(index)} Dateien ausgewertet "
          f"({skipped} ohne Sprachsegmente übersprungen)")
    seg = pd.DataFrame(seg_rows)
    if seg.empty:
        raise RuntimeError(f"Keine Sprachsegmente in {index_path} gefunden.")

    stem = Path(index_path).stem
    prefix = stem if stem.startswith("ood") else f"ood_{stem}"
    tier_tag = "_strict" if not include_extended else ""
    int_tag = f"_int-{'-'.join([intensity] if isinstance(intensity, str) else intensity)}" if intensity else ""
    gen_tag = f"_{gender}" if gender != "all" else ""
    mod_tag = "ohne_" + "_".join(disabled) if disabled else "alle_module"
    mdir_tag = f"_{Path(model_dir).name}" if Path(model_dir).resolve() != C.MODEL_DIR.resolve() else ""
    hop_tag = f"_hop{hop_sec}" if hop_sec is not None else ""
    extra_tag = f"_{tag}" if tag else ""
    name = f"{prefix}{tier_tag}{int_tag}{gen_tag}{mdir_tag}_{mod_tag}{hop_tag}{extra_tag}"

    report(seg["emotion"], seg[C.LABELS].idxmax(axis=1), f"{name}_segment", save_cm=save_cm, results_csv=results_csv)
    utt = utterance_decisions(seg)
    for r in rules:
        report(utt["emotion"], utt[r], f"{name}_utt_{r}", save_cm=save_cm, results_csv=results_csv)

    analyze_convergence(seg, name=name, save_files=True, verbose=True)
    _analyze_ood_special(utt, rules=rules, name=name)
    return seg, utt


def main() -> None:
    """CLI-Einstiegspunkt für LOSO- und Out-of-Domain-Evaluationen (`loso` / `ood`)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    lo = sub.add_parser("loso", help="Leave-One-Speaker-Out auf Emo-DB")
    lo.add_argument("--module", choices=[*PARALINGUISTIC, "fusion"], required=True)
    lo.add_argument("--gender", choices=["all", "m", "f"], default="all")
    lo.add_argument("--test-aug", default="none", help="Testvariante aus Cache, z.B. noise_10db (Exp. 6)")
    lo.add_argument("--snr-db", type=float, default=None, help="Externes Rauschen mit gegebener SNR in dB (Test 5)")
    lo.add_argument("--noise-wav", type=Path, default=None, help="Optionale WAV-Datei für externes Rauschen (Test 5)")
    lo.add_argument("--hop", type=float, default=None, help="Hop-Länge in s (z.B. 0.25, 0.5, 0.75)")
    lo.add_argument("--variant", choices=VARIANT_CHOICES, default=None, help="Globale Modellvariante")
    lo.add_argument("--prosodic-variant", choices=VARIANT_CHOICES, default=None)
    lo.add_argument("--spectral-variant", choices=VARIANT_CHOICES, default=None)
    lo.add_argument("--vq-variant", "--voice-quality-variant", dest="vq_variant",
                    choices=VARIANT_CHOICES, default=None)
    lo.add_argument("--fusion-variant", choices=FUSION_VARIANT_CHOICES, default=None)
    lo.add_argument("--alpha", type=float, default=C.SMOOTHING_ALPHA, help="EMA-Glättungsfaktor alpha (Test 4.1)")
    lo.add_argument("--pause-sec", type=float, default=C.SMOOTHING_PAUSE_SEC,
                    help="Pause-Reset in s (negativ = deaktiviert)")
    lo.add_argument("--use-linguistic", action="store_true",
                    help="Linguistik-Modul (gecacht) auch bei Emo-DB LOSO zuschalten")
    lo.add_argument("--disable", nargs="*", default=[], choices=[*PARALINGUISTIC, "linguistic"],
                    help="Einzelne Module bei Fusion abschalten")
    lo.add_argument("--rules", nargs="+", choices=ALL_RULES, default=list(DEFAULT_RULES),
                    help="Entscheidungsregeln auf Äußerungsebene (Default: mean last voting)")
    lo.add_argument("--rebuild", action="store_true", help="Feature-Cache neu erzeugen")
    lo.add_argument("--no-base-cache", action="store_true", help="LOSO-Basis-Cache (.npz) ignorieren und frisch trainieren")
    lo.add_argument("--no-cm", action="store_true", help="Keine Konfusionsmatrix-PNGs speichern")
    lo.add_argument("--csv", type=Path, default=None, help="Ziel-CSV (Default: results/results.csv)")
    lo.add_argument("--tag", default=None, help="Optionales Namens-Suffix für Report/CSV")

    od = sub.add_parser("ood", help="Out-of-Domain-Test mit trainierten Modellen")
    od.add_argument("--index", required=True, help="CSV mit path, emotion, speaker, gender")
    od.add_argument("--model-dir", type=Path, default=C.MODEL_DIR, help="Ordner mit trainierten Modellen")
    od.add_argument("--disable", nargs="*", default=[], choices=[*PARALINGUISTIC, "linguistic"],
                    help="z.B. linguistic (Exp. 5.2 / Tests 6.1-9.1)")
    od.add_argument("--hop", type=float, default=None, help="Hop-Länge in s (z.B. 0.25, 0.5, 0.75)")
    od.add_argument("--standard-only", action="store_true",
                    help="Nur mapping_tier == 'strict' auswerten (Test 6 vs. Test 7)")
    od.add_argument("--intensity", nargs="+", default=None,
                    help="Filter auf original_intensity, z.B. `--intensity full` oder `--intensity medium` (Test 8)")
    od.add_argument("--gender", choices=["all", "m", "f"], default="all")
    od.add_argument("--rules", nargs="+", choices=ALL_RULES, default=list(DEFAULT_RULES),
                    help="Entscheidungsregeln auf Äußerungsebene (Default: mean last voting)")
    od.add_argument("--no-cm", action="store_true", help="Keine Konfusionsmatrix-PNGs speichern")
    od.add_argument("--csv", type=Path, default=None, help="Ziel-CSV (Default: results/results.csv)")
    od.add_argument("--tag", default=None, help="Optionales Namens-Suffix für Report/CSV")

    args = ap.parse_args()

    if args.cmd == "loso":
        explicit_var = any(v is not None for v in (
            args.variant, args.prosodic_variant, args.spectral_variant, args.vq_variant, args.fusion_variant
        ))
        v_overrides = {
            k: v for k, v in {
                "prosodic": args.prosodic_variant,
                "spectral": args.spectral_variant,
                "voice_quality": args.vq_variant,
            }.items() if v is not None
        }
        v_map = resolve_variants(v_overrides, default=args.variant)
        f_var = normalize_variant(args.fusion_variant or args.variant)
        pause_sec = None if args.pause_sec is not None and args.pause_sec < 0 else args.pause_sec
        loso(
            args.module, gender=args.gender, test_aug=args.test_aug, rebuild=args.rebuild, hop_sec=args.hop,
            variants=v_map, fusion_variant=f_var, explicit_variant=explicit_var,
            alpha=args.alpha, pause_sec=pause_sec, use_linguistic=args.use_linguistic,
            disabled=args.disable, rules=args.rules, snr_db=args.snr_db, noise_wav=args.noise_wav,
            save_cm=not args.no_cm, results_csv=args.csv, tag=args.tag,
            use_base_cache=not args.no_base_cache,
        )
    else:
        ood(
            args.index, disabled=args.disable, hop_sec=args.hop, model_dir=args.model_dir,
            rules=args.rules, include_extended=not args.standard_only, intensity=args.intensity,
            gender=args.gender, save_cm=not args.no_cm, results_csv=args.csv, tag=args.tag,
        )


if __name__ == "__main__":
    main()
