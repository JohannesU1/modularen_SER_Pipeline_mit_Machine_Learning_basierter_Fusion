# ==============================================================================
# [KI-GENERIERTES HILFSSKRIPT]
# Dieses Hilfsskript wurde mit Unterstützung von KI (LLM-gestützter Entwicklung)
# erstellt und dient der Datenvorbereitung, Hyperparameter-Suche, strukturierten
# Auswertung bzw. dem Tabellen- und Grafik-Export für die Bachelorarbeit.
# Die Kernlogik der SER-Pipeline befindet sich in `ser/` und `training/`.
# ==============================================================================
"""Erzeugt alle 26 druckreifen LaTeX-Ergebnistabellen für Kapitel 5 und den Anhang.

Liest ausschließlich CSVs aus `Pipeline/results/tables/` und schreibt formatierte
`booktabs`-Tabellen (deutsche Dezimalkommas, Prozentangaben passend zum Fließtext,
fett gesetzte Bestwerte, ohne `\\resizebox`) in den Zielordner (`--out-dir`).

Aufruf (im Ordner `Pipeline/`):
  python -m scripts.export_thesis_tables [--csv-dir results/tables] [--out-dir results/tables]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PIPELINE_DIR: Path = Path(__file__).resolve().parent.parent
DEFAULT_CSV_DIR: Path = PIPELINE_DIR / "results" / "tables"
DEFAULT_OUT_DIR: Path = PIPELINE_DIR / "results" / "tables"

# Aktive Pfade (per CLI-Argument in main() konfigurierbar)
CSV_DIR: Path = DEFAULT_CSV_DIR
OUT_DIR: Path = DEFAULT_OUT_DIR


def de_pct(v: Any, dec: int = 2, sign: bool = False) -> str:
    """Formatiert eine Anteilskennzahl `[0, 1]` als deutsche Prozentangabe."""
    if pd.isna(v):
        return "--"
    val = float(v) * 100.0
    fmt = f"{val:+.{dec}f}" if sign else f"{val:.{dec}f}"
    return fmt.replace(".", ",").replace("-", "$-$")


def de_num(v: Any, dec: int = 2) -> str:
    """Formatiert eine Zahl mit deutschem Dezimalkomma."""
    if pd.isna(v):
        return "--"
    return f"{float(v):.{dec}f}".replace(".", ",").replace("-", "$-$")


def bold_if(txt: str, cond: bool) -> str:
    """Hebt `txt` bei erfüllter Bedingung mittels `\\textbf{...}` fett hervor."""
    return f"\\textbf{{{txt}}}" if cond else txt


def tex_esc(s: Any) -> str:
    """Maskiert LaTeX-Sonderzeichen (`_`, `%`, `&`) für sichere Tabellenausgabe."""
    return (
        str(s)
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def write_tex(name: str, lines: list[str]) -> None:
    """Schreibt eine Liste von LaTeX-Zeilen als `<name>.tex` nach `OUT_DIR`."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{name}.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[table-ok] {p.name}")


def wrap_table(
    caption: str,
    label: str,
    colspec: str,
    header_rows: list[str],
    body_rows: list[str],
    fontsize: str = "\\small",
    tabcolsep: str | None = None,
    short_caption: str | None = None,
) -> list[str]:
    """Umschließt Kopf- und Datenzeilen mit einer vollständigen `booktabs`-Tabellenumgebung."""
    cap_cmd = f"\\caption[{short_caption}]{{{caption}}}" if short_caption else f"\\caption{{{caption}}}"
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        cap_cmd,
        f"\\label{{{label}}}",
        fontsize,
    ]
    if tabcolsep is not None:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{tabcolsep}}}")
    lines.append(f"\\begin{{tabular}}{{@{{}}{colspec}@{{}}}}")
    lines.append("\\toprule")
    lines.extend(header_rows)
    lines.append("\\midrule")
    lines.extend(body_rows)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return lines


def export_1_1_to_1_3() -> None:
    """Erzeugt die 6 Einzelmodul-Tabellen (Varianten & Emotionen für 1.1–1.3)."""
    meta = [
        ("1_1", "prosodic", "Prosodisches Modul"),
        ("1_2", "spectral", "Spektrales Modul"),
        ("1_3", "voice_quality", "Voice-Quality-Modul"),
    ]
    best_var_lbl = {"1_1": "Konservativ", "1_2": "Konservativ", "1_3": "CV-Optimum"}
    for tag, mod, title in meta:
        df = pd.read_csv(CSV_DIR / f"t_{tag}_{mod}_variants.csv")
        max_clean = {c: df[df["Bedingung"] == "Clean"][c].max() for c in ("seg_UA", "seg_F1", "seg_WA", "mean_UA", "mean_F1", "mean_WA")}
        max_noise = {c: df[df["Bedingung"] != "Clean"][c].max() for c in ("seg_UA", "seg_F1", "seg_WA", "mean_UA", "mean_F1", "mean_WA")}

        rows: list[str] = []
        for idx, r in df.iterrows():
            is_c = r["Bedingung"] == "Clean"
            mref = max_clean if is_c else max_noise
            bed = "Clean" if is_c else "Noise (10\\,dB)"
            cells = [
                r["Variante"] if is_c else "",
                bed,
            ]
            for c in ("seg_UA", "seg_F1", "seg_WA", "mean_UA", "mean_F1", "mean_WA"):
                cells.append(bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref[c]))))
            cells.append("--" if pd.isna(r["Δmean_UA"]) else de_pct(r["Δmean_UA"], 2, sign=True))
            rows.append(" & ".join(cells) + " \\\\")
            if not is_c and idx < len(df) - 1:
                rows.append("\\midrule")

        hdr = [
            "\\textbf{Variante} & \\textbf{Bedingung} & \\textbf{Seg-UA} & \\textbf{Seg-F1} & \\textbf{Seg-WA} & \\textbf{mean-UA} & \\textbf{mean-F1} & \\textbf{mean-WA} & \\textbf{$\\Delta$UA} \\\\",
            " & & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%p)} \\\\",
        ]
        write_tex(
            f"t_{tag}_{mod}_variants",
            wrap_table(
                f"{title} (\\code{{hop = 0,5 s}}): Variantenvergleich auf Segment- und Aussageebene (Emo-DB LOSO)",
                f"tab:{tag}_{mod}_variants",
                "llrrrrrrr",
                hdr,
                rows,
                fontsize="\\footnotesize",
                tabcolsep="2.8pt",
            ),
        )

        # Emotionstabelle
        dfe = pd.read_csv(CSV_DIR / f"t_{tag}_{mod}_emotions.csv")
        rows_e: list[str] = []
        for _, r in dfe.iterrows():
            rows_e.append(
                " & ".join(
                    [
                        r["Emotion"],
                        f"{int(r['n'])}",
                        de_pct(r["Clean_Seg_Recall"], 1),
                        de_pct(r["Clean_Utt_Recall"], 1),
                        de_pct(r["Clean_Utt_F1"], 1),
                        de_pct(r["Noise_Utt_Recall"], 1),
                        de_pct(r["Noise_Utt_F1"], 1),
                        de_pct(r["ΔRecall_Noise"], 1, sign=True),
                    ]
                )
                + " \\\\"
            )
        hdr_e = [
            " & & \\multicolumn{3}{c}{\\textbf{Clean}} & \\multicolumn{2}{c}{\\textbf{Noise (10\\,dB)}} & \\\\",
            "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}",
            "\\textbf{Emotion} & \\textbf{$n$} & \\textbf{Seg-Rec.} & \\textbf{Utt-Rec.} & \\textbf{Utt-F1} & \\textbf{Utt-Rec.} & \\textbf{Utt-F1} & \\textbf{$\\Delta$Rec.} \\\\",
        ]
        write_tex(
            f"t_{tag}_{mod}_emotions",
            wrap_table(
                f"{title} ({best_var_lbl[tag]}, \\code{{hop = 0,5 s}}): Klassenweise Leistung in \\% bzw.\\ \\%p (Clean vs.\\ 10\\,dB)",
                f"tab:{tag}_{mod}_emotions",
                "lrrrrrrr",
                hdr_e,
                rows_e,
                fontsize="\\small",
                tabcolsep="5pt",
            ),
        )


def export_1_4() -> None:
    """Erzeugt die Tabellen für Abschnitt 1.4 (Einzelmodul-Vergleich & Komplementarität)."""
    df = pd.read_csv(CSV_DIR / "t_1_4_single_modules_comparison.csv")
    rows: list[str] = []
    for _, r in df.iterrows():
        is_tot = str(r["Emotion"]).startswith("Gesamt")
        if is_tot:
            rows.append("\\midrule")
        p_rec, s_rec, v_rec = r["Prosodisch_Recall"], r["Spektral_Recall"], r["VQ_Recall"]
        m_rec = max(p_rec, s_rec, v_rec)
        emo_lbl = "\\textbf{Gesamt (UA / F1)}" if is_tot else r["Emotion"]
        rows.append(
            " & ".join(
                [
                    emo_lbl,
                    f"{int(r['n'])}",
                    bold_if(de_pct(p_rec, 1), bool(np.isclose(p_rec, m_rec))),
                    de_pct(r["Prosodisch_F1"], 1),
                    bold_if(de_pct(s_rec, 1), bool(np.isclose(s_rec, m_rec))),
                    de_pct(r["Spektral_F1"], 1),
                    bold_if(de_pct(v_rec, 1), bool(np.isclose(v_rec, m_rec))),
                    de_pct(r["VQ_F1"], 1),
                    r["Stärkstes_Modul"],
                ]
            )
            + " \\\\"
        )

    hdr = [
        " & & \\multicolumn{2}{c}{\\textbf{Prosodisch (K)}} & \\multicolumn{2}{c}{\\textbf{Spektral (K)}} & \\multicolumn{2}{c}{\\textbf{Voice Quality (O)}} & \\\\",
        "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
        "\\textbf{Emotion} & \\textbf{$n$} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{F1 (\\%)} & \\textbf{Stärkstes} \\\\",
    ]
    write_tex(
        "t_1_4_single_modules_comparison",
        wrap_table(
            "Einzelmodule nebeneinander (\\code{hop = 0,5 s}, Clean): Recall und Macro-F1 pro Emotion auf Aussageebene",
            "tab:1_4_single_modules",
            "lrrrrrrrl",
            hdr,
            rows,
            fontsize="\\footnotesize",
            tabcolsep="2.0pt",
        ),
    )

    dfc = pd.read_csv(CSV_DIR / "t_1_4_complementarity.csv")
    rows_c: list[str] = []
    for idx, r in dfc.iterrows():
        k = str(r["Kennzahl"]).replace(">=", "$\\ge$")
        a = de_pct(r["Aussageebene"], 1)
        s = de_pct(r["Segmentebene"], 1)
        if idx == 0:
            k, a, s = f"\\textbf{{{k}}}", f"\\textbf{{{a}}}", f"\\textbf{{{s}}}"
        if idx in (3, 6):
            rows_c.append("\\midrule")
        rows_c.append(f"{k} & {a} & {s} \\\\")
    hdr_c = ["\\textbf{Kennzahl} & \\textbf{Aussageebene (\\%)} & \\textbf{Segmentebene (\\%)} \\\\"]
    write_tex(
        "t_1_4_complementarity",
        wrap_table(
            "Komplementarität und Fehler-Diversität der drei Akustik-Module auf Emo-DB Clean (\\code{hop = 0,5 s})",
            "tab:1_4_complementarity",
            "lrr",
            hdr_c,
            rows_c,
            fontsize="\\small",
        ),
    )


def export_1_5() -> None:
    """Erzeugt die 4 Tabellen für Abschnitt 1.5 (Fusions-Champions, Emotionen, Alpha/Hop-Sensitivität)."""
    df = pd.read_csv(CSV_DIR / "t_1_5_fusion_champions.csv")
    cols_m = ("seg_UA", "mean_UA", "mean_F1", "mean_WA", "voting_UA", "last_UA", "last5_UA")
    max_c = {c: df[df["Bedingung"] == "Clean"][c].max() for c in cols_m}
    max_n = {c: df[df["Bedingung"] != "Clean"][c].max() for c in cols_m}

    rows: list[str] = []
    for idx, r in df.iterrows():
        is_c = r["Bedingung"] == "Clean"
        mref = max_c if is_c else max_n
        bed = "Clean" if is_c else "10\\,dB"
        alpha_s = "--" if pd.isna(r["alpha"]) else de_num(r["alpha"], 1)
        cells = [
            r["Modell"] if is_c else "",
            de_num(r["hop"], 2) if is_c else "",
            alpha_s if is_c else "",
            bed,
        ]
        for c in cols_m:
            cells.append(bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref[c]))))
        rows.append(" & ".join(cells) + " \\\\")
        if not is_c and idx < len(df) - 1:
            rows.append("\\midrule")

    hdr = [
        "\\textbf{Modell} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{Bed.} & \\textbf{seg} & \\textbf{mean} & \\textbf{F1} & \\textbf{WA} & \\textbf{voting} & \\textbf{last} & \\textbf{last5} \\\\",
        " & \\textbf{(s)} & & & \\textbf{UA (\\%)} & \\textbf{UA (\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{UA (\\%)} & \\textbf{UA (\\%)} & \\textbf{UA (\\%)} \\\\",
    ]
    write_tex(
        "t_1_5_fusion_champions",
        wrap_table(
            "Akustische Fusion (ohne Linguistik) vs.\\ bestes Einzelmodul auf Emo-DB (Clean \\& 10\\,dB Rauschen; Variantenkürzel vgl.\\ Tabelle~\\ref{tab:reference_models})",
            "tab:1_5_fusion_champions",
            "lrrlrrrrrrr",
            hdr,
            rows,
            fontsize="\\scriptsize",
            tabcolsep="2.0pt",
        ),
    )

    dfe = pd.read_csv(CSV_DIR / "t_1_5_fusion_emotions.csv")
    rows_e: list[str] = []
    for idx, r in dfe.iterrows():
        is_first = idx in (0, 7)
        if idx == 7:
            rows_e.append("\\midrule")
        bed = r["Bedingung"] if is_first else ""
        if bed == "Noise (10 dB)":
            bed = "Noise (10\\,dB)"
        m_rec = max(r["Spectral_Rec"], r["Tree_Champ_Rec"], r["EMA_Champ_Rec"])
        m_f1 = max(r["Tree_Champ_F1"], r["EMA_Champ_F1"])
        rows_e.append(
            " & ".join(
                [
                    bed,
                    r["Emotion"],
                    bold_if(de_pct(r["Spectral_Rec"], 1), bool(np.isclose(r["Spectral_Rec"], m_rec))),
                    bold_if(de_pct(r["Tree_Champ_Rec"], 1), bool(np.isclose(r["Tree_Champ_Rec"], m_rec))),
                    bold_if(de_pct(r["EMA_Champ_Rec"], 1), bool(np.isclose(r["EMA_Champ_Rec"], m_rec))),
                    bold_if(de_pct(r["Tree_Champ_F1"], 1), bool(np.isclose(r["Tree_Champ_F1"], m_f1))),
                    bold_if(de_pct(r["EMA_Champ_F1"], 1), bool(np.isclose(r["EMA_Champ_F1"], m_f1))),
                ]
            )
            + " \\\\"
        )
    hdr_e = [
        " & & \\multicolumn{3}{c}{\\textbf{Recall (\\%)}} & \\multicolumn{2}{c}{\\textbf{F1 (\\%)}} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}",
        "\\textbf{Bedingung} & \\textbf{Emotion} & \\textbf{Spektral (K)} & \\textbf{Tree} & \\textbf{EMA} & \\textbf{Tree} & \\textbf{EMA} \\\\",
    ]
    write_tex(
        "t_1_5_fusion_emotions",
        wrap_table(
            "Klassenweise Leistung (Aussageebene): Bestes Einzelmodul vs.\\ Baum- und EMA-Champions (Emo-DB)",
            "tab:1_5_fusion_emotions",
            "llrrrrr",
            hdr_e,
            rows_e,
            fontsize="\\footnotesize",
            tabcolsep="5pt",
        ),
    )

    dfs = pd.read_csv(CSV_DIR / "t_1_5_alpha_hop_sensitivity.csv")
    rows_s: list[str] = []
    rows_s_full: list[str] = []
    for idx, r in dfs.iterrows():
        cond = "Clean" if r["Bedingung"] == "Clean" else "10\\,dB"
        ft = "Baum" if r["Fusionstyp"] == "Fusionsbaum" else "EMA"
        if idx in (9, 18, 27):
            rows_s.append("\\midrule")
            rows_s_full.append("\\midrule")
        base = [
            cond if idx % 9 == 0 else "",
            ft if idx % 9 == 0 else "",
            de_num(r["hop"], 2),
            de_num(r["alpha"], 1),
        ]
        rows_s.append(
            " & ".join(
                base
                + [
                    de_pct(r["seg_Ø"], 2),
                    de_pct(r["mean_Ø"], 2),
                    de_pct(r["mean_Max"], 2),
                    de_pct(r["voting_Ø"], 2),
                    de_pct(r["last_Ø"], 2),
                    de_pct(r["last_Max"], 2),
                    de_pct(r["last5_Ø"], 2),
                ]
            )
            + " \\\\"
        )
        rows_s_full.append(
            " & ".join(
                base
                + [
                    de_pct(r[c], 2)
                    for c in (
                        "seg_Ø",
                        "seg_Max",
                        "mean_Ø",
                        "mean_Max",
                        "voting_Ø",
                        "voting_Max",
                        "last_Ø",
                        "last_Max",
                        "last5_Ø",
                        "last5_Max",
                    )
                ]
            )
            + " \\\\"
        )

    hdr_s = [
        "\\textbf{Bed.} & \\textbf{Typ} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{\\code{seg} $\\varnothing$} & \\textbf{\\code{mean} $\\varnothing$} & \\textbf{\\code{mean} Max} & \\textbf{\\code{voting} $\\varnothing$} & \\textbf{\\code{last} $\\varnothing$} & \\textbf{\\code{last} Max} & \\textbf{\\code{last5} $\\varnothing$} \\\\",
    ]
    write_tex(
        "t_1_5_alpha_hop_sensitivity",
        wrap_table(
            "Einfluss von \\code{hop} und $\\alpha$ auf die Auswertungsmodi in \\% UA (Mittelwert und ausgewählte Maxima über alle Varianten; vollständige Maxima vgl.\\ Tabelle~\\ref{tab:annex_1_5_sensitivity})",
            "tab:1_5_alpha_hop_sensitivity",
            "llrrrrrrrrr",
            hdr_s,
            rows_s,
            fontsize="\\scriptsize",
            tabcolsep="3.2pt",
        ),
    )

    hdr_sf = [
        "\\textbf{Bed.} & \\textbf{Typ} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{seg $\\varnothing$} & \\textbf{seg Max} & \\textbf{mean $\\varnothing$} & \\textbf{mean Max} & \\textbf{vot. $\\varnothing$} & \\textbf{vot. Max} & \\textbf{last $\\varnothing$} & \\textbf{last Max} & \\textbf{l5 $\\varnothing$} & \\textbf{l5 Max} \\\\",
    ]
    write_tex(
        "t_1_5_alpha_hop_sensitivity_annex",
        wrap_table(
            "Vollständige Sensitivitätstabelle von \\code{hop} und $\\alpha$ über alle fünf Auswertungsmodi in \\% UA (Emo-DB LOSO)",
            "tab:annex_1_5_sensitivity",
            "llrrrrrrrrrrrr",
            hdr_sf,
            rows_s_full,
            fontsize="\\scriptsize",
            tabcolsep="1.3pt",
        ),
    )


def export_1_6() -> None:
    """Erzeugt die Tabelle für Abschnitt 1.6 (Rauschempfindlichkeit mit `test_noise.wav`)."""
    df = pd.read_csv(CSV_DIR / "t_1_6_external_noise.csv")
    snrs = ["Clean", "20 dB", "10 dB", "5 dB"]
    max_by_snr = {s: {c: df[df["SNR"] == s][c].max() for c in ("mean_UA", "mean_F1", "mean_WA", "seg_UA")} for s in snrs}

    rows: list[str] = []
    for idx, r in df.iterrows():
        s = r["SNR"]
        is_c = s == "Clean"
        mref = max_by_snr[s]
        alpha_s = "--" if pd.isna(r["alpha"]) else de_num(r["alpha"], 1)
        cells = [
            r["Modell"] if is_c else "",
            de_num(r["hop"], 2) if is_c else "",
            alpha_s if is_c else "",
            s.replace(" dB", "\\,dB"),
        ]
        for c in ("mean_UA", "mean_F1", "mean_WA", "seg_UA"):
            cells.append(bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref[c]))))
        cells.append("--" if pd.isna(r["Δmean_UA"]) else de_pct(r["Δmean_UA"], 2, sign=True))
        rows.append(" & ".join(cells) + " \\\\")
        if s == "5 dB" and idx < len(df) - 1:
            rows.append("\\midrule")

    hdr = [
        "\\textbf{Modell} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{SNR} & \\textbf{mean-UA} & \\textbf{mean-F1} & \\textbf{mean-WA} & \\textbf{seg-UA} & \\textbf{$\\Delta$UA} \\\\",
        " & \\textbf{(s)} & & & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%p)} \\\\",
    ]
    write_tex(
        "t_1_6_external_noise",
        wrap_table(
            "Rauschempfindlichkeit auf Emo-DB LOSO mit ungesehenem Störgeräusch (\\code{test\\_noise.wav})",
            "tab:1_6_external_noise",
            "lrrlrrrrr",
            hdr,
            rows,
            fontsize="\\footnotesize",
            tabcolsep="3.5pt",
        ),
    )


def export_2_1() -> None:
    """Erzeugt die 3 Tabellen für Abschnitt 2.1 (OOD ohne Linguistik)."""
    df_in = pd.read_csv(CSV_DIR / "t_2_1_ood_indomain_models.csv")
    cols_m = ("strict_UA", "strict_F1", "strict_WA", "ext_UA", "ext_F1", "ext_WA")
    mref = {c: df_in[c].max() for c in cols_m}
    rows: list[str] = []
    for _, r in df_in.iterrows():
        cells = (
            [
                r["Modell"],
                de_num(r["hop"], 2),
                de_num(r["alpha"], 1),
            ]
            + [bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref[c]))) for c in cols_m]
            + [de_pct(r["ΔUA_ext_strict"], 2, sign=True)]
        )
        rows.append(" & ".join(cells) + " \\\\")
    hdr = [
        " & & & \\multicolumn{3}{c}{\\textbf{\\emph{strict} ($n=173$)}} & \\multicolumn{3}{c}{\\textbf{\\emph{extended} ($n=221$)}} & \\\\",
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
        "\\textbf{Modell} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{UA} & \\textbf{F1} & \\textbf{WA} & \\textbf{UA} & \\textbf{F1} & \\textbf{WA} & \\textbf{$\\Delta$UA} \\\\",
    ]
    write_tex(
        "t_2_1_ood_indomain_models",
        wrap_table(
            "In-Domain-Sieger, Baseline und OOD-Favorit auf \\code{basis-global-emotions} in \\% bzw.\\ \\%p (ohne Linguistik)",
            "tab:2_1_ood_indomain",
            "lrrrrrrrrr",
            hdr,
            rows,
            fontsize="\\footnotesize",
            tabcolsep="4pt",
        ),
    )

    df_bv = pd.read_csv(CSV_DIR / "t_2_1_baseline_variation.csv")
    mref_bv = {c: df_bv[c].max() for c in ("strict_UA", "ext_UA", "Ø_UA")}
    rows_bv: list[str] = []
    for idx, r in df_bv.iterrows():
        if idx in (3, 6):
            rows_bv.append("\\midrule")
        rows_bv.append(
            " & ".join(
                [
                    de_num(r["hop_sec"], 2),
                    de_num(r["alpha"], 1),
                    bold_if(de_pct(r["strict_UA"], 2), bool(np.isclose(r["strict_UA"], mref_bv["strict_UA"]))),
                    bold_if(de_pct(r["ext_UA"], 2), bool(np.isclose(r["ext_UA"], mref_bv["ext_UA"]))),
                    bold_if(de_pct(r["Ø_UA"], 2), bool(np.isclose(r["Ø_UA"], mref_bv["Ø_UA"]))),
                    de_pct(r["ΔUA_ext_strict"], 2, sign=True),
                ]
            )
            + " \\\\"
        )
    hdr_bv = [
        "\\textbf{\\code{hop} (s)} & \\textbf{$\\alpha$} & \\textbf{\\emph{strict}-UA (\\%)} & \\textbf{\\emph{extended}-UA (\\%)} & \\textbf{$\\varnothing$-UA (\\%)} & \\textbf{$\\Delta$UA (\\%p)} \\\\",
    ]
    write_tex(
        "t_2_1_baseline_variation",
        wrap_table(
            "Variation der Baseline (\\code{PO\\_SO\\_VO\\_FO}) über alle \\code{hop}- und $\\alpha$-Konfigurationen (ohne Linguistik)",
            "tab:2_1_baseline_variation",
            "rrrrrr",
            hdr_bv,
            rows_bv,
            fontsize="\\small",
        ),
    )

    df_gt = pd.read_csv(CSV_DIR / "t_2_1_ood_global_top.csv")
    mref_gt = {c: df_gt[c].max() for c in ("strict_UA", "strict_F1", "strict_WA", "ext_UA", "ext_F1", "ext_WA", "Ø_UA")}
    rows_gt: list[str] = []
    for _, r in df_gt.iterrows():
        cells = (
            [
                f"\\code{{{tex_esc(r['variant_id'])}}}",
                de_num(r["hop_sec"], 2),
                de_num(r["alpha"], 1),
            ]
            + [
                bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref_gt[c])))
                for c in ("strict_UA", "strict_F1", "strict_WA", "ext_UA", "ext_F1", "ext_WA", "Ø_UA")
            ]
            + [f"{int(r['Rang_strict'])} / {int(r['Rang_ext'])}"]
        )
        rows_gt.append(" & ".join(cells) + " \\\\")
    hdr_gt = [
        " & & & \\multicolumn{3}{c}{\\textbf{\\emph{strict} ($n=173$)}} & \\multicolumn{3}{c}{\\textbf{\\emph{extended} ($n=221$)}} & & \\\\",
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
        "\\textbf{Variante} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{UA} & \\textbf{F1} & \\textbf{WA} & \\textbf{UA} & \\textbf{F1} & \\textbf{WA} & \\textbf{$\\varnothing$-UA} & \\textbf{Rg.\\ (s/e)} \\\\",
    ]
    write_tex(
        "t_2_1_ood_global_top",
        wrap_table(
            "Globale Top-Varianten auf \\code{basis-global-emotions} ohne Linguistik in \\% (\\emph{strict} vs.\\ \\emph{extended})",
            "tab:2_1_ood_global_top",
            "lrrrrrrrrrc",
            hdr_gt,
            rows_gt,
            fontsize="\\scriptsize",
            tabcolsep="3.1pt",
        ),
    )


def export_2_2() -> None:
    """Erzeugt die 2 Tabellen für Abschnitt 2.2 (Einfluss des Linguistik-Moduls)."""
    df_l = pd.read_csv(CSV_DIR / "t_2_2_ood_linguistic.csv")
    rows: list[str] = []
    for idx, r in df_l.iterrows():
        is_s = r["Subset"] == "strict"
        rows.append(
            " & ".join(
                [
                    r["Modell"] if is_s else "",
                    de_num(r["hop"], 2) if is_s else "",
                    de_num(r["alpha"], 1) if is_s else "",
                    f"\\emph{{{r['Subset']}}}",
                    de_pct(r["Ohne_UA"], 2),
                    de_pct(r["Mit_UA"], 2),
                    de_pct(r["ΔUA"], 2, sign=True),
                    de_pct(r["Mit_F1"], 2),
                    de_pct(r["Mit_WA"], 2),
                ]
            )
            + " \\\\"
        )
        if not is_s and idx < len(df_l) - 1:
            rows.append("\\midrule")
    hdr = [
        "\\textbf{Modell} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{Subset} & \\textbf{Ohne UA} & \\textbf{Mit UA} & \\textbf{$\\Delta$UA} & \\textbf{Mit F1} & \\textbf{Mit WA} \\\\",
        " & \\textbf{(s)} & & & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%p)} & \\textbf{(\\%)} & \\textbf{(\\%)} \\\\",
    ]
    write_tex(
        "t_2_2_ood_linguistic",
        wrap_table(
            "Einfluss des Linguistik-Moduls auf \\code{basis-global-emotions} (ohne vs.\\ mit Linguistik)",
            "tab:2_2_ood_linguistic",
            "lrrlrrrrr",
            hdr,
            rows,
            fontsize="\\footnotesize",
            tabcolsep="4.2pt",
        ),
    )

    df_gt = pd.read_csv(CSV_DIR / "t_2_2_ood_global_top_ling.csv")
    mref = {c: df_gt[c].max() for c in ("strict_UA", "strict_F1", "strict_WA", "ext_UA", "ext_F1", "ext_WA", "Ø_UA")}
    rows_gt: list[str] = []
    for _, r in df_gt.iterrows():
        cells = [
            f"\\code{{{tex_esc(r['variant_id'])}}}",
            de_num(r["hop_sec"], 2),
            de_num(r["alpha"], 1),
        ] + [
            bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref[c])))
            for c in ("strict_UA", "strict_F1", "strict_WA", "ext_UA", "ext_F1", "ext_WA", "Ø_UA")
        ]
        rows_gt.append(" & ".join(cells) + " \\\\")
    hdr_gt = [
        " & & & \\multicolumn{3}{c}{\\textbf{\\emph{strict} ($n=173$)}} & \\multicolumn{3}{c}{\\textbf{\\emph{extended} ($n=221$)}} & \\\\",
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
        "\\textbf{Variante} & \\textbf{\\code{hop}} & \\textbf{$\\alpha$} & \\textbf{UA} & \\textbf{F1} & \\textbf{WA} & \\textbf{UA} & \\textbf{F1} & \\textbf{WA} & \\textbf{$\\varnothing$-UA} \\\\",
    ]
    write_tex(
        "t_2_2_ood_global_top_ling",
        wrap_table(
            "Globale Top-Varianten auf \\code{basis-global-emotions} mit zugeschalteter Linguistik in \\%",
            "tab:2_2_ood_global_top_ling",
            "lrrrrrrrrr",
            hdr_gt,
            rows_gt,
            fontsize="\\footnotesize",
            tabcolsep="3.5pt",
        ),
    )


def export_2_3() -> None:
    """Erzeugt die 2 Tabellen für Abschnitt 2.3 (`full` vs. `medium` Intensität)."""
    df_p = pd.read_csv(CSV_DIR / "t_2_3_ood_intensity_paired.csv")
    cols_m = ("Full_UA", "Full_F1", "Full_WA", "Medium_UA", "Medium_F1", "Medium_WA")
    mref = {c: df_p[c].max() for c in cols_m}
    rows: list[str] = []
    for _, r in df_p.iterrows():
        cells = (
            [r["Modell"]]
            + [bold_if(de_pct(r[c], 2), bool(np.isclose(r[c], mref[c]))) for c in cols_m]
            + [de_pct(r["ΔUA_Full_Med"], 2, sign=True)]
        )
        rows.append(" & ".join(cells) + " \\\\")
    hdr = [
        " & \\multicolumn{3}{c}{\\textbf{\\emph{full} + Neutral ($n=122$)}} & \\multicolumn{3}{c}{\\textbf{\\emph{medium} + Neutral ($n=122$)}} & \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}",
        "\\textbf{Modell} & \\textbf{UA (\\%)} & \\textbf{F1 (\\%)} & \\textbf{WA (\\%)} & \\textbf{UA (\\%)} & \\textbf{F1 (\\%)} & \\textbf{WA (\\%)} & \\textbf{$\\Delta$UA (\\%p)} \\\\",
    ]
    write_tex(
        "t_2_3_ood_intensity_paired",
        wrap_table(
            "Starke (\\emph{full}) vs.\\ mittlere (\\emph{medium}) Ausdrucksstärke inkl.\\ Neutral (streng gepaart, mit Linguistik)",
            "tab:2_3_intensity_paired",
            "lrrrrrrr",
            hdr,
            rows,
            fontsize="\\footnotesize",
            tabcolsep="3.5pt",
        ),
    )

    df_e = pd.read_csv(CSV_DIR / "t_2_3_ood_intensity_emotions.csv")
    rows_e: list[str] = []
    for _, r in df_e.iterrows():
        rows_e.append(
            " & ".join(
                [
                    r["Emotion"],
                    de_pct(r["Full_Recall"], 1),
                    de_pct(r["Medium_Recall"], 1),
                    de_pct(r["ΔRecall"], 1, sign=True),
                ]
            )
            + " \\\\"
        )
    hdr_e = [
        "\\textbf{Emotion} & \\textbf{\\emph{full}-Recall (\\%)} & \\textbf{\\emph{medium}-Recall (\\%)} & \\textbf{$\\Delta$Recall (\\%p)} \\\\",
    ]
    write_tex(
        "t_2_3_ood_intensity_emotions",
        wrap_table(
            "Mittlerer Recall pro Emotion über alle sieben Referenzmodelle: \\emph{full} vs.\\ \\emph{medium} (mit Linguistik)",
            "tab:2_3_intensity_emotions",
            "lrrr",
            hdr_e,
            rows_e,
            fontsize="\\small",
        ),
    )


def export_2_4() -> None:
    """Erzeugt die 3 Tabellen für Abschnitt 2.4 (Text-Stimme-Konflikt `ood_conflict_stress`)."""
    df = pd.read_csv(CSV_DIR / "t_2_4_ood_neutral_conflict.csv")
    rows: list[str] = []
    rows_annex: list[str] = []
    for _, r in df.iterrows():
        p_str = "$<0{,}0001$" if float(r["p_Wilcoxon"]) < 0.0001 else de_num(r["p_Wilcoxon"], 4)
        rows.append(
            " & ".join(
                [
                    r["Modell"],
                    f"{de_pct(r['Neutral_ohne'], 1)} / {de_pct(r['Neutral_mit'], 1)}",
                    f"{de_pct(r['Exakt_Steer_ohne'], 1)} / {de_pct(r['Exakt_Steer_mit'], 1)}",
                    de_pct(r["Valenz_ohne"], 1),
                    de_pct(r["Valenz_mit"], 1),
                    de_pct(r["ΔValenz"], 1, sign=True),
                    de_pct(r["ΔP_Valenz"], 2, sign=True),
                    de_pct(r["ΔP_Neutral"], 2, sign=True),
                    p_str,
                ]
            )
            + " \\\\"
        )
        rows_annex.append(
            " & ".join(
                [
                    r["Modell"],
                    de_pct(r["Neutral_ohne"], 1),
                    de_pct(r["Neutral_mit"], 1),
                    de_pct(r["Exakt_Steer_ohne"], 1),
                    de_pct(r["Exakt_Steer_mit"], 1),
                    de_pct(r["ΔExakt"], 1, sign=True),
                    de_pct(r["Valenz_ohne"], 1),
                    de_pct(r["Valenz_mit"], 1),
                    de_pct(r["ΔValenz"], 1, sign=True),
                    de_pct(r["ΔP_Steer"], 2, sign=True),
                    de_pct(r["ΔP_Valenz"], 2, sign=True),
                    de_pct(r["ΔP_Neutral"], 2, sign=True),
                    p_str,
                ]
            )
            + " \\\\"
        )

    hdr = [
        "\\textbf{Modell} & \\textbf{Neutral} & \\textbf{Exakt} & \\textbf{Valenz} & \\textbf{Valenz} & \\textbf{$\\Delta$Val.} & \\textbf{$\\Delta P_{\\text{Val}}$} & \\textbf{$\\Delta P_{\\text{Neu}}$} & \\textbf{Wilcoxon} \\\\",
        " & \\textbf{o./m.\\ (\\%)} & \\textbf{o./m.\\ (\\%)} & \\textbf{ohne (\\%)} & \\textbf{mit (\\%)} & \\textbf{(\\%p)} & \\textbf{(\\%p)} & \\textbf{(\\%p)} & \\textbf{$p$-Wert} \\\\",
    ]
    write_tex(
        "t_2_4_ood_neutral_conflict",
        wrap_table(
            "Neutrale Sprechweise bei emotionalem Text (\\code{ood\\_conflict\\_stress}, $n=90$): Trefferquoten und Konfidenzverschiebung (vollständige Detailspalten vgl.\\ Tabelle~\\ref{tab:annex_2_4_conflict})",
            "tab:2_4_neutral_conflict",
            "lrrrrrrrr",
            hdr,
            rows,
            fontsize="\\scriptsize",
            tabcolsep="3.2pt",
        ),
    )

    hdr_a = [
        "\\textbf{Modell} & \\textbf{N.\\ o.} & \\textbf{N.\\ m.} & \\textbf{E.\\ o.} & \\textbf{E.\\ m.} & \\textbf{$\\Delta$E.} & \\textbf{V.\\ o.} & \\textbf{V.\\ m.} & \\textbf{$\\Delta$V.} & \\textbf{$\\Delta P_{\\text{St}}$} & \\textbf{$\\Delta P_{\\text{Val}}$} & \\textbf{$\\Delta P_{\\text{Neu}}$} & \\textbf{$p$} \\\\",
    ]
    write_tex(
        "t_2_4_ood_neutral_conflict_annex",
        wrap_table(
            "Vollständige Auswertung des Text-Stimme-Konflikts (\\code{ood\\_conflict\\_stress}, $n=90$; Quoten in \\%, Differenzen in \\%p)",
            "tab:annex_2_4_conflict",
            "lrrrrrrrrrrrr",
            hdr_a,
            rows_annex,
            fontsize="\\scriptsize",
            tabcolsep="2.0pt",
            short_caption="Vollständige Auswertung des Text-Stimme-Konflikts (\\code{ood\\_conflict\\_stress})",
        ),
    )

    dfs = pd.read_csv(CSV_DIR / "t_2_4_ood_neutral_by_steer.csv")
    rows_st: list[str] = []
    for _, r in dfs.iterrows():
        rows_st.append(
            " & ".join(
                [
                    r["Steer_Emotion"],
                    f"{int(round(r['n']))}",
                    de_pct(r["Neutral_mit"], 1),
                    de_pct(r["Exakt_mit"], 1),
                    de_pct(r["Valenz_mit"], 1),
                    de_pct(r["ΔP_Steer"], 2, sign=True),
                    de_pct(r["ΔP_Valenz"], 2, sign=True),
                ]
            )
            + " \\\\"
        )
    hdr_st = [
        "\\textbf{Ziel-Emotion} & \\textbf{$n$} & \\textbf{Neutral (\\%)} & \\textbf{Exakt (\\%)} & \\textbf{Valenz (\\%)} & \\textbf{$\\Delta P_{\\text{St}}$ (\\%p)} & \\textbf{$\\Delta P_{\\text{Val}}$ (\\%p)} \\\\",
    ]
    write_tex(
        "t_2_4_ood_neutral_by_steer",
        wrap_table(
            "Aufschlüsselung des Text-Stimme-Konflikts nach Ziel-Emotion ($\\varnothing$ über sieben Modelle, mit Linguistik)",
            "tab:2_4_neutral_by_steer",
            "lrrrrrr",
            hdr_st,
            rows_st,
            fontsize="\\footnotesize",
            tabcolsep="4.5pt",
        ),
    )


def export_2_5() -> None:
    """Erzeugt die 3 Tabellen für Abschnitt 2.5 (Konvergenz und Entscheidungsgeschwindigkeit)."""
    df = pd.read_csv(CSV_DIR / "t_2_5_ood_convergence.csv")
    mref = {
        "mean_UA": df["mean_UA"].max(),
        "last_UA": df["last_UA"].max(),
        "last5_UA": df["last5_UA"].max(),
        "settled_before_end_pct": df["settled_before_end_pct"].max(),
        "settled_correct_pct": df["settled_correct_pct"].max(),
        "corr_saved_sec": df["corr_saved_sec"].max(),
        "first_hit_pct": df["first_hit_pct"].max(),
    }

    rows: list[str] = []
    rows_annex: list[str] = []
    for _, r in df.iterrows():
        rows.append(
            " & ".join(
                [
                    r["Modell"],
                    f"{de_num(r['hop'], 2)} / {de_num(r['alpha'], 1)}",
                    bold_if(de_pct(r["mean_UA"], 2), bool(np.isclose(r["mean_UA"], mref["mean_UA"]))),
                    bold_if(de_pct(r["last_UA"], 2), bool(np.isclose(r["last_UA"], mref["last_UA"]))),
                    bold_if(de_pct(r["last5_UA"], 2), bool(np.isclose(r["last5_UA"], mref["last5_UA"]))),
                    bold_if(
                        de_pct(r["settled_before_end_pct"], 1),
                        bool(np.isclose(r["settled_before_end_pct"], mref["settled_before_end_pct"])),
                    ),
                    bold_if(
                        de_pct(r["settled_correct_pct"], 1),
                        bool(np.isclose(r["settled_correct_pct"], mref["settled_correct_pct"])),
                    ),
                    de_num(r["mean_n_flips"], 1),
                    bold_if(
                        f"{de_num(r['corr_saved_sec'], 2)} ({de_pct(r['corr_saved_pct'], 1)})",
                        bool(np.isclose(r["corr_saved_sec"], mref["corr_saved_sec"])),
                    ),
                    f"{bold_if(de_pct(r['first_hit_pct'], 1), bool(np.isclose(r['first_hit_pct'], mref['first_hit_pct'])))} / {de_num(r['corr_first_lead_sec'], 2)}",
                ]
            )
            + " \\\\"
        )
        rows_annex.append(
            " & ".join(
                [
                    r["Modell"],
                    de_pct(r["last_F1"], 2),
                    de_pct(r["last_WA"], 2),
                    de_pct(r["last5_F1"], 2),
                    de_pct(r["last5_WA"], 2),
                    de_num(r["mean_k_stab"], 1),
                    de_num(r["mean_t_stab_s"], 2),
                    f"{de_num(r['all_saved_sec'], 2)} ({de_pct(r['all_saved_pct'], 1)})",
                    f"{de_num(r['hits_first_lead_sec'], 2)} ({de_pct(r['hits_first_lead_pct'], 1)})",
                    de_pct(r["corr_first_lead_pct"], 1),
                ]
            )
            + " \\\\"
        )

    hdr = [
        "\\textbf{Modell} & \\textbf{$h$/$\\alpha$} & \\textbf{\\code{mean}} & \\textbf{\\code{last}} & \\textbf{\\code{last5}} & \\textbf{Einger.} & \\textbf{Korr.} & \\textbf{Flips} & \\textbf{Vorl.\\ stab.} & \\textbf{1.\\ Tr.\\ / Vorl.} \\\\",
        " & & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{(\\%)} & \\textbf{($\\varnothing$)} & \\textbf{korr.\\ s (\\%)} & \\textbf{(\\%) / s} \\\\",
    ]
    write_tex(
        "t_2_5_ood_convergence",
        wrap_table(
            "Konvergenz Richtung letztes Segment (\\code{ood\\_concordant} \\emph{extended}, $n=221$, mit Linguistik; ergänzende Spalten vgl.\\ Tabelle~\\ref{tab:annex_2_5_convergence})",
            "tab:2_5_convergence",
            "lcrrrrrrrr",
            hdr,
            rows,
            fontsize="\\scriptsize",
            tabcolsep="2.0pt",
        ),
    )

    hdr_a = [
        "\\textbf{Modell} & \\textbf{\\code{last}} & \\textbf{\\code{last}} & \\textbf{\\code{last5}} & \\textbf{\\code{last5}} & \\textbf{$\\varnothing k_{\\text{stab}}$} & \\textbf{$\\varnothing t_{\\text{stab}}$} & \\textbf{Vorl.} & \\textbf{1.\\ Tr.} & \\textbf{1.\\ Tr.} \\\\",
        " & \\textbf{F1 (\\%)} & \\textbf{WA (\\%)} & \\textbf{F1 (\\%)} & \\textbf{WA (\\%)} & \\textbf{(Seg.)} & \\textbf{(s)} & \\textbf{s (\\%)} & \\textbf{Hits} & \\textbf{korr.} \\\\",
    ]
    write_tex(
        "t_2_5_ood_convergence_annex",
        wrap_table(
            "Ergänzende Konvergenz-Kennzahlen zu Tabelle~\\ref{tab:2_5_convergence} (\\code{ood\\_concordant} \\emph{extended}, $n=221$, mit Linguistik)",
            "tab:annex_2_5_convergence",
            "lrrrrrrrrr",
            hdr_a,
            rows_annex,
            fontsize="\\scriptsize",
            tabcolsep="1.5pt",
        ),
    )

    dft = pd.read_csv(CSV_DIR / "t_2_5_convergence_over_time.csv")
    tcols = ["1 s", "2 s", "3 s", "4 s", "5 s", "6 s", "8 s", "10 s", "12 s", "15 s", "Ende"]
    mref_t = {c: dft[c].max() for c in tcols}
    rows_t: list[str] = []
    for _, r in dft.iterrows():
        cells = [r["Modell"]] + [bold_if(de_pct(r[c], 1), bool(np.isclose(r[c], mref_t[c]))) for c in tcols]
        rows_t.append(" & ".join(cells) + " \\\\")
    hdr_t = [
        "\\textbf{Modell} & \\textbf{1\\,s} & \\textbf{2\\,s} & \\textbf{3\\,s} & \\textbf{4\\,s} & \\textbf{5\\,s} & \\textbf{6\\,s} & \\textbf{8\\,s} & \\textbf{10\\,s} & \\textbf{12\\,s} & \\textbf{15\\,s} & \\textbf{Ende} \\\\",
    ]
    write_tex(
        "t_2_5_convergence_over_time",
        wrap_table(
            "Zeitlicher Verlauf der kumulativen \\code{last}-UA (\\%) über verstrichene Audio-Laufzeit (\\code{ood\\_concordant} \\emph{extended})",
            "tab:2_5_convergence_time",
            "lrrrrrrrrrrr",
            hdr_t,
            rows_t,
            fontsize="\\scriptsize",
            tabcolsep="3.2pt",
        ),
    )


def main() -> None:
    """CLI-Einstiegspunkt zum Export aller 22 formatierten LaTeX-Ergebnistabellen."""
    global CSV_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", type=Path, default=DEFAULT_CSV_DIR, help="Quellordner für Tabellen-CSVs")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Zielordner für exportierte .tex-Dateien")
    args = ap.parse_args()

    CSV_DIR = args.csv_dir
    OUT_DIR = args.out_dir

    export_1_1_to_1_3()
    export_1_4()
    export_1_5()
    export_1_6()
    export_2_1()
    export_2_2()
    export_2_3()
    export_2_4()
    export_2_5()
    print(f"[done] Alle Ergebnistabellen nach {OUT_DIR} exportiert.")


if __name__ == "__main__":
    main()
