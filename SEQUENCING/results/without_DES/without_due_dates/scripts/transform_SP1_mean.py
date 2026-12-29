#!/usr/bin/env python3
"""Transforme le CSV de résultats en tableau LaTeX agrégé par classe d'instance.

Usage : python csv_to_tex.py resultats.csv [sortie.tex]
"""
import sys
import pandas as pd

ENERGY_FACTOR = 1000   # conversion vers Wh (comme dans le tableau exemple)
DECIMALS = 2
CLASSES = ["small", "medium", "large"]
METHODS = ["FCFS", "SP1"]
BASELINE = "FCFS"      # ΔE n'a pas de sens pour la méthode de référence -> "--"


def fmt(x):
    if abs(x) < 0.01:
        return r"$<0.01$"
    return f"{x:.{DECIMALS}f}"


def main(csv_path, tex_path):
    df = pd.read_csv(csv_path)

    # 1) On ne garde que les colonnes utiles
    cols = ["Instance", "Size class", "Method",
            "Total energy", "Energy savings", "Execution time"]
    df = df[cols].copy()
    df["Total energy"] *= ENERGY_FACTOR
    df["Energy savings"] = df["Energy savings"].abs()

    # 2) Agrégation par classe et par méthode : moyenne, min, max
    agg = (
        df.groupby(["Size class", "Method"])[
            ["Total energy", "Energy savings", "Execution time"]]
        .agg(["mean", "min", "max"])
    )

    # 3) Construction du tableau LaTeX
    lines = [
        r"\begin{table}[H]",
        r"  \centering",
        r"  \begin{tabularx}{\textwidth}{llrrrrrrrrr}",
        r"    \toprule",
        r"    \multirow{2}{*}{\textbf{Class}} & \multirow{2}{*}{\textbf{Method}} "
        r"& \multicolumn{3}{c}{\textbf{CPU time (s)}} "
        r"& \multicolumn{3}{c}{\textbf{Energy (Wh)}} "
        r"& \multicolumn{3}{c}{\textbf{$\Delta$E (\%)}} \\",
        r"    \cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        r"     &  & \textbf{Mean} & \textbf{Min} & \textbf{Max} "
        r"& \textbf{Mean} & \textbf{Min} & \textbf{Max} "
        r"& \textbf{Mean} & \textbf{Min} & \textbf{Max} \\",
        r"    \midrule",
    ]

    for i, cls in enumerate(CLASSES):
        for j, method in enumerate(METHODS):
            row = agg.loc[(cls, method)]
            stats = ("mean", "min", "max")
            e = [fmt(row[("Total energy", s)]) for s in stats]
            if method == BASELINE:
                de = ["--"] * 3
            else:
                de = [fmt(row[("Energy savings", s)]) for s in stats]
            t = [fmt(row[("Execution time", s)]) for s in stats]
            first = (
                rf"\multirow{{{len(METHODS)}}}{{*}}{{{cls.capitalize()}}}"
                if j == 0 else ""
            )
            if method == BASELINE:
                gap_row = agg.loc[(cls, "SP1")]
                de = [
                    rf"\multirow{{{len(METHODS)}}}{{*}}{{{fmt(gap_row[('Energy savings', stat)])}}}"
                    for stat in stats
                ]
            else:
                de = [""] * len(stats)
            cells = [first, method] + t + e + de
            lines.append("    " + " & ".join(cells) + r" \\")
        if i < len(CLASSES) - 1:
            lines.append(r"    \midrule")

    lines += [
        r"    \bottomrule",
        r"  \end{tabularx}",
        r"  \caption{Mean, minimum and maximum energy, energy savings "
        r"($\Delta$E) and CPU time per instance class for FCFS and SP1.}",
        r"  \label{tab:SP1_vs_FCFS_classes}",
        r"\end{table}",
        "",
    ]

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Fichier écrit : {tex_path}")


if __name__ == "__main__":
    dir_name = "results\\without_DES\\without_due_dates\\"
    file_name_csv = "SP1_vs_FCFS.csv"
    file_name_tex = "SP1_vs_FCFS_synth.tex"
    main(dir_name+file_name_csv,dir_name+file_name_tex)