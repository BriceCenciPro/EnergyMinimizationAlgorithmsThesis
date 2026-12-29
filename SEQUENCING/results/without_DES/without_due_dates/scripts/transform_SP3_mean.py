#!/usr/bin/env python3
"""CSV (FCFS / DMH) -> tableau LaTeX agrégé par classe d'instance.

Usage : python csv_to_tex_dmh.py resultats.csv [sortie.tex]
"""
import sys
import pandas as pd

ENERGY_FACTOR = 1000   # kWh -> Wh
DECIMALS = 2
CLASSES = ["small", "medium", "large"]
METHODS = ["FCFS", "DMH"]
BASELINE = "FCFS"      # ΔE affiché "--" pour la référence
STATS = ("mean", "min", "max")
CAPTION = (r"Mean, minimum and maximum energy, energy variation ($\Delta$E) "
           r"relative to FCFS and CPU time per instance class.")
LABEL = "tab:DMH_vs_FCFS_classes"

ENERGY = "Total Energy (kWh)"
SAVINGS = "Energy savings"
CPU = "Execution time"


def fmt(x):
    if abs(x) < 0.01:
        return r"$<0.01$"
    return f"{x:.{DECIMALS}f}"


def main(csv_path, tex_path):
    df = pd.read_csv(csv_path)

    # 1) Colonnes utiles uniquement
    df = df[["Instance type", "Size class", "Method", ENERGY, SAVINGS, CPU]].copy()
    df[ENERGY] *= ENERGY_FACTOR
    df[SAVINGS] = df[SAVINGS].abs()

    # 2) Moyenne / min / max par classe et par méthode
    agg = df.groupby(["Size class", "Method"])[[ENERGY, SAVINGS, CPU]].agg(list(STATS))

    # 3) Tableau LaTeX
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
            e = [fmt(row[(ENERGY, s)]) for s in STATS]
            de = ["--"] * 3 if method == BASELINE else [fmt(row[(SAVINGS, s)]) for s in STATS]
            t = [fmt(row[(CPU, s)]) for s in STATS]
            first = (rf"\multirow{{{len(METHODS)}}}{{*}}{{{cls.capitalize()}}}"
                     if j == 0 else "")
            if method == BASELINE:
                gap_row = agg.loc[(cls, "DMH")]
                de = [
                    rf"\multirow{{{len(METHODS)}}}{{*}}{{{fmt(gap_row[(SAVINGS, stat)])}}}"
                    for stat in STATS
                ]
            else:
                de = [""] * len(STATS)
            lines.append("    " + " & ".join([first, method] + t + e + de) + r" \\")
        if i < len(CLASSES) - 1:
            lines.append(r"    \midrule")

    lines += [
        r"    \bottomrule",
        r"  \end{tabularx}",
        rf"  \caption{{{CAPTION}}}",
        rf"  \label{{{LABEL}}}",
        r"\end{table}",
        "",
    ]

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Fichier écrit : {tex_path}")


if __name__ == "__main__":
    dir_name = "results\\without_DES\\without_due_dates\\"
    file_name_csv = "SP3_vs_FCFS_backpropagation.csv"
    file_name_tex = "SP3_vs_FCFS_backpropagation_synth.tex"
    main(dir_name+file_name_csv,dir_name+file_name_tex)