#!/usr/bin/env python3
"""CSV (FCFS SC / FCFS DC / FCFS PDPWTW / TP) -> tableau LaTeX par classe.

Usage : python csv_to_tex_tp.py resultats.csv [sortie.tex]
"""
import sys
import pandas as pd

ENERGY_FACTOR = 1000   # conversion vers Wh
DECIMALS = 1
CLASSES = ["small", "medium", "large"]
METHODS = [
    "FCFS SC",
    "FCFS DC",
    "FCFS PDPWTW",
    "E_min PDPWTW",
    "TP",
]
RENAME = {
    "FCFS SC": "SC",
    "FCFS DC": "DC",
    "FCFS PDPWTW": "Savoye",
    "E_min PDPWTW": "State-based",
    "TP": "TP",
}
BASELINE = "FCFS SC"   # ΔE affiché "--" pour la référence
STATS = ("mean", "min", "max")
CAPTION = (r"Mean, minimum and maximum energy, energy variation ($\Delta$E) "
           r"relative to FCFS SC and CPU time per instance class.")
LABEL = "tab:TP_vs_FCFS_classes"


def fmt(x):
    if abs(x) < 0.05:
        return r"$<0.1$"
    return f"{x:.{DECIMALS}f}"


def main(csv_path, tex_path):
    df = pd.read_csv(csv_path)

    # 1) Colonnes utiles uniquement
    df = df[["Instance", "Size class", "Method",
             "Total energy", "Energy savings", "Execution time"]].copy()
    df["Total energy"] *= ENERGY_FACTOR
    df["Energy savings"] = df["Energy savings"].abs()

    # 2) Moyenne / min / max par classe et par méthode
    agg = (
        df.groupby(["Size class", "Method"])[
            ["Total energy", "Energy savings", "Execution time"]]
        .agg(list(STATS))
    )

    # 3) Tableau LaTeX
    lines = [
        r"\begin{table}[H]",
        r"  \centering",
        r"  \begin{tabularx}{\textwidth}{llrrrrrrrrr}",
        r"    \toprule",
        r"    \multirow{2}{*}{\textbf{Size}} & \multirow{2}{*}{\textbf{Method}} "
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
            e = [fmt(row[("Total energy", s)]) for s in STATS]
            if method == BASELINE:
                de = ["--"] * 3
            else:
                de = [fmt(row[("Energy savings", s)]) for s in STATS]
            t = [fmt(row[("Execution time", s)]) for s in STATS]
            first = (rf"\multirow{{{len(METHODS)}}}{{*}}{{{cls.capitalize()}}}"
                     if j == 0 else "")
            lines.append("    " + " & ".join([first, RENAME[method]] + t + e + de) + r" \\")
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
    file_name_csv = "SP2_SingleObjTP_vs_FCFS.csv"
    file_name_tex = "SP2_SingleObjTP_vs_FCFS_synth.tex"
    main(dir_name+file_name_csv,dir_name+file_name_tex)