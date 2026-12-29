import pandas as pd
import os
import inspect


CSV_PATH = "results\\csv\\Instances_without_due_dates_details.csv"         # chemin vers votre fichier CSV
OUTPUT_PATH = "results\\latex_tables\\Instances_without_due_dates_details.tex"  

LEGENDE = "Detailed characteristics of the instances without due dates."
LABEL = "Instances_without_due_dates"  # label pour les références dans LaTeX

def write_latex_table(df, output_path,column_rename={}, caption="", label="", column_align={}):
    # ── Génération LaTeX ──────────────────────────────────────────────────────
    cols = list(df.columns)

    # Alignement
    def get_align(display_name):
        # retrouver l'ancien nom pour chercher dans column_align
        original = {v: k for k, v in column_rename.items()}.get(display_name, display_name)
        return column_align.get(original, column_align.get(display_name, "r"))

    col_spec = "".join(get_align(c) for c in cols)

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"  \centering")
    lines.append(r"  \begin{tabularx}{\textwidth}{" + col_spec + "}")
    lines.append(r"    \toprule")

    # En-tête
    header = " & ".join(f"\\textbf{{{c}}}" for c in cols) + r" \\"
    lines.append(f"    {header}")
    lines.append(r"    \midrule")

    # Données
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, float) and val != int(val):
                cells.append(f"{val}")
            elif isinstance(val, float) and val == int(val):
                cells.append(str(int(val)))
            else:
                cells.append(str(val))
        lines.append("    " + " & ".join(cells) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabularx}")
    lines.append(r"  \caption{" + LEGENDE + "}")
    lines.append(r"  \label{tab:" + LABEL + "}")
    lines.append(r"\end{table}")

    latex = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"\n✔ Tableau LaTeX écrit dans : {output_path}")
    print("\n── Aperçu ──────────────────────────────────────────────")
    print(latex)
    return latex

if __name__ == "__main__":
    # 1. Lire le CSV
    df = pd.read_csv(CSV_PATH)
    print(f"✔ CSV chargé depuis : {CSV_PATH}")
    # write the LaTeX table
    write_latex_table(df, OUTPUT_PATH)