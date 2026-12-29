"""
csv_to_latex.py
---------------
Lit un CSV, applique des transformations (filtres, renommage, conversions,
arrondi) et génère un tableau LaTeX prêt à coller dans votre document.
"""

import pandas as pd
import os

# ─────────────────────────────────────────────
# 1.  CONFIGURATION  ← modifiez cette section
# ─────────────────────────────────────────────

CSV_PATH = "results\\csv\\SP1_vs_FCFS.csv"         # chemin vers votre fichier CSV
OUTPUT_PATH = "results\\latex_tables\\SP1_vs_FCFS.tex"           # fichier de sortie LaTeX

# -- Filtres sur les lignes ---------------------------------------------------
#    Dictionnaire  colonne -> liste de valeurs à GARDER
#    Mettre {} pour ne filtrer aucune ligne.
ROW_FILTERS = {
    "Method": ["SP1"],     # ne garder que les lignes avec method = Optimal
}

# -- Colonnes à afficher (dans l'ordre souhaité) ------------------------------
#    Mettre None pour afficher toutes les colonnes du CSV.
COLUMNS_TO_KEEP = [
    "Instance",
    "Storages",
    'Total energy',
    "Total time",
    "Energy savings",
    "Total time savings",
    "Execution time",
]

# -- Renommage des colonnes ---------------------------------------------------
#    Dictionnaire  ancien nom -> nouveau nom affiché dans le tableau LaTeX.
COLUMN_RENAME = {
    "Instance":            "Instance",
    "Total energy":        r"Energy (kWh)",
    "Total time":          r"Time (s)",
    "Energy savings":      r"$\Delta$E (\%)",
    "Total time savings":  r"$\Delta$T (\%)",
}

# -- Transformations numériques ----------------------------------------------
#    Dictionnaire  colonne -> fonction Python appliquée à chaque valeur.
#    La fonction reçoit un float et doit renvoyer un float.
TRANSFORMS = {
    "Instance" : lambda x :int(x),
    "Total time": lambda x: x * 60,   # minutes → secondes
    # "Total time savings" est un pourcentage → pas de conversion
    
}

# -- Arrondi (nombre de décimales) -------------------------------------------
#    Dictionnaire  colonne -> nb de décimales.  Mettre None pour ne pas arrondir.
ROUND_DECIMALS = {
    "Instance":            None,
    "Total energy":        2,
    "Total time":          2,
    "Energy savings":      2,
    "Total time savings":  2,
    "Execution time":       2,
}

# -- Alignement LaTeX des colonnes -------------------------------------------
#    Dictionnaire  colonne -> lettre LaTeX ('c', 'r', 'l').
#    Les colonnes non listées reçoivent 'r' par défaut.
COLUMN_ALIGN = {
    "Instance": "c",
}

LEGENDE = "Comparison of energy and time savings of the optimal solution of SP1 compared to the FCFS method, for 10 randomly generated instances. Each instance is characterized by its rack shape and the number of storages performed. The optimal solution consistently shows significant energy savings and time reductions compared to the FCFS method, demonstrating the effectiveness of the SP1 optimization approach in this context."
LABEL = "tab:SP1_vs_FCFS"

# ─────────────────────────────────────────────
# 2.  TRAITEMENT  (ne rien modifier en dessous)
# ─────────────────────────────────────────────

def process(csv_path, output_path,
            row_filters, columns_to_keep, column_rename,
            transforms, round_decimals, column_align):

    # Chargement
    df = pd.read_csv(csv_path, index_col=0)
    print(f"✔ CSV chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    # Filtres lignes
    for col, values in row_filters.items():
        if col not in df.columns:
            print(f"⚠ Colonne de filtre introuvable : '{col}' — ignorée")
            continue
        before = len(df)
        df = df[df[col].isin(values)]
        print(f"✔ Filtre '{col}' ∈ {values} : {before} → {len(df)} lignes")

    # Sélection des colonnes
    if columns_to_keep is not None:
        missing = [c for c in columns_to_keep if c not in df.columns]
        if missing:
            print(f"⚠ Colonnes introuvables : {missing} — ignorées")
        columns_to_keep = [c for c in columns_to_keep if c in df.columns]
        df = df[columns_to_keep]
        print(f"✔ Colonnes conservées : {list(df.columns)}")

    # Transformations
    for col, func in transforms.items():
        if col not in df.columns:
            print(f"⚠ Colonne de transformation introuvable : '{col}' — ignorée")
            continue
        df[col] = df[col].apply(func)
        print(f"✔ Transformation appliquée sur '{col}'")

    # Arrondi
    for col, decimals in round_decimals.items():
        if col not in df.columns or decimals is None:
            continue
        df[col] = df[col].round(decimals)
        print(f"✔ Arrondi à {decimals} décimales sur '{col}'")

    # Renommage
    df = df.rename(columns=column_rename)
    print(f"✔ Colonnes renommées")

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
                cells.append(f"{val:.2f}")
            elif isinstance(val, float) and val == int(val):
                cells.append(str(int(val)))
            else:
                cells.append(str(val))
        lines.append("    " + " & ".join(cells) + r" \\")

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabularx}")
    lines.append(r"  \caption{" + LEGENDE + "}")
    lines.append(r"  \label{" + LABEL + "}")
    lines.append(r"\end{table}")

    latex = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"\n✔ Tableau LaTeX écrit dans : {output_path}")
    print("\n── Aperçu ──────────────────────────────────────────────")
    print(latex)
    return latex


# ─────────────────────────────────────────────
# 3.  POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        print(f"❌ Fichier CSV introuvable : {CSV_PATH}")
        print("   Modifier la variable CSV_PATH en haut du script.")
    else:
        process(
            csv_path=CSV_PATH,
            output_path=OUTPUT_PATH,
            row_filters=ROW_FILTERS,
            columns_to_keep=COLUMNS_TO_KEEP,
            column_rename=COLUMN_RENAME,
            transforms=TRANSFORMS,
            round_decimals=ROUND_DECIMALS,
            column_align=COLUMN_ALIGN,
        )