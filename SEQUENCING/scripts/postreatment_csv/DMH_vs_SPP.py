import pandas as pd
import os
import inspect
#IMPORTANT !!!!!!!!!!
# faire un autre dataframe aggregated_results = pd.DataFrame(columns=['Rack shape','Number of totes','Energy (kWh)','Execution time'])
#et on renvoie deux fichier .tex un avec l'original formaté et l'autre avec les résultats aggrégés pour le
#nombre de bacs et rack shape pour avoir la moyenne de consommation et de temps d'exécution pour chaque catégorie. Ça permettra d'avoir une vision plus globale de la performance de DMH sur les grandes instances, en plus des résultats détaillés pour chaque instance individuelle.

# ─────────────────────────────────────────────
# 1.  CONFIGURATION
# ─────────────────────────────────────────────

CSV_PATH = "results\\csv\\SPP_vs_SPP-4_vs_DMH.csv"     # chemin vers fichier CSV
OUTPUT_PATH = "results\\latex_tables\\SPP_vs_SPP-4_vs_DMH.tex"    # fichier de sortie LaTeX

# -- Filtres sur les lignes ---------------------------------------------------
#    Dictionnaire  colonne -> liste de valeurs à GARDER
#    Mettre {} pour ne filtrer aucune ligne.
ROW_FILTERS = {}    # ne garder que les lignes avec method = Optimal}

ROW_IDX_FILTERS = {} # ne garder que les lignes avec un index spécifique (ex: {0, 2, 5})


# -- Colonnes à afficher (dans l'ordre souhaité) ------------------------------
#    Mettre None pour afficher toutes les colonnes du CSV.
COLUMNS_TO_KEEP = [
    "Number of totes",
    "Method",
    "Energy (kWh)",
    "Energy gap with optimal",
    "Execution time"
]

# -- Renommage des colonnes ---------------------------------------------------
#    Dictionnaire  ancien nom -> nouveau nom affiché dans le tableau LaTeX.
COLUMN_RENAME = {
    "Total time (min)" : "Total time (s)",
    "Energy gap with optimal" : "Energy gap with optimal (\%)",
    "Execution time" : "Execution time (s)"
}

# -- Transformations numériques ----------------------------------------------
#    Dictionnaire  colonne -> fonction Python appliquée à chaque valeur.
TRANSFORMS = {
    "Instance" : lambda x : int(x),
    "Energy gap with optimal" : lambda x,row: "\_" if x < 10**(-9) and row['Method'] == 'SPP' else x,
   #"Energy (kWh)" : lambda x: x * 1000,   # convertir kWh → Wh
    "Number of totes" : lambda x :int(x),
    # "Total Time savings" est un pourcentage → pas de conversion
}


# -- Arrondi (nombre de décimales) -------------------------------------------
#    Dictionnaire  colonne -> nb de décimales.  Mettre None pour ne pas arrondir.
ROUND_DECIMALS = {
    "Number of totes" : None,
    "Method" : None,
    "Energy (kWh)" : 4,
    "Total time (min)" : 2,
    "Energy gap with optimal" : 2,
    "Time gap with optimal" : 2,
    "Execution time" : 2
}


# -- Alignement LaTeX des colonnes -------------------------------------------
#    Dictionnaire  colonne -> lettre LaTeX ('c', 'r', 'l','X').
#    Les colonnes non listées reçoivent 'r' par défaut.
COLUMN_ALIGN = {
    "Number of totes": "X",
    "Method": "X",
    "Energy (kWh)": "r",
    "Energy gap with optimal": "r",
    "Time gap with optimal": "r",
    "Execution time": "r"
}


LEGENDE = "Comparison of DMH and SPP on instances with heuristic costs. The table shows the energy consumption (in kWh), the gap with the optimal solution (in \%) and the execution time (in seconds) for each method on different instances characterized by their rack shape and number of totes."
LABEL = "DMH_vs_SPP"


# ─────────────────────────────────────────────
# 2.  TRAITEMENT  (ne rien modifier en dessous)
# ─────────────────────────────────────────────

def aggregate(df, groupby_cols,round_decimals,column_rename):
    # Nettoyage des valeurs aberrantes (gaps quasi-nuls dus à la virgule flottante)
    df["Energy gap with optimal"] = df["Energy gap with optimal"].abs()
    df.loc[df["Energy gap with optimal"] < 1e-10, "Energy gap with optimal"] = 0.0

    # Arrondi
    for col, decimals in round_decimals.items():
        if col not in df.columns or decimals is None:
            continue
        df[col] = df[col].round(decimals)
        print(f"✔ Arrondi à {decimals} décimales sur '{col}'")
        
    results = []

    for (rack_shape, nb_totes), group in df.groupby(groupby_cols):
        spp  = group[group["Method"] == "SPP"]
        spp4 = group[group["Method"] == "SPP-4"]
        dmh  = group[group["Method"] == "DMH"]

        results.append({
            "Rack shape":               rack_shape,
            "Number of totes":          nb_totes,
            "Mean gap SPP-4/SPP (%)":   spp4["Gap with optimal"].mean(),
            "Mean gap DMH/SPP (%)":     dmh["Gap with optimal"].mean(),
            "Mean exec time SPP (s)":   spp["Execution time"].mean(),
            "Mean exec time SPP-4 (s)": spp4["Execution time"].mean(),
            "Mean exec time DMH (s)":   dmh["Execution time"].mean(),
        })
        
    # Renommage
    df = df.rename(columns=column_rename)
    print(f"✔ Colonnes renommées")


    summary = pd.DataFrame(results)
    return summary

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

    # Arrondi
    for col, decimals in round_decimals.items():
        if col not in df.columns or decimals is None:
            continue
        df[col] = df[col].round(decimals)
        print(f"✔ Arrondi à {decimals} décimales sur '{col}'")
        
    # Transformations
    for col, func in transforms.items():
        if col not in df.columns:
            print(f"⚠ Colonne de transformation introuvable : '{col}' — ignorée")
            continue
        
        # Détecter si la fonction attend (valeur) ou (valeur, row)
        
        n_args = len(inspect.signature(func).parameters)
        if n_args == 1:
            df[col] = df[col].apply(func)
        elif n_args == 2:
            df[col] = df.apply(lambda row: func(row[col], row), axis=1)
        print(f"✔ Transformation appliquée sur '{col}'")

    # Renommage
    df = df.rename(columns=column_rename)
    print(f"✔ Colonnes renommées")

    latex = write_latex_table(df, output_path, caption=LEGENDE, label=LABEL, column_align=column_align)
    print(f"✔ Table LaTeX écrite : {output_path}")
    return latex,df


# ─────────────────────────────────────────────
# 3.  POINT D'ENTRÉE
# ─────────────────────────────────────────────

if __name__ == "__main__":
    if not os.path.exists(CSV_PATH):
        print(f"❌ Fichier CSV introuvable : {CSV_PATH}")
        print("   Modifier la variable CSV_PATH en haut du script.")
    else:
        df = pd.read_csv(CSV_PATH, index_col=0)
        
        
        latex,df =process(
            csv_path=CSV_PATH,
            output_path=OUTPUT_PATH,
            row_filters=ROW_FILTERS,
            columns_to_keep=COLUMNS_TO_KEEP,
            column_rename=COLUMN_RENAME,
            transforms=TRANSFORMS,
            round_decimals=ROUND_DECIMALS,
            column_align=COLUMN_ALIGN,
        )