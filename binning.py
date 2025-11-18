import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os


def r_value_binning(df, n_bins=20, bin_edges=None, cluster_col="cluster",
                      radius_col="distance_to_highpoint", bin_col="Bin_Radius",
                      rmax=20):
    """
    Führt EINE durchgehende lineare Binneneinteilung basierend auf dem bestehenden
    Radius ('distance_to_highpoint') durch.

    * Es wird KEINE Peak-Suche oder separate Bin 1 Zuweisung durchgeführt.
    * Bin-Indizes starten bei 1.
    * Die Logik für logarithmische Bins wurde entfernt.
    """
    df = df.copy()

    # Sicherstellen, dass die Spalten vorhanden sind
    required_cols = ["distance_to_highpoint", "Highpoint", "x", "y"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(
            f"Fehlende Spalten im DataFrame. Bitte zuerst 'assign_radius_cluster_manuell' ausführen. Benötigt: {required_cols}"
        )

    def _bin_cluster(g):
        # 1. Peak-Zentrum aus VORHERIGER Funktion ermitteln und mitschreiben
        peak_point = g[g["Highpoint"] == True]
        if peak_point.empty:
             cx, cy = np.nan, np.nan
        else:
             cx, cy = peak_point.iloc[0][["x", "y"]]

        # 2. Radius aus VORHANDENER Spalte übernehmen
        r = g[radius_col]

        # 3. Bin-Grenzen bestimmen (NUR Lineare Logik)
        if bin_edges is not None:
            edges = np.asarray(bin_edges, dtype=float)
        else:
            # Erstellt n_bins gleichmäßige, lineare Intervalle von 0.0 bis rmax
            edges = np.linspace(0.0, rmax, n_bins + 1)

        # 4. Alle Punkte normal binning (KEINE separate Bin 1 Logik)
        # pd.cut liefert 0-basierte Indizes. Wir addieren +1, um Bin 1 zu starten.
        g[bin_col] = pd.cut(r,
                            bins=edges,
                            labels=False,
                            include_lowest=True,
                            right=True) + 1  # Start bei 1!

        # 5. Zentrum mitschreiben
        g["cx"] = cx
        g["cy"] = cy
        return g

    # Warnung ausblenden (bleibt erhalten)
    warnings.filterwarnings(
        "ignore",
        message="DataFrameGroupBy.apply operated on the grouping columns",
        category=FutureWarning
    )

    if cluster_col in df.columns:
        df = df.groupby(cluster_col, group_keys=False).apply(_bin_cluster)
    else:
        df = _bin_cluster(df)

    return df

# def r_value_binning(df, n_bins=10, bin_edges=None, cluster_col="cluster", value_col="Wert",
#                     x_col="x", y_col="y", radius_col="Radius", bin_col="Bin_Radius",rmax=10   ):
#     """
#     Für jedes Cluster (z. B. 'A','B'):
#       - finde den Punkt mit maximalem 'Wert' -> (cx, cy)
#       - berechne den Radius jedes Punkts zu (cx, cy)
#       - teile die Radien in konzentrische Ringe (Bins) ein
#       - Peak-Punkt kommt alleine in Bin 1, danach normale Bins ab 2
#     Schreibt Spalten [radius_col, bin_col, 'cx', 'cy'] ins DataFrame zurück.
#     """
#     df = df.copy()
#
#     def _bin_cluster(g):
#         # Peak-Zentrum bestimmen (höchster Wert)
#         peak_idx = g[value_col].idxmax()
#         cx, cy = g.loc[peak_idx, [x_col, y_col]]
#
#         # Radius berechnen
#         r = np.sqrt((g[x_col] - cx) ** 2 + (g[y_col] - cy) ** 2)
#
#         # Bin-Grenzen bestimmen
#         if bin_edges is not None:
#             edges = np.asarray(bin_edges, dtype=float)
#         else:
#             edges = np.linspace(0.0, rmax, n_bins + 1)
#
#         # Alle Punkte außer Peak-Punkt normal binning
#         g[radius_col] = r
#         g[bin_col] = pd.cut(r, bins=edges, labels=False, include_lowest=True, right=True) + 2  # Start bei 2!
#
#         # Peak-Punkt bekommt exklusiv Bin 1
#         g.loc[peak_idx, bin_col] = 1
#
#         # Zentrum mitschreiben
#         g["cx"] = cx
#         g["cy"] = cy
#         return g
#
#     # Warnung über zukünftiges Pandas-Verhalten ausblenden
#     warnings.filterwarnings(
#         "ignore",
#         message="DataFrameGroupBy.apply operated on the grouping columns",
#         category=FutureWarning
#     )
#
#     if cluster_col in df.columns:
#         df = df.groupby(cluster_col, group_keys=False).apply(_bin_cluster)
#     else:
#         df = _bin_cluster(df)
#
#     return df
#
