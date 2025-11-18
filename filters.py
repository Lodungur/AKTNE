from typing import Dict, Tuple, List
import numpy as np
import pandas as pd

def radial_decay_status(df: pd.DataFrame,
                        tolerance: float = 0.05,
                        group_col: str = "sector",
                        radius_col: str = "radius",
                        value_col: str = "Wert",
                        ) -> pd.Series:
    missing = [c for c in (group_col, radius_col, value_col) if c not in df.columns]
    if missing:
        raise ValueError(f"radial_decay_status: Spalten fehlen: {missing}")
    status = pd.Series("outlier", index=df.index, name="status", dtype=object)

    for g in df[group_col].dropna().unique():
        sub = df[df[group_col] == g]
        sub = sub[np.isfinite(sub[radius_col]) & np.isfinite(sub[value_col])]
        if sub.empty:
            continue
        sub_sorted = sub.sort_values(radius_col)
        sector_ref = float(sub_sorted[value_col].max())
        max_inner = -np.inf
        first = True
        kept_idx: List[int] = []
        for idx, row in sub_sorted.iterrows():
            val = float(row[value_col])
            if first:
                kept_idx.append(idx)
                max_inner = val
                first = False
                continue
            allowed = max_inner + tolerance * sector_ref
            if val <= allowed:
                kept_idx.append(idx)
                if val > max_inner:
                    max_inner = val
        if kept_idx:
            status.loc[kept_idx] = "kept"
    return status


def match_to_new_dichte(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    """
    Erstellt in df1 eine neue Spalte 'Dichte' und befüllt sie mit Werten aus df2['Wert'],
    gematcht über den Index.

    Args:
        df1 (pd.DataFrame): DataFrame ohne 'Dichte'
        df2 (pd.DataFrame): Muss die Spalte 'Wert' enthalten

    Returns:
        pd.DataFrame: Kopie von df1 mit neuer Spalte 'Dichte'
    """

    if "Wert" not in df2.columns:
        raise ValueError("df2 muss die Spalte 'Wert' enthalten.")

    # Kopie von df1, um Original nicht zu verändern
    result = df1.copy()

    # Neue Spalte 'Dichte' anhand der Indexzuordnung erstellen
    result["Dichte"] = result.index.map(df2["Wert"])

    return result