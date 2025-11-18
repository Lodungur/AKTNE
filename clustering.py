import numpy as np
import pandas as pd


def normiere_inside(df, value_col="Wert", enthalten_col="Enthalten"):
    """
    Führt Min-Max-Normierung (0..1) für alle Punkte durch, die als 'Inside' markiert sind.
    """
    df = df.copy()

    # Sicherstellen, dass die Inside-Markierung vorhanden ist
    if enthalten_col not in df.columns:
        raise ValueError(
            f"Spalte '{enthalten_col}' fehlt. Bitte zuerst 'assign_radius_cluster_manuell' ausführen."
        )

    df["Normiert_Inside"] = pd.NA
    mask_inside = df[enthalten_col] == "Inside"
    inside_points = df.loc[mask_inside, value_col]

    if not inside_points.empty:
        min_val = inside_points.min()
        max_val = inside_points.max()

        if max_val > min_val:
            df.loc[mask_inside, "Normiert_Inside"] = (
                    (inside_points - min_val) / (max_val - min_val)
            )
        else:
            # Alle Werte gleich → alles auf 1 setzen
            df.loc[mask_inside, "Normiert_Inside"] = 1.0

    return df

def assign_radius_cluster(
    df1,
    df2,
    cluster_name,
    radius,
    x_col="x",
    y_col="y",
    value_col="Wert",
    density_col="Dichte",
    density_threshold=0.25,
    manual_highpoint=None
):
    """
    Weist DataFrame2 einen neuen Radius-Cluster zu basierend auf dem Hochpunkt (max Wert)
    aus DataFrame1 für einen bestimmten Cluster.
    Dabei wird der Hochpunkt nur aus Punkten gewählt, deren Dichte in df2 > threshold ist.

    Annahme: df1 und df2 haben denselben Index und die gleichen Punkte.
    """
    if manual_highpoint is not None:
        # Manuell gesetzter Hochpunkt
        x_high, y_high = manual_highpoint
    else:
        # Clusterpunkte aus df1 bestimmen
        if cluster_name is None:
            raise ValueError("Entweder cluster_name oder manual_highpoint muss angegeben sein.")

        # 1. Clusterpunkte aus df1 bestimmen
        cluster_points = df1[df1["K_mean_Cluster"] == cluster_name]

        # 2. Maskiere mit Dichte aus df2
        mask_density = df2[density_col] > density_threshold
        cluster_points = cluster_points[mask_density.loc[cluster_points.index]]

        if cluster_points.empty:
            raise ValueError(
                f"Cluster '{cluster_name}' hat keine Punkte mit Dichte > {density_threshold}."
            )

        # 3. Hochpunkt bestimmen (höchster Wert im Cluster, nach Dichte gefiltert)
        high_point = cluster_points.loc[cluster_points[value_col].idxmax()]
        x_high, y_high = high_point[x_col], high_point[y_col]

    # 4. Distanzberechnung in df2
    df2 = df2.copy()
    df2["distance_to_highpoint"] = np.sqrt(
        (df2[x_col] - x_high) ** 2 + (df2[y_col] - y_high) ** 2
    )

    # 5. Neue Clusterzuweisung
    df2["Radius_Cluster"] = np.where(
        df2["distance_to_highpoint"] <= radius, "Inside", "Outside"
    )

    return df2, manual_highpoint

def assign_radius_cluster_manuell(
        df2,
        radius,
        manual_highpoint,
        x_col="x",
        y_col="y",
        value_col="Wert",
        iterations=2
):
    """
    Weist DataFrame2 eine 'Enthalten'-Kategorie zu (Inside/Outside)
    basierend auf einem manuell gesetzten Hochpunkt.
    Der Hochpunkt wird bis zu 'iterations'-mal aktualisiert, indem innerhalb des Radius
    der Punkt mit dem höchsten Wert gesucht wird.

    Parameter:
    ----------
    df2 : DataFrame
        DataFrame mit den Punkten (muss x, y enthalten).
    radius : float
        Radius für die Clustereinteilung.
    manual_highpoint : tuple (x_high, y_high)
        Initial gesetzter Hochpunkt.
    x_col, y_col : str
        Spaltennamen für die Koordinaten.
    value_col : str
        Spaltenname für den Wert, um den Hochpunkt zu bestimmen.
    iterations : int
        Anzahl der Wiederholungen für die Hochpunkt-Suche (Standard = 2).

    Rückgabe:
    ---------
    DataFrame mit den Spalten:
      - distance_to_highpoint (float)
      - Enthalten ("Inside"/"Outside")
      - Highpoint (bool, True nur beim finalen Hochpunkt)
    """

    if manual_highpoint is None:
        raise ValueError("manual_highpoint muss angegeben sein (x,y).")

    df2 = df2.copy()
    x_high, y_high = manual_highpoint

    for _ in range(iterations):
        # Distanz berechnen
        df2["distance_to_highpoint"] = np.sqrt(
            (df2[x_col] - x_high) ** 2 + (df2[y_col] - y_high) ** 2
        )

        # Einteilung Inside/Outside
        df2["Enthalten"] = np.where(
            df2["distance_to_highpoint"] <= radius, "Inside", "Outside"
        )

        # Hochpunkt innerhalb von Inside-Punkten aktualisieren
        inside_points = df2[df2["Enthalten"] == "Inside"]
        if not inside_points.empty:
            max_point = inside_points.loc[inside_points[value_col].idxmax()]
            x_high, y_high = max_point[x_col], max_point[y_col]

    # Finalen Hochpunkt markieren
    df2["Highpoint"] = False
    df2.loc[(df2[x_col] == x_high) & (df2[y_col] == y_high), "Highpoint"] = True

    return df2


def radial_bin_offset_only(
        df,
        werte_threshold=0.1,
        value_col="Normiert_Inside",
        enthalten_col="Enthalten",
        density_col=None,
        existing_bin_col="Bin_Radius"
        ):
    """
    Übernimmt bestehende Bin-Indizes ('Bin_Radius') und filtert sie nach
    den Kriterien 'Inside', 'Werte-Threshold' und optional 'Dichte'.

    * Normierung wurde entfernt (jetzt in normiere_inside).
    """

    df = df.copy()

    # Prüfung auf erforderliche Spalten
    required_cols = ["Normiert_Inside", enthalten_col, value_col, existing_bin_col]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(
            f"Fehlende Spalten. Bitte vorher 'normiere_inside' und 'r_value_binning_3' ausführen. Benötigt: {required_cols}"
        )

    # Die Spalte 'Normiert_Inside' existiert nun bereits!

    # --- Filterung und Zuweisung des Offsets ---

    df["Radial_Bin_Offset"] = pd.NA

    # Maske für gültige Punkte (Die Inside-Prüfung wird HIER nur einmal verwendet,
    # da die Spalte 'Enthalten' bereits definiert ist.)
    mask_inside = df[enthalten_col] == "Inside"

    # Gültige Punkte: Inside UND Wert über Threshold
    mask_valid = (df[value_col] > werte_threshold) & mask_inside

    # Optional: Dichte berücksichtigen
    if density_col is not None and density_col in df.columns:
        mask_valid = mask_valid & (df[density_col] > 0.01)

    # Bin-Indizes für gültige Punkte direkt aus der vorhandenen Spalte kopieren
    if mask_valid.any():
        df.loc[mask_valid, "Radial_Bin_Offset"] = df.loc[mask_valid, existing_bin_col]

    return df
