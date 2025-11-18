import pandas as pd


def match_with_one_coords_by_filenames(phys_dict, coords_dict, phys_files):
    """
    Führt die DataFrames in phys_dict mit einem einzelnen Koordinaten-DataFrame
    aus coords_dict zusammen (Match auf "Index" Spalte).

    Parameter:
    ----------
    phys_dict : dict
        Dictionary mit physikalischen Daten DataFrames, keyed by filename/timestamp.
    coords_dict : dict
        Dictionary, das EIN Koordinaten-DataFrame enthält.
    phys_files : list
        Liste der Dateinamen, die als Schlüssel für das Ausgabe-Dictionary verwendet werden.

    Rückgabe:
    ---------
    dict: Dictionary von zusammengeführten DataFrames, keyed by phys_files.
    """

    # --- ANPASSUNG 1: Koordinaten-DataFrame extrahieren ---
    # Es wird angenommen, dass coords_dict nur ein Element enthält.
    if not coords_dict or not isinstance(coords_dict, dict):
        raise ValueError("coords_dict muss ein Dictionary sein und darf nicht leer sein.")

    # Das einzige Koordinaten-DataFrame wird extrahiert
    coords_df = list(coords_dict.values())[0]

    # Prüfung, ob die Schlüssel von phys_dict und phys_files übereinstimmen
    phys_keys = sorted(phys_dict.keys())
    if len(phys_keys) != len(phys_files):
        raise ValueError("Die Anzahl der Schlüssel in phys_dict stimmt nicht mit der Länge von phys_files überein.")

    # --- ANPASSUNG 2: Iteration und Zusammenführung ---

    # Erstellt ein Dictionary von zusammengeführten DataFrames
    # Die Schlüssel des Ausgabe-Dictionarys kommen aus phys_files,
    # die Werte kommen aus der Zusammenführung von coords_df und phys_dict[k].
    return {
        phys_files[i]: pd.merge(coords_df, phys_dict[k], on="Index", how="inner")
        for i, k in enumerate(phys_keys)
    }