from Funktions.matching import match_with_one_coords_by_filenames

def vorbereitung_daten_flex(
        coords_dict_list,
        phys_dict_list,
        phys_files_list,
):
    """
    Führt die Datenzusammenführung iterativ für beliebig viele Datensatz-Tripel durch.

    Parameter:
    ----------
    coords_dict_list : list of dicts
        Liste der Koordinaten-Dictionaries (z.B. [coords_dict_konzentriert, ...]).
    phys_dict_list : list of dicts
        Liste der physikalischen Daten-Dictionaries (z.B. [phys_dict_konzentriert, ...]).
    phys_files_list : list of lists/tuples
        Liste der Listen von Dateinamen (z.B. [phys_files_konzentriert, ...]).

    Rückgabe:
    ---------
    tuple von DataFrames: Alle zusammengeführten DataFrames (df_matched_1, df_matched_2, ...)
    """

    if not (len(coords_dict_list) == len(phys_dict_list) == len(phys_files_list)):
        raise ValueError(
            "Die Längen der Listen (coords_dict_list, phys_dict_list, phys_files_list) müssen übereinstimmen.")

    matched_dfs = []

    # Iteration über die Datensatz-Tripel
    for i in range(len(coords_dict_list)):
        coords_dict = coords_dict_list[i]
        phys_dict = phys_dict_list[i]
        phys_files = phys_files_list[i]

        # Führt die Zusammenführung durch (Annahme: match_with_one_coords_by_filenames ist verfügbar)
        df_matched = match_with_one_coords_by_filenames(
            phys_dict,
            coords_dict,
            phys_files
        )
        matched_dfs.append(df_matched)

    # Gibt alle DataFrames als einzelnes Tuple zurück
    return tuple(matched_dfs)