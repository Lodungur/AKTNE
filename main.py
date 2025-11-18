from Modelle.Komplexes_Modell import komplexes_modell
from Modelle.Einfaches_Modell import einfaches_modell
from Funktions.Zusammenführen import zusammenführen, zusammenführen_sequenziell_mean_minmax, plot_3d_normiert,plot_einzelnes_balkendiagramm,plot_3d_wert
from Funktions.fitting import compare_exponential_decay, multi_exp_decay_fit_plot_table_export
import scipy.integrate as spi


if __name__ == "__main__":

    # --- ZENTRALE MASTER-PFADLISTE (Katalog aller verfuegbarer Modelle) ---
    MODEL_CATALOG = {
        # Simple Modelle (Basis)
        "SIMPLE_GABELUNG_K": {"COORDS": r"\Referenz_modell_Gabelung\Konzentriert\Dummy_Displacement",
                              "PHYS": r"\Referenz_modell_Gabelung\Konzentriert"},
        "SIMPLE_GABELUNG_V": {"COORDS": r"\Referenz_modell_Gabelung\Verteilt\Dummy_Displacement",
                              "PHYS": r"\Referenz_modell_Gabelung\Verteilt"},

        # Komplexe Modelle (P0x_Mxx-IDs)
        "P01_M15": {"COORDS": r"\22.08_Inverter\Konzentriert_Inverter_P01_M15\Displacement_Dummy",
                    "PHYS": r"\22.08_Inverter\Konzentriert_Inverter_P01_M15"},
        "P02_M23": {"COORDS": r"\22.08_Inverter\Verteilt_Inverter_P02_M23\Dicplacement_Dummy",
                    "PHYS": r"\22.08_Inverter\Verteilt_Inverter_P02_M23"},
        "P01_M14": {"COORDS": r"\11.09\Inverter_P01_M14\Displacement_Offset", "PHYS": r"\11.09\Inverter_P01_M14"},
        "P03_M14": {"COORDS": r"\11.09\Inverter_P03_M14\Displacement_Offset", "PHYS": r"\11.09\Inverter_P03_M14"},
        "P06_M25": {"COORDS": r"\11.09\Inverter_P06_M25\Displacement_Offset", "PHYS": r"\11.09\Inverter_P06_M25"},
        "P09_M15": {"COORDS": r"\Inverter_P09_30.09\P09_M15\Displacement_Dummy",
                    "PHYS": r"\Inverter_P09_30.09\P09_M15"},
        "P09_M13": {"COORDS": r"\Inverter_P09_30.09\P09_M13\Displacement_Dummy",
                    "PHYS": r"\Inverter_P09_30.09\P09_M13"},
        "P09_M24": {"COORDS": r"\Inverter_P09_30.09\P09_M24\Displacement_Dummy",
                    "PHYS": r"\Inverter_P09_30.09\P09_M24"},
        "P09_M23": {"COORDS": r"\Inverter_P09_30.09\P09_M23\Displacement_Dummy",
                    "PHYS": r"\Inverter_P09_30.09\P09_M23"},

        # --- NEU: TO_FFxxx Modelle ---
        "TO_FF142": {
            "COORDS": r"\11.09\To_FF142\Offset",
            "PHYS": r"\11.09\To_FF142"
        },
        "TO_FF122": {
            "COORDS": r"\11.09\TO_FF122\Displacement_Offset",
            "PHYS": r"\11.09\TO_FF122"
        },
        # -----------------------------
    }

    # --- ZENTRALE KONFIGURATION: MODELLAUSWAHL (Beispiel mit TO_FF142) ---
    MODUS_ZUSAMMENSTELLUNG = {
        "SIMPLE_K_SLOT": "SIMPLE_GABELUNG_K",
        "SIMPLE_V_SLOT": "SIMPLE_GABELUNG_V",
        "COMPLEX_1_SLOT": "P02_M23",
        "COMPLEX_2_SLOT": "P01_M15",
        "COMPLEX_3_SLOT": "P03_M14",
    }
    # ---------------------------------------------

    BASIS_PFAD = r"C:\Users\larsk\OneDrive\Desktop"
    OUTPUT_FOLDER = r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K"
    GELADENES_MODELL = 'Element_Strain_Energy.csv'
    RADIUS_MM = 20
    N_BINS = 20
    SCHWELLWERT = 0.2

    # --- AUTOMATISCHE PFADZUWEISUNG ---
    PFADE = {}
    for slot, model_key in MODUS_ZUSAMMENSTELLUNG.items():
        if model_key not in MODEL_CATALOG:
            raise ValueError(f"Modell '{model_key}' fuer Slot '{slot}' nicht im MODEL_CATALOG gefunden.")
        pfad_info = MODEL_CATALOG[model_key]
        PFADE[f"{slot}_COORDS"] = pfad_info["COORDS"]
        PFADE[f"{slot}_PHYS"] = pfad_info["PHYS"]

    # Zuweisung der 5 MODELLE-PFADE
    k_simple_coords = BASIS_PFAD + PFADE["SIMPLE_K_SLOT_COORDS"]
    v_simple_coords = BASIS_PFAD + PFADE["SIMPLE_V_SLOT_COORDS"]
    k_simple_phys = BASIS_PFAD + PFADE["SIMPLE_K_SLOT_PHYS"]
    v_simple_phys = BASIS_PFAD + PFADE["SIMPLE_V_SLOT_PHYS"]

    complex_1_coords = BASIS_PFAD + PFADE["COMPLEX_1_SLOT_COORDS"]
    complex_1_phys = BASIS_PFAD + PFADE["COMPLEX_1_SLOT_PHYS"]
    complex_2_coords = BASIS_PFAD + PFADE["COMPLEX_2_SLOT_COORDS"]
    complex_2_phys = BASIS_PFAD + PFADE["COMPLEX_2_SLOT_PHYS"]
    complex_3_coords = BASIS_PFAD + PFADE["COMPLEX_3_SLOT_COORDS"]
    complex_3_phys = BASIS_PFAD + PFADE["COMPLEX_3_SLOT_PHYS"]

    # --- Dynamische Labels und Dateinamen definieren ---
    analysis_labels = [
        MODUS_ZUSAMMENSTELLUNG['SIMPLE_K_SLOT'],
        MODUS_ZUSAMMENSTELLUNG['SIMPLE_V_SLOT'],
        MODUS_ZUSAMMENSTELLUNG['COMPLEX_1_SLOT'],
        MODUS_ZUSAMMENSTELLUNG['COMPLEX_2_SLOT'],
        MODUS_ZUSAMMENSTELLUNG['COMPLEX_3_SLOT']
    ]
    complex_model_ids = [MODUS_ZUSAMMENSTELLUNG[s] for s in ['COMPLEX_1_SLOT', 'COMPLEX_2_SLOT', 'COMPLEX_3_SLOT']]
    output_filename_profil = f"Radiales_Profil_{'_'.join(complex_model_ids)}_{GELADENES_MODELL.split('.')[0]}.png"
    output_filename_fit = f"Fit_Ergebnisse_{'_'.join(complex_model_ids)}_{GELADENES_MODELL.split('.')[0]}.png"

    # --- MODELL-LADUNG & VORBEREITUNG ---

    # Rückgabe 1: KOMPLEXE MODELLE
    komplex_1, komplex_2, komplex_3, dichte_matched_konzentriert, dichte_matched_verteilt, dichte_matched_vergleich = komplexes_modell(
        complex_1_coords, complex_2_coords, complex_3_coords,
        complex_1_phys, complex_2_phys, complex_3_phys,
        GELADENES_MODELL, n_bins=N_BINS, radius=RADIUS_MM,
    )

    # Rückgabe 2: EINFACHE MODELLE
    einfach_konzentriert, einfach_verteilt,df_matched_konzentriert, df_matched_verteilt = einfaches_modell(
        k_simple_coords, v_simple_coords, complex_3_coords,  # complex_3_coords/phys als Vergleich
        k_simple_phys, v_simple_phys, complex_3_phys,
        GELADENES_MODELL, n_bins=N_BINS, radius=RADIUS_MM,
    )

    plot_3d_normiert(komplex_2, dichte_matched_verteilt, dichte_col="Dichte", wert_col="Wert", wert_percent_threshold=0,colorscale="Viridis_r")

    plot_3d_wert(einfach_konzentriert,colorscale="Viridis_r")
    plot_3d_wert(einfach_verteilt,colorscale="Viridis_r")

    plot_3d_normiert(
        einfach_verteilt,  # df1 (mit Radial_Bin_Offset)
        df_matched_verteilt,  # df2 (mit x, y, Wert, Dichte)

        x_col="x",
        y_col="y",
        z_col="Wert",

        color_col="Radial_Bin_Offset",
        nan_color_label="grey",

        dichte_col="Wert",
        wert_col="Wert",

        # --- FEHLENDE ARGUMENTE ---
        # Du musst die Grenzwerte für deine Filter angeben, sonst filtern sie nicht
        wert_percent_threshold=0,  # z.B. 10%
        dichte_grenze=0  # z.B. 0.01
    )

    plot_3d_normiert(komplex_1,dichte_matched_konzentriert,dichte_col="Dichte",wert_col="Wert",wert_percent_threshold=0,color_col="Radial_Bin_Offset",nan_color_label="grey")
    plot_3d_normiert(komplex_2,dichte_matched_verteilt,dichte_col="Dichte",wert_col="Wert",wert_percent_threshold=0,color_col="Radial_Bin_Offset",nan_color_label="grey")
    plot_3d_normiert(komplex_3,dichte_matched_vergleich,dichte_col="Dichte",wert_col="Wert",wert_percent_threshold=0,colorscale="Viridis_r")
    # --- 1. ZUSAMMENFÜHREN UND AGGREGIEREN (zusammenführen) ---
    plot_einzelnes_balkendiagramm(komplex_3,label=MODUS_ZUSAMMENSTELLUNG["COMPLEX_3_SLOT"],filename="Balkendiagramm_Export.png")
    print("Starte Schritt 1: Binning und Einzelplots...")
    k_simple_agg, v_simple_agg, complex_1_agg, complex_2_agg, complex_3_agg = zusammenführen_sequenziell_mean_minmax(
        einfach_konzentriert,  # K-Simple
        einfach_verteilt,  # V-Simple
        komplex_1,  # Complex 1
        komplex_2,  # Complex 2
        komplex_3,  # Complex 3
        labels=analysis_labels,
        filename=output_filename_profil,  # z.B. "Profil_Einzelplots"
        output_folder=OUTPUT_FOLDER
    )
    print("Schritt 1 abgeschlossen. 5 PNGs gespeichert.")
    # --- 2. FIT UND EXPORT (compare_exponential_decay & multi_exp_decay_fit_plot_table_export) ---
    print("\nStarte Schritt 2: Fitting und finaler Export...")

    # 1. Bündle die 5 Ergebnisse in einer Liste
    binned_data_list = [
        k_simple_agg,
        v_simple_agg,
        complex_1_agg,
        complex_2_agg,
        #complex_3_agg
    ]
    # 2. Erstelle das Dictionary (verwendet dieselben 'analysis_labels')
    datasets_to_fit = dict(zip(analysis_labels, binned_data_list))
    # DATEN FÜR FIT: Nur V-Simple und die drei Komplex-Modelle (4 DFs)
    dfs_for_fitting = [k_simple_agg,v_simple_agg, complex_1_agg, complex_2_agg, ]#complex_3_agg]

    # LABELS FÜR FIT: Nur die korrespondierenden 4 Labels
    fit_labels = [
        analysis_labels[0],  # SIMPLE_K_SLOT (K-Einfach)
        analysis_labels[1],  # SIMPLE_V_SLOT (V-Einfach)
        analysis_labels[2],  # COMPLEX_1_SLOT (K-Komplex)
        analysis_labels[3],  # COMPLEX_2_SLOT (V-Komplex)
        #analysis_labels[4],  # COMPLEX_3_SLOT (Vergleich)
    ]

    # --- Im Vorfeld des Aufrufs von compare_exponential_decay / multi_exp_decay_fit_plot_table_export ---

    # 1. Definieren Sie den PLOT-NAMEN (mit PNG-Endung)
    # Der Name wird auf Basis der IDs der komplexen Modelle generiert
    plot_filename = f"Vergleich_{'_'.join(complex_model_ids)}.png"
    csv_export_name = MODUS_ZUSAMMENSTELLUNG['COMPLEX_3_SLOT']  # ID des dritten Modells für den CSV-Namen

    # 2. Funktion 1: Vergleich des Exponential Decays (Speichert den Plot als PNG)
    results = compare_exponential_decay(
        dfs_for_fitting,
        x_col="Radial_Bin_Offset",
        y_col="Normiert_Inside_mean",
        labels=fit_labels,
        # HIER WIRD DER KORREKTE PNG-NAME ÜBERGEBEN
        filename=plot_filename,
        output_folder=OUTPUT_FOLDER
    )

    # 3. Funktion 2: Multi-Fit, Plot und Tabellen-Export (Speichert Plot als PNG und Tabelle als CSV)
    # Der Plot-Dateiname wird vom ersten Plot abgeleitet (z.B. "Fit_Vergleich_...png")
    df_final_results = multi_exp_decay_fit_plot_table_export(
        datasets_dict=datasets_to_fit,
        output_folder=OUTPUT_FOLDER,
        plot_filename_base="Fit_Vergleich_ALLE"  # Basisname für den EINEN Plot & die EINE CSV
    )

    # --- FERTIG ---
    print("\n✅ Analyse abgeschlossen. Finale Ergebnisse:")
    print(df_final_results.to_string())

