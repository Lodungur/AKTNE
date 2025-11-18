import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error

from Funktions.fitting import fit_function

def zusammenführen(
        df_k_einfach,
        df_v_einfach,
        df_k_komplex,
        df_v_komplex,
        df_vergleich_komplex,
        labels=None,
        filename=None,
        output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K"
):
    """
    Führt fünf Datensätze zusammen, berechnet Mittelwerte und Standardabweichungen pro Bin,
    und erstellt eine Abbildung mit FÜNF SEPARATEN DIAGRAMMEN (Subplots).
    Die X-Achse verwendet den DURCHSCHNITTLICHEN RADIUS.
    """

    def mittelwert_pro_bin(df):
        if "Radial_Bin_Offset" not in df.columns:
            raise ValueError("Spalte 'Radial_Bin_Offset' fehlt im DataFrame.")

        df = df.copy()

        # Entfernt Zeilen ohne zugewiesenen Bin-Index
        df = df.dropna(subset=["Radial_Bin_Offset"])

        if df.empty:
            return pd.DataFrame(columns=['Radial_Bin_Offset', 'Normiert_Inside_mean',
                                         'Normiert_Inside_std', 'distance_to_highpoint',
                                         'count'])

        df["Radial_Bin_Offset"] = df["Radial_Bin_Offset"].astype(int)

        # Mittelwert- und Standardabweichungsberechnung
        grouped = df.groupby("Radial_Bin_Offset").agg({
            "Normiert_Inside": ["mean", "std"],
            "distance_to_highpoint": "mean"
        })

        grouped.columns = ['Normiert_Inside_mean', 'Normiert_Inside_std', 'distance_to_highpoint']
        grouped["count"] = df.groupby("Radial_Bin_Offset")["Normiert_Inside"].count()
        return grouped.reset_index()

    # Standard-Labels
    if labels is None:
        labels = ["K Einfach", "V Einfach", "K Komplex", "V Komplex", "Vergleich Komplex"]
    if len(labels) != 5:
        raise ValueError("Bitte genau 5 Labels übergeben.")

    # Mittelwerte berechnen
    k_einfach = mittelwert_pro_bin(df_k_einfach)
    v_einfach = mittelwert_pro_bin(df_v_einfach)
    k_komplex = mittelwert_pro_bin(df_k_komplex)
    v_komplex = mittelwert_pro_bin(df_v_komplex)
    vergleich_komplex = mittelwert_pro_bin(df_vergleich_komplex)

    # Sammlung aller DataFrames und Labels für die Iteration
    dataframes_list = [k_einfach, v_einfach, k_komplex, v_komplex, vergleich_komplex]
    markers = ['o', 's', '^', 'D', 'v']

    # Gesamtzahlen berechnen
    total_counts = {
        labels[i]: df["count"].sum()
        for i, df in enumerate(dataframes_list)
    }

    # --- PLOT-ERSTELLUNG ALS SUBPLOTS (2 Zeilen, 3 Spalten) ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()  # Macht das 2D-Array zu einem 1D-Array zur einfachen Iteration

    # Setze einen gemeinsamen Titel für die gesamte Abbildung
    fig.suptitle("Radiale Abfallprofile des Normierten Wertes mit Fehlerbalken", fontsize=16)

    for i, df in enumerate(dataframes_list):
        ax = axes[i]  # Wähle den aktuellen Subplot
        label = labels[i]
        n_count = total_counts[label]

        if not df.empty:
            # Erstellt das Streudiagramm mit Fehlerbalken
            ax.errorbar(
                df["distance_to_highpoint"],
                df["Normiert_Inside_mean"],
                yerr=df["Normiert_Inside_std"],
                fmt=markers[i],
                capsize=4,
                label=f"n={n_count}"  # Label in der Legende ist nur noch die Anzahl
            )
        else:
            ax.text(0.5, 0.5, "Keine Daten", transform=ax.transAxes, ha='center')

        # Beschriftungen für jeden Subplot
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Durchschnittlicher Radius $r$ in mm")
        ax.set_ylabel("Durchschnittlicher Normierter Wert $\pm$ std")
        ax.legend(loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.6)

    # Das letzte, ungenutzte Subplot-Feld entfernen/ausblenden (axes[5])
    if len(dataframes_list) < len(axes):
        fig.delaxes(axes[len(dataframes_list)])

    # Platzierung der Subplots anpassen
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # rect passt den Platz für suptitle an

    # Keine Gesamtzahl unten rechts mehr, da n pro Subplot angezeigt wird

    # Speichern, falls gewünscht
    if output_folder and filename:
        os.makedirs(output_folder, exist_ok=True)
        save_path = os.path.join(output_folder, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot gespeichert unter: {save_path}")

    plt.show()

    return k_einfach, v_einfach, k_komplex, v_komplex, vergleich_komplex



def zusammenführen_sequenziell_mean_minmax(
        df_k_einfach,
        df_v_einfach,
        df_k_komplex,
        df_v_komplex,
        df_vergleich_komplex,
        labels=None,
        filename=None,
        output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K"
):
    """
    ANGEPASSTE FUNKTION:
    1. Führt Binning (Mean, Min, Max) für 5 Datensätze durch.
    2. Plottet 5 separate Grafiken (Datenpunkte + Fehlerbalken).
    3. Führt auf jedem Datensatz einen Fit mit f(r) durch.
    4. Plottet die Fit-Kurve in die jeweilige Grafik.
    5. Schreibt Fit-Parameter (a, b, c) und RMSE in die Grafik.
    6. Speichert eine CSV-Datei mit den Fit-Parametern aller 5 Modelle.
    7. Gibt die 5 gebinnten DataFrames zurück (wie zuvor).
    """

    # --- Angepasste mittelwert_pro_bin Funktion (Mean, Min, Max) ---
    # (Diese innere Funktion ist perfekt und bleibt unverändert)
    def mittelwert_pro_bin_minmax(df):
        if "Radial_Bin_Offset" not in df.columns:
            raise ValueError("Spalte 'Radial_Bin_Offset' fehlt im DataFrame.")

        df = df.copy()
        df = df.dropna(subset=["Radial_Bin_Offset"])

        if df.empty:
            return pd.DataFrame(columns=['Radial_Bin_Offset', 'Normiert_Inside_mean',
                                         'Normiert_Inside_min', 'Normiert_Inside_max',
                                         'distance_to_highpoint', 'count'])

        df["Radial_Bin_Offset"] = df["Radial_Bin_Offset"].astype(int)

        grouped = df.groupby("Radial_Bin_Offset").agg({
            "Normiert_Inside": ["mean", "min", "max"],
            "distance_to_highpoint": "mean"
        })

        grouped.columns = ['Normiert_Inside_mean', 'Normiert_Inside_min',
                           'Normiert_Inside_max', 'distance_to_highpoint']
        grouped["count"] = df.groupby("Radial_Bin_Offset")["Normiert_Inside"].count()
        return grouped.reset_index()

    # --- Datenaufbereitung ---
    if labels is None:
        labels = ["K Einfach", "V Einfach", "K Komplex", "V Komplex", "Vergleich Komplex"]
    if len(labels) != 5:
        raise ValueError("Bitte genau 5 Labels übergeben.")

    k_einfach = mittelwert_pro_bin_minmax(df_k_einfach)
    v_einfach = mittelwert_pro_bin_minmax(df_v_einfach)
    k_komplex = mittelwert_pro_bin_minmax(df_k_komplex)
    v_komplex = mittelwert_pro_bin_minmax(df_v_komplex)
    vergleich_komplex = mittelwert_pro_bin_minmax(df_vergleich_komplex)

    dataframes_list = [k_einfach, v_einfach, k_komplex, v_komplex, vergleich_komplex]
    markers = ['o', 's', '^', 'D', 'v']

    # --- NEU: Liste zum Sammeln der Fit-Ergebnisse ---
    fit_results_list = []

    total_counts = {
        labels[i]: df["count"].sum()
        for i, df in enumerate(dataframes_list)
    }

    # --- PLOT-ERSTELLUNG ALS SEQUENZIELLE FENSTER ---

    for i, df in enumerate(dataframes_list):

        fig, ax = plt.subplots(figsize=(8, 6))
        label = labels[i]
        n_count = total_counts[label]

        # Text-String für Fit-Ergebnisse (wird später gefüllt)
        fit_text = "Fit fehlgeschlagen"

        if not df.empty:
            # 1. DATENPUNKTE PLOTTEN (Ihr bestehender Code)
            y_values = df["Normiert_Inside_mean"]
            x_values = df["distance_to_highpoint"]  # <-- NEU: extrahiert für Fit

            error_below = y_values - df["Normiert_Inside_min"]
            error_above = df["Normiert_Inside_max"] - y_values
            asymmetric_error = [error_below, error_above]

            ax.errorbar(
                x_values,
                y_values,
                yerr=asymmetric_error,
                fmt=markers[i],
                capsize=4,
                label=f"Daten (n={n_count})",  # <-- ANGEPASST: Label
                alpha=0.7,
                linestyle='None'  # Wichtig: keine Linie zwischen Datenpunkten
            )

            # --- 2. FIT DURCHFÜHREN (NEUER TEIL) ---
            try:
                # Sicherstellen, dass genügend Daten für den Fit vorhanden sind
                if len(df) < 3:
                    raise RuntimeError("Zu wenige Datenpunkte für den Fit.")

                # Startparameter und Grenzen für den Fit
                # [a, b, c]
                p0 = [0.5, 0.1, 0]  # Startschätzung
                bounds = ([0, 1e-3, -0.5], [1, 50, 0.5])  # (Min), (Max)

                # Führe den Fit durch
                popt, pcov = curve_fit(
                    fit_function,
                    x_values,
                    y_values,
                    p0=p0,
                    bounds=bounds,
                    # sigma=... (könnte man mit einbeziehen, hier weggelassen)
                )

                # Entpacke die optimalen Parameter
                a_opt, b_opt, c_opt = popt

                # Berechne RMSE
                y_pred = fit_function(x_values, *popt)
                rmse = np.sqrt(mean_squared_error(y_values, y_pred))

                # --- 3. FIT-KURVE PLOTTEN (NEUER TEIL) ---
                # Erzeuge glatte X-Werte für eine schöne Kurve
                r_fit_line = np.linspace(0, x_values.max(), 100)
                y_fit_line = fit_function(r_fit_line, *popt)

                ax.plot(
                    r_fit_line,
                    y_fit_line,
                    'r--',  # Rote, gestrichelte Linie
                    label=f'Fit-Funktion f(r)'  # <-- ANGEPASST: Label
                )

                # Text für die Parameter-Box
                fit_text = (
                    f"Fit-Parameter:\n"
                    f"$a = {a_opt:.4f}$\n"
                    f"$b = {b_opt:.4f}$\n"
                    f"$c = {c_opt:.4f}$\n"
                    f"------------------\n"
                    f"RMSE = {rmse:.5f}"
                )

                # Ergebnisse für die CSV-Datei sammeln
                fit_results_list.append({
                    "Modell": label,
                    "a": a_opt,
                    "b": b_opt,
                    "c": c_opt,
                    "RMSE": rmse,
                    "N_Bins": len(df)
                })

            except RuntimeError as e:
                print(f"Fit für '{label}' fehlgeschlagen: {e}")
                fit_text = "Fit fehlgeschlagen"
                fit_results_list.append({
                    "Modell": label,
                    "a": np.nan, "b": np.nan, "c": np.nan,
                    "RMSE": np.nan, "N_Bins": len(df)
                })

        else:
            ax.text(0.5, 0.5, "Keine Daten", transform=ax.transAxes, ha='center')
            fit_text = "Keine Daten"
            fit_results_list.append({
                "Modell": label,
                "a": np.nan, "b": np.nan, "c": np.nan,
                "RMSE": np.nan, "N_Bins": 0
            })

        # --- 4. FINALES PLOTTING (ANGEPASST) ---

        # Füge die Textbox mit den Fit-Ergebnissen hinzu
        ax.text(
            0.95, 0.70, fit_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        )

        ax.set_title(f"Radiales Abfallprofil & Fit: {label}", fontsize=14)  # <-- ANGEPASST
        ax.set_xlabel("Durchschnittlicher Radius $r$ in mm")
        ax.set_ylabel("Mittlerer Normierter Wert (Fehlerbalken = Min/Max)")
        ax.legend(loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_ylim(-0.05, 1.05)

        plt.tight_layout()

        if output_folder and filename:
            os.makedirs(output_folder, exist_ok=True)
            base, ext = os.path.splitext(filename)
            safe_label = label.replace(" ", "_")
            plot_filename = f"{base}_{safe_label}{ext}"
            save_path = os.path.join(output_folder, plot_filename)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Plot gespeichert unter: {save_path}")

        plt.show()

    # --- 5. ERGEBNIS-DATAFRAME SPEICHERN (NEU) ---
    df_fit_summary = pd.DataFrame(fit_results_list)

    if output_folder and filename:
        base, ext = os.path.splitext(filename)
        csv_filename = f"{base}_FIT_ERGEBNISSE.csv"
        csv_path = os.path.join(output_folder, csv_filename)
        df_fit_summary.to_csv(csv_path, index=False, sep=';')
        print(f"Fit-Ergebnisse gespeichert unter: {csv_path}")

    print("\n--- Zusammenfassung der Fit-Ergebnisse ---")
    print(df_fit_summary.to_string())

    # Die Rückgabewerte sind identisch zu vorher
    return k_einfach, v_einfach, k_komplex, v_komplex, vergleich_komplex

def plot_einzelnes_balkendiagramm(
        df_input,  # <-- NEU: Nur ein DataFrame
        label,  # <-- NEU: Ein Label für den Titel/Dateinamen
        filename=None,
        output_folder=r"C:\Users\larsk\OneDrive\Desktop\Bilder Referenz zu V und K"
):
    """
    NEUE FUNKTION:
    1. Führt Binning (Mean) für EINEN Datensatz durch.
    2. Plottet EIN Balkendiagramm.
    3. Jeder Balken repräsentiert den 'Normiert_Inside_mean' pro 'Radial_Bin_Offset'.
    4. Speichert die Grafik, wenn 'filename' angegeben ist.
    5. Gibt den gebinnten DataFrame zurück.
    """

    # --- Angepasste mittelwert_pro_bin Funktion (Mean, Min, Max) ---
    # (Diese innere Funktion ist perfekt und bleibt unverändert,
    # da wir 'Normiert_Inside_mean' und 'Radial_Bin_Offset' benötigen)
    def mittelwert_pro_bin_minmax(df):
        if "Radial_Bin_Offset" not in df.columns:
            raise ValueError("Spalte 'Radial_Bin_Offset' fehlt im DataFrame.")

        df = df.copy()
        df = df.dropna(subset=["Radial_Bin_Offset"])

        if df.empty:
            return pd.DataFrame(columns=['Radial_Bin_Offset', 'Normiert_Inside_mean',
                                         'Normiert_Inside_min', 'Normiert_Inside_max',
                                         'distance_to_highpoint', 'count'])

        # Stelle sicher, dass Bins als Integer behandelt werden (wichtig für Plot)
        df["Radial_Bin_Offset"] = df["Radial_Bin_Offset"].astype(int)

        grouped = df.groupby("Radial_Bin_Offset").agg({
            "Normiert_Inside": ["mean", "min", "max"],
            "distance_to_highpoint": "mean"
        })

        grouped.columns = ['Normiert_Inside_mean', 'Normiert_Inside_min',
                           'Normiert_Inside_max', 'distance_to_highpoint']
        grouped["count"] = df.groupby("Radial_Bin_Offset")["Normiert_Inside"].count()
        return grouped.reset_index()

    # --- Datenaufbereitung (nur für einen DF) ---
    print(f"\n--- Starte Plot: {label} ---")
    df_binned = mittelwert_pro_bin_minmax(df_input)

    # --- PLOT-ERSTELLUNG ---
    fig, ax = plt.subplots(figsize=(8, 6))

    if not df_binned.empty:
        n_count = df_binned["count"].sum()

        # 1. DATENPUNKTE PLOTTEN (ALS BALKENDIAGRAMM)
        x_values = df_binned["Radial_Bin_Offset"]
        y_values = df_binned["Normiert_Inside_mean"]

        ax.bar(
            x_values,
            y_values,
            label=f"Daten (n={n_count})",
            alpha=0.8,
            color='C0',  # Standardfarbe Blau
            width=0.8
        )

        # Setze X-Achsen-Ticks, um jeden Bin-Wert anzuzeigen
        ax.set_xticks(x_values)

    else:
        ax.text(0.5, 0.5, "Keine Daten", transform=ax.transAxes, ha='center')
        n_count = 0

    # --- FINALES PLOTTING ---
    ax.set_title(f"Radiales Profil (Balken): {label}", fontsize=14)
    ax.set_xlabel("Radialer Bin (Radial_Bin_Offset)")
    ax.set_ylabel("Mittlerer Normierter Wert (Mean)")
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.6, axis='y')  # Nur Y-Gitterlinien
    ax.set_ylim(-0.05, 1.05)

    if not df_binned.empty:
        ax.set_xlim(df_binned["Radial_Bin_Offset"].min() - 0.5, df_binned["Radial_Bin_Offset"].max() + 0.5)

    plt.tight_layout()

    # --- Speichern des Plots ---
    if output_folder and filename:
        os.makedirs(output_folder, exist_ok=True)
        base, ext = os.path.splitext(filename)
        # Ersetze Leerzeichen im Label für einen sicheren Dateinamen
        safe_label = label.replace(" ", "_")
        plot_filename = f"{base}_{safe_label}{ext}"
        save_path = os.path.join(output_folder, plot_filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Balkendiagramm gespeichert unter: {save_path}")

    plt.show()

    # Gib den einzelnen gebinnten DataFrame zurück
    return df_binned

def plot_3d_normiert(df1,  # DF NUR für Farbe (color_col)
                     df2,  # DF für Achsen (x,y,z) & Filter
                     x_col='x',
                     y_col='y',
                     z_col='Wert',
                     title='3D Scatter mit Farbverlauf (Plotly)',
                     colorscale='Viridis',
                     point_size=5,
                     color_col=None,  # Spalte (aus df1) für kategoriale Färbung
                     dichte_col="Dichte",  # Spalte (aus df2) für Dichte-Filter
                     dichte_grenze=0.011,
                     wert_col=None,  # Spalte (aus df2) für Wert-Filter
                     wert_percent_threshold=None,
                     nan_color_label="Unbekannt"):  # Label für NaN-Werte
    """
    Öffnet einen interaktiven, stabilen 3D-Scatter-Plot
    in einem neuen Browser-Fenster (via fig.show()).

    Nimmt zwei DFs:
    - df1: Wird NUR verwendet, wenn 'color_col' gesetzt ist.
           Muss die 'color_col' (z.B. 'Radial_Bin_Offset') enthalten.
    - df2: Enthält die Plot-Achsen (x_col, y_col, z_col) UND
           die Filter-Spalten (dichte_col, wert_col).

    Beide DFs MÜSSEN den gleichen Index haben, über den sie verbunden werden.

    Punkte mit NaN in 'color_col' werden der Kategorie 'nan_color_label'
    (default: "Unbekannt") zugeordnet und als eigene Farbe dargestellt.

    NEUE FILTER-REIHENFOLGE:
    1. Prozent-Filter (wert_col)
    2. Dichte-Filter (dichte_col)
    """

    # --- Daten-Vorbereitung (Kopie erstellen) ---
    print(f"\n--- Starte Plot: '{title}' ---")

    # --- Spalten-Prüfung & Daten-Vorbereitung ---

    # 1. Prüfe df2 (wird immer gebraucht)
    required_in_df2 = {x_col, y_col, z_col}

    if dichte_col is not None:
        required_in_df2.add(dichte_col)
    if wert_col is not None:
        required_in_df2.add(wert_col)

    required_in_df2_list = list(required_in_df2)

    missing_in_df2 = [col for col in required_in_df2_list if col not in df2.columns]
    if missing_in_df2:
        print(f"⚠️ Spalten ({missing_in_df2}) nicht in df2 (Achsen/Filter-DataFrame) gefunden. Abbruch.")
        return None, None

    df_plot = df2[required_in_df2_list].copy()

    # 2. Wenn color_col genutzt wird, prüfe df1 und merge es hinzu
    plot_cols = [x_col, y_col, z_col]

    if color_col is not None:
        if color_col not in df1.columns:
            print(f"⚠️ Farb-Spalte '{color_col}' nicht in df1 (Farb-DataFrame) gefunden. Abbruch.")
            return None, None

        try:
            print(
                f"Versuche, Farb-Spalte '{color_col}' aus df1 (Größe: {len(df1)}) zu df2-Daten (Größe: {len(df_plot)}) via Index hinzuzufügen...")
            df_color = df1[[color_col]]
            df_plot = pd.merge(df_plot, df_color, left_index=True, right_index=True, how='inner')
            plot_cols.append(color_col)
            print(f"Merge erfolgreich.")
        except Exception as e:
            print(f"Fehler beim Zusammenführen von df1 und df2 (Index-Merge): {e}")
            return None, None
    else:
        print("ℹ️ Kein color_col angegeben. Verwende nur df2 (Achsen/Filter-Daten).")

    print(f"Ursprüngliche Punktanzahl (nach Merge/Auswahl): {len(df_plot)}")

    # --- NEUE REIHENFOLGE: 1. Optionaler Prozent-Filter ---
    if wert_col is not None and wert_percent_threshold is not None:
        if wert_col not in df_plot.columns:
            print(f"⚠️ Wert-Spalte '{wert_col}' nicht im DataFrame. Prozent-Filter wird ignoriert.")
        else:
            numeric_wert_col = pd.to_numeric(df_plot[wert_col], errors='coerce')
            max_wert = numeric_wert_col.max()

            if pd.isna(max_wert):
                print(
                    f"⚠️ Konnte Max-Wert für '{wert_col}' nicht bestimmen (evtl. nur NaNs). Prozent-Filter wird ignoriert.")
            else:
                cutoff_wert = max_wert * float(wert_percent_threshold)
                initial_count = len(df_plot)
                # Behalte alle Werte, die GRÖSSER/GLEICH dem Cutoff sind ("obere 90%")
                df_plot = df_plot[numeric_wert_col >= cutoff_wert]

                print(
                    f"ℹ️ Prozent-Filter angewendet ({wert_col} >= {wert_percent_threshold * 100}% von Max={max_wert:.2f}): "
                    f"Cutoff = {cutoff_wert:.2f}. "
                    f"{len(df_plot)} von {initial_count} Punkten verbleiben.")

    # --- NEUE REIHENFOLGE: 2. Optionaler Dichte-Filter ---
    if dichte_col is not None:
        if dichte_col not in df_plot.columns:
            print(f"⚠️ Dichte-Spalte '{dichte_col}' nicht im DataFrame. Dichte-Filter wird ignoriert.")
        elif df_plot.empty:
            print(
                f"ℹ️ DataFrame ist bereits leer (nach Prozent-Filter). Dichte-Filter ('{dichte_col}') wird übersprungen.")
        else:
            initial_count = len(df_plot)
            # KORREKTUR: Behalte Werte >= 0.01 (entferne < 0.01)
            df_plot = df_plot[pd.to_numeric(df_plot[dichte_col], errors='coerce') >= float(dichte_grenze)]
            print(f"ℹ️ Dichte-Filter angewendet (entferne {dichte_col} < {dichte_grenze}): "
                  f"{len(df_plot)} von {initial_count} Punkten verbleiben.")

    # --- Daten bereinigen (Inf, NaN) ---
    plot_cols_unique = list(dict.fromkeys(plot_cols))
    df_clean = df_plot[plot_cols_unique].copy()

    # 1. Inf durch NaN ersetzen
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)

    # 2. NaN aus den *Basis-Plot-Spalten* entfernen
    initial_count_clean = len(df_clean)
    df_clean = df_clean.dropna(subset=[x_col, y_col, z_col])

    if len(df_clean) < initial_count_clean:
        print(
            f"ℹ️ {initial_count_clean - len(df_clean)} Punkte wurden wegen NaN/Inf in Plot-Spalten ({[x_col, y_col, z_col]}) entfernt.")

    # 3. NaN-Handling für Farb-Spalte
    if color_col is not None:
        if df_clean[color_col].isnull().any():
            nan_count = df_clean[color_col].isnull().sum()
            # Fülle NaNs, um sie als "Unbekannt"-Kategorie anzuzeigen
            df_clean[color_col] = df_clean[color_col].fillna(nan_color_label)
            print(
                f"ℹ️ {nan_count} Punkte mit NaN in der Farb-Spalte '{color_col}' wurden der Kategorie '{nan_color_label}' zugeordnet.")

    if df_clean.empty:
        print(f"⚠️ Keine gültigen Daten für den Plot nach Bereinigung/Filterung.")
        return None, None

    print(f"✅ Plot wird mit {len(df_clean)} Punkten erstellt.")

    # --- Marker-Definition ---
    if color_col is not None:
        # --- Modus 1: Kategoriale Färbung ---
        print(f"ℹ️ Verwende kategoriale Färbung basierend auf Spalte: '{color_col}'")
        marker_dict = dict(
            size=point_size,
            color=df_clean[color_col],
            colorbar=dict(title=color_col),
            opacity=0.85
        )
    else:
        # --- Modus 2: Kontinuierliche Färbung (Original) ---
        print(f"ℹ️ Verwende kontinuierliche Färbung (colorscale) basierend auf Spalte: '{z_col}'")
        marker_dict = dict(
            size=point_size,
            color=df_clean[z_col],
            colorscale=colorscale,
            colorbar=dict(title=z_col),
            opacity=0.85
        )

    # --- 3D Scatter erstellen ---
    fig = go.Figure(data=[go.Scatter3d(
        x=df_clean[x_col],
        y=df_clean[y_col],
        z=df_clean[z_col],
        mode='markers',
        marker=marker_dict,
        # 'text' muss auch in String umgewandelt werden, nur für die Anzeige
        text=df_clean[color_col].astype(str) if color_col is not None else df_clean[z_col],
        hoverinfo='x+y+z+text'
    )])

    # --- Layout ---
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=x_col,
            yaxis_title=y_col,
            zaxis_title=z_col
        ),
        width=900,
        height=700,
        template="plotly_white"
    )

    # --- Plot im Browser-Fenster anzeigen ---
    try:
        fig.show()
        print(f"Plot '{title}' wird im Browser geöffnet...")
    except Exception as e:
        print(f"Fehler beim Anzeigen des Plots: {e}")

    return df_clean, fig

def plot_3d_wert(df,
                 x_col='x',
                 y_col='y',
                 z_col='Wert',
                 title='3D Scatter Plot (Wert)',
                 colorscale='Viridis',  # '_r' kehrt die Skala um (groß=dunkel)
                 point_size=5):
    """
    Erstellt einen einfachen 3D-Scatter-Plot (x, y, z)
    mit einem kontinuierlichen Farbverlauf basierend auf der z-Achse.
    """

    # --- Daten-Vorbereitung (Kopie erstellen) ---
    df_plot = df.copy()
    print(f"\n--- Starte Plot: '{title}' ---")
    print(f"Ursprüngliche Punktanzahl: {len(df_plot)}")

    # --- Spalten für Plot auswählen ---
    plot_cols = [x_col, y_col, z_col]
    if not all(col in df_plot.columns for col in plot_cols):
        missing = [col for col in plot_cols if col not in df_plot.columns]
        print(f"⚠️ Benötigte Plot-Spalten ({missing}) nicht im DataFrame. Abbruch.")
        return None, None

    # --- Daten bereinigen (Inf, NaN) ---
    df_clean = df_plot[plot_cols].copy()
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna()

    if len(df_clean) < len(df_plot):
        print(f"ℹ️ {len(df_plot) - len(df_clean)} Punkte wurden wegen NaN/Inf in Plot-Spalten ({plot_cols}) entfernt.")

    if df_clean.empty:
        print(f"⚠️ Keine gültigen Daten für den Plot nach Bereinigung.")
        return None, None

    print(f"✅ Plot wird mit {len(df_clean)} Punkten erstellt.")

    # --- 3D Scatter erstellen ---
    fig = go.Figure(data=[go.Scatter3d(
        x=df_clean[x_col],
        y=df_clean[y_col],
        z=df_clean[z_col],
        mode='markers',
        marker=dict(
            size=point_size,
            color=df_clean[z_col],     # <-- Farbe basiert auf Z-Wert
            colorscale=colorscale,   # <-- Verwendet den Farbverlauf
            colorbar=dict(title=z_col),# <-- Beschriftung der Farbleiste
            opacity=0.85
        )
    )])

    # --- Layout ---
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=x_col,
            yaxis_title=y_col,
            zaxis_title=z_col
        ),
        width=900,
        height=700,
        template="plotly_white"
    )

    # --- Plot im Browser-Fenster anzeigen ---
    try:
        fig.show()
        print(f"Plot '{title}' wird im Browser geöffnet...")
    except Exception as e:
        print(f"Fehler beim Anzeigen des Plots: {e}")

    return df_clean, fig