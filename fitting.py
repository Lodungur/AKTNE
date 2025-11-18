from scipy.optimize import curve_fit, OptimizeWarning
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error


def fit_function(r, a, b, c):
    """Die in der Methodik definierte Fit-Funktion f(r)"""
    return a * np.exp(-b * r) + c * r + (1 - a)


# --- FUNKTION B (Die Fit/Export-Pipeline) ---
def multi_exp_decay_fit_plot_table_export(datasets_dict, output_folder, plot_filename_base):
    """
    Nimmt ein Dictionary mit gebinnten DataFrames entgegen.
    1. Führt für jedes einen Fit durch.
    2. Speichert EINE CSV-Tabelle mit allen Fit-Parametern.
    3. Speichert EINEN Plot, der alle Fit-Kurven vergleicht.
    4. Gibt die Ergebnis-Tabelle (DataFrame) zurück.
    """

    fit_results_list = []  # Hier sammeln wir die Ergebnisse (a, b, c, RMSE)

    # Erstelle die Figur für den VERGLEICHS-Plot
    fig, ax = plt.subplots(figsize=(10, 7))

    colors = plt.cm.get_cmap('tab10', len(datasets_dict))

    # --- NEU: Listen für Marker und Linienstile ---
    # (Sie können diese Listen nach Belieben erweitern)
    markers = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']
    linestyles = ['--', '-.', ':', (0, (5, 5)), (0, (3, 1, 1, 1)), (0, (1, 1))]

    # --- HAUPT-LOOP: Iteriere durch die 5 gebinnten Datensätze ---
    for i, (label, binned_data_df) in enumerate(datasets_dict.items()):

        # Standardwerte, falls Fit fehlschlägt
        a_opt, b_opt, c_opt, rmse = [np.nan] * 4

        # Wähle Marker und Linienstil (mit Modulo, falls mehr Daten als Stile vorhanden)
        current_marker = markers[i % len(markers)]
        current_linestyle = linestyles[i % len(linestyles)]
        current_color = colors(i)

        if not binned_data_df.empty and len(binned_data_df) >= 3:
            try:
                # Extrahiere die x- und y-Werte für den Fit
                r_values = binned_data_df['distance_to_highpoint']
                y_values = binned_data_df['Normiert_Inside_mean']

                # Startparameter und Grenzen
                p0 = [0.5, 0.1, 0]
                bounds = ([0, 1e-3, -0.5], [1, 50, 0.5])

                popt, pcov = curve_fit(fit_function, r_values, y_values, p0=p0, bounds=bounds)
                a_opt, b_opt, c_opt = popt

                # RMSE berechnen
                y_pred = fit_function(r_values, *popt)
                rmse = np.sqrt(mean_squared_error(y_values, y_pred))

                # --- Plot für die gefittete Kurve ---
                r_fit_line = np.linspace(0, 20, 200)  # Feste X-Achse (0-20mm)
                y_fit_line = fit_function(r_fit_line, *popt)

                ax.plot(
                    r_fit_line,
                    y_fit_line,
                    color=current_color,
                    linestyle=current_linestyle,  # <-- ANGEPASST
                    label=f"Fit: {label} (RMSE: {rmse:.4f})"
                )

                # Optional: Auch die Roh-Datenpunkte plotten
                ax.scatter(
                    r_values,
                    y_values,
                    color=current_color,
                    marker=current_marker,  # <-- ANGEPASST
                    alpha=0.6,
                    label=f"Daten: {label}",
                    s=50  # (Optional) Markergröße leicht erhöht
                )

            except RuntimeError as e:
                print(f"Fit für '{label}' fehlgeschlagen: {e}")

        # Ergebnisse für die CSV-Datei sammeln
        fit_results_list.append({
            "Modell": label,
            "a": a_opt,
            "b": b_opt,
            "c": c_opt,
            "RMSE": rmse,
            "N_Bins": len(binned_data_df)
        })

    # --- NACH DEM LOOP: FINALISIEREN ---

    # 1. Vergleichs-Plot fertigstellen und speichern
    ax.set_title("Vergleich der gefitteten Verlaufsprofilen", fontsize=16)
    ax.set_xlabel("Radius $r$ in mm")
    ax.set_ylabel("Normierte ESE")

    # Legende anpassen, damit sie nicht den Plot überdeckt
    # (bbox_to_anchor verschiebt die Legende leicht nach rechts)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0))

    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, 20)  # Feste X-Achse

    # Layout anpassen, um Platz für die externe Legende zu schaffen
    plt.tight_layout(rect=[0, 0, 0.85, 1])  # (rect=[left, bottom, right, top])

    os.makedirs(output_folder, exist_ok=True)
    plot_path = os.path.join(output_folder, f"{plot_filename_base}.png")
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Vergleichs-Plot gespeichert unter: {plot_path}")

    plt.show() #entfernt, da es in Skripten oft Probleme macht
    # (plt.savefig ist für den Export ausreichend)

    # 2. Ergebnistabelle erstellen und speichern
    df_fit_results = pd.DataFrame(fit_results_list)
    csv_path = os.path.join(output_folder, f"{plot_filename_base}_FIT_ERGEBNISSE.csv")
    df_fit_results.to_csv(csv_path, index=False, sep=';')
    print(f"Fit-Ergebnisse gespeichert unter: {csv_path}")

    # 3. Ergebnisse zurückgeben
    return df_fit_results
def compare_exponential_decay(dfs, x_col, y_col, labels=None, output_folder=None, filename=None):
    """
    Fitte mehrere DataFrames mit exponentiellem Abfall + Offset
    und plotte sie gemeinsam. Gibt Parameter + Funktion zurück.
    """
    def exp_decay(x, A, k, C):
        return A * np.exp(-k * x) + C

    results = {}
    plt.figure(figsize=(8, 6))

    for i, df in enumerate(dfs):
        x_data = df[x_col].values
        y_data = df[y_col].values

        # Startwerte schätzen
        A0 = y_data[0] - y_data[-1]
        C0 = y_data[-1]
        k0 = 0.1
        p0 = (A0, k0, C0)

        label = labels[i] if labels is not None else f"Datensatz {i+1}"

        try:
            popt, _ = curve_fit(exp_decay, x_data, y_data, p0=p0, maxfev=20000)
            A_fit, k_fit, C_fit = popt

            # Fit-Kurve berechnen
            x_fit = np.linspace(min(x_data), max(x_data), 500)
            y_fit = exp_decay(x_fit, *popt)

            plt.scatter(x_data, y_data, alpha=0.6, label=f"{label} Daten")
            plt.plot(x_fit, y_fit, linewidth=2, label=f"{label} Fit")

            # Funktion zurückgeben
            fit_function = lambda x, A=A_fit, k=k_fit, C=C_fit: exp_decay(np.array(x), A, k, C)

            results[label] = {
                "A": A_fit,
                "k": k_fit,
                "C": C_fit,
                "function": fit_function
            }

        except RuntimeError:
            print(f"⚠️ Fit fehlgeschlagen für {label}")
            results[label] = {"A": None, "k": None, "C": None, "function": None}

    print("f(x)=A⋅e^(−kx)+C")
    df_results = pd.DataFrame.from_dict(results, orient="index")
    print(df_results.drop(columns="function"))

    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.legend()
    plt.title("Vergleich von exponentiellen Fits")

    # Speichern falls gewünscht
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
        save_path = os.path.join(output_folder, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✅ Plot gespeichert unter: {save_path}")

    plt.show()

    return results


# def multi_exp_decay_fit_plot_table_export(
#         dfs,
#         labels,
#         x_col,  # Wird jetzt nur für die Daten-Extraktion verwendet
#         y_col,  # Wird jetzt nur für die Daten-Extraktion verwendet
#         export_path="fit_ergebnisse.csv",
#         output_folder=None,
#         filename=None
# ):
#     """
#     Führt exponentielle Fits f(x)=a*exp(-b*x)+c*x+(1-a) mit f(0)=1 durch.
#     Bewertet die Fitgüte über RMSE. Alle Punkte (inkl. Startwert) werden im Fit berücksichtigt.
#     Die Achsenbeschriftungen wurden präzisiert (Radius vs. Normierter Wert).
#     """
#
#     if len(dfs) != len(labels):
#         raise ValueError("Die Anzahl der DataFrames und Labels muss übereinstimmen.")
#
#     # --- Modellfunktion mit f(0)=1 fixiert ---
#     def exp_decay_fixed(x, a, b, c):
#         return a * np.exp(-b * x) + c * x + (1 - a)
#
#     results = []
#     fig, ax = plt.subplots(figsize=(11, 8))
#     warnings.simplefilter("ignore", OptimizeWarning)
#
#     for df, label in zip(dfs, labels):
#         df = df.dropna(subset=[x_col, y_col])
#         x_all, y_all = df[x_col].values, df[y_col].values
#
#         if len(x_all) < 4:
#             print(f"⚠️ Zu wenige Datenpunkte für {label}, übersprungen.")
#             continue
#
#         # --- Fit über alle Punkte (inkl. Startwert) ---
#         x = x_all
#         y = y_all
#
#         # --- Startschätzung ---
#         a0 = 1.0
#         b0 = 0.3
#         c0 = -0.05
#         initial_guess = [a0, b0, c0]
#
#         try:
#             params, _ = curve_fit(
#                 exp_decay_fixed,
#                 x,
#                 y,
#                 p0=initial_guess,
#                 bounds=([0, 0, -np.inf],
#                         [np.inf, np.inf, np.inf]),
#                 maxfev=20000
#             )
#         except Exception as e:
#             print(f"Fit für {label} fehlgeschlagen: {e}")
#             continue
#
#         a, b, c = params
#
#         # --- Fit & Bewertung ---
#         y_fit = exp_decay_fixed(x, a, b, c)
#         rmse = np.sqrt(mean_squared_error(y, y_fit))
#
#         results.append({
#             "Datensatz": label,
#             "a": a, "b": b, "c": c, "RMSE": rmse
#         })
#
#         print(f"--- Fit-Ergebnis für {label} ---")
#         print(f"Konstante a: {a:.5f}")
#         print(f"Konstante b: {b:.5f}")
#         print(f"Konstante c: {c:.5f}")
#         print(f"RMSE:        {rmse:.5f}\n")
#         # --- Plot ---
#         ax.scatter(x_all, y_all, s=20, alpha=0.6, label=f"{label} Daten")
#         x_smooth = np.linspace(np.min(x_all), np.max(x_all), 400)
#         ax.plot(
#             x_smooth,
#             exp_decay_fixed(x_smooth, a, b, c),
#             linewidth=2,
#             label=f"{label} Fit (RMSE={rmse:.4f})"
#         )
#
#     # --- Plot-Titel ---
#     if results:
#         avg_rmse = np.mean([r["RMSE"] for r in results])
#         ax.set_title(f"Radiales Abfallprofil mit Fitfunktion (Ø RMSE = {avg_rmse:.4f})", pad=15)
#     else:
#         ax.set_title("Exponentielle Fits mit f(0)=1", pad=15)
#
#     # ACHSENBESCHRIFTUNG WURDE HIER ANGEPASST
#     ax.set_xlabel("Durchschnittlicher Radius $r$ in mm")
#     ax.set_ylabel("Durchschnittlicher Normierter Wert")
#
#     if ax.get_legend_handles_labels()[0]:
#         ax.legend()
#     ax.grid(True)
#
#     # --- Tabelle unterhalb des Plots ---
#     if results:
#         df_results = pd.DataFrame(results).round(5)
#         table_data = [df_results.columns.to_list()] + df_results.values.tolist()
#         table = plt.table(
#             cellText=table_data,
#             loc='bottom',
#             cellLoc='center',
#             colLoc='center',
#             bbox=[0.0, -0.55, 1.0, 0.35]
#         )
#         table.auto_set_font_size(False)
#         table.set_fontsize(9)
#         plt.subplots_adjust(bottom=0.45)
#
#     plt.tight_layout()
#
#     # Speichern falls gewünscht
#     if output_folder:
#         os.makedirs(output_folder, exist_ok=True)
#         save_path = os.path.join(output_folder, filename)
#         plt.savefig(save_path, dpi=300, bbox_inches="tight")
#         print(f"✅ Plot gespeichert unter: {save_path}")
#
#     plt.show()
#
#     # --- Export ---
#     if results:
#         df_results = pd.DataFrame(results).round(6)
#         df_results = df_results.map(
#             lambda x: str(x).replace('.', ',') if isinstance(x, (float, np.floating)) else x
#         )
#         export_path = os.path.abspath(export_path)
#         df_results.to_csv(export_path, index=False, sep=";", encoding="utf-8-sig")
#         print(f"✅ Ergebnisse exportiert: {export_path}")
#         return df_results
#     else:
#         print("⚠️ Keine Ergebnisse zum Exportieren.")
#         return pd.DataFrame(columns=["Datensatz", "a", "b", "c", "RMSE"])