import scipy.integrate as spi
import numpy as np
import pandas as pd
import math  # Notwendig für math.exp()

# --- 1. Definitionen ---

# A) Ihre Liste der Parameter-SETS (Original-Daten, INKLUSIVE Durchschnitt)
parameter_sets = [
    # Kategorie: konzentriert (Block 1)
    {'id': 'P01_M14', 'a': 0.9439990, 'b': 1.4871490, 'c': -0.0029410, 'rmse': 0.0241770,
     'kategorie': 'konzentriert'},
    {'id': 'P01_M15', 'a': 0.9891860, 'b': 0.9996130, 'c': 0.0008390, 'rmse': 0.0179230,
     'kategorie': 'konzentriert'},
    {'id': 'P03_M14', 'a': 0.9637520, 'b': 1.2074020, 'c': -0.0015330, 'rmse': 0.0069810,
     'kategorie': 'konzentriert'},
    {'id': 'P09_M13', 'a': 0.9664310, 'b': 1.2514270, 'c': -0.0016400, 'rmse': 0.0071790,
     'kategorie': 'konzentriert'},
    {'id': 'P09_M23', 'a': 0.9656260, 'b': 1.2491210, 'c': -0.0015170, 'rmse': 0.0059930,
     'kategorie': 'konzentriert'},
    # {'id': 'SIMPLE_GABI (k)', 'a': 0.9884340, 'b': 1.4142030, 'c': -0.0008300, 'rmse': 0.0220140,
    #  'kategorie': 'konzentriert'},
    {'id': 'Durchschnitt (k)', 'a': 0.9695713, 'b': 1.2681525, 'c': -0.0012703, 'rmse': 0.0140445,
     'kategorie': 'konzentriert'},  # <-- WIRD IGNORIERT

    # Kategorie: verteilt (Block 2)
    {'id': 'P09_M15', 'a': 0.8212700, 'b': 1.7781390, 'c': -0.0027720, 'rmse': 0.0253260, 'kategorie': 'verteilt'},
    {'id': 'P02_M23', 'a': 0.8073530, 'b': 1.0988860, 'c': -0.0081350, 'rmse': 0.0279870, 'kategorie': 'verteilt'},
    {'id': 'P09_M24', 'a': 0.8529650, 'b': 1.2509040, 'c': -0.0041950, 'rmse': 0.0243490, 'kategorie': 'verteilt'},
    # {'id': 'SIMPLE_GABI (v)', 'a': 0.6939150, 'b': 1.7472510, 'c': -0.0130610, 'rmse': 0.0424610,
    #  'kategorie': 'verteilt'},
    {'id': 'Durchschnitt (v)', 'a': 0.7938758, 'b': 1.4687950, 'c': -0.0070408, 'rmse': 0.0300308,
     'kategorie': 'verteilt'},  # <-- WIRD IGNORIERT

    # Kategorie: außreiser (Block 3)
    {'id': 'P06_M25', 'a': 1.0000000, 'b': 0.9892470, 'c': 0.0222220, 'rmse': 0.0472840, 'kategorie': 'außreiser'},
]


# B) Ihre EINE Funktion
def meine_funktion(x, params):
    a_val = params['a']
    b_val = params['b']
    c_val = params['c']
    return a_val * math.exp(-b_val * x) + c_val * x + (1 - a_val)


# C) Ihre Integrationsgrenzen
# *** HIER IST DIE ÄNDERUNG ***
a_grenze = 0.0
b_grenze = 20.0  # Geändert von 1.0 auf 20.0

# --- 2. Integration und Datensammlung ---
print(f"Starte Integration von '{meine_funktion.__name__}' im Intervall [{a_grenze}, {b_grenze}]...")

results_list = []
# Schleife: Geht durch jedes PARAMETER-SET
for current_params in parameter_sets:

    # Überspringe alle Zeilen, die "Durchschnitt" heißen
    if 'Durchschnitt' in current_params['id']:
        continue  # Nächste Iteration der Schleife starten

    # Integration durchführen (nur für Zeilen ohne "Durchschnitt")
    result, error = spi.quad(meine_funktion, a_grenze, b_grenze, args=(current_params,))

    data_row = {
        'ID': current_params['id'],
        'Kategorie': current_params['kategorie'],
        'a': current_params['a'],
        'b': current_params['b'],
        'c': current_params['c'],
        'RMSE': current_params['rmse'],
        'Integrierte_Flaeche': result
    }
    results_list.append(data_row)

print("Integration abgeschlossen. Erstelle Tabellen...\n")

# --- 3. DataFrame erstellen und Ergebnisse ausgeben ---
df = pd.DataFrame(results_list)
pd.options.display.float_format = '{:.6f}'.format

# --- 4. KATEGORIEN TRENNEN UND DURCHSCHNITTE BERECHNEN ---

# Filtern der Daten (enthält jetzt nur die echten Fälle)
df_konzentriert = df[df['Kategorie'] == 'konzentriert'].copy()
df_verteilt = df[df['Kategorie'] == 'verteilt'].copy()
df_ausreiser = df[df['Kategorie'] == 'außreiser'].copy()

# 1. Berechne die Mittelwerte aller numerischen Spalten
mean_data_k = df_konzentriert.mean(numeric_only=True).to_dict()
mean_data_v = df_verteilt.mean(numeric_only=True).to_dict()

# 2. Füge die Text-Informationen hinzu
mean_data_k.update({'ID': 'DURCHSCHNITT (berechnet)', 'Kategorie': 'konzentriert'})
mean_data_v.update({'ID': 'DURCHSCHNITT (berechnet)', 'Kategorie': 'verteilt'})

# 3. Erstelle die Durchschnitts-Zeilen als separate DataFrames
avg_row_k = pd.DataFrame([mean_data_k])
avg_row_v = pd.DataFrame([mean_data_v])

# 4. Füge die Durchschnitts-Zeilen an die gefilterten DataFrames an
df_konzentriert = pd.concat([df_konzentriert, avg_row_k], ignore_index=True)
df_verteilt = pd.concat([df_verteilt, avg_row_v], ignore_index=True)

# --- 5. Ausgabe der Tabellen ---
print("---")
print("#### Konzentriert\n")
print(df_konzentriert.to_markdown(index=False))
print("\n")

print("---")
print("#### Verteilt\n")
print(df_verteilt.to_markdown(index=False))
print("\n")

print("---")
print("#### Außreiser\n")
print(df_ausreiser.to_markdown(index=False))
print("\n")

import matplotlib.pyplot as plt
import numpy as np
import math

# --- 1. Definitionen aus Ihrem Skript ---

# B) Ihre EINE Funktion
def meine_funktion(x, params):
    a_val = params['a']
    b_val = params['b']
    c_val = params['c']
    return a_val * math.exp(-b_val * x) + c_val * x + (1 - a_val)

# C) Ihre Integrationsgrenzen
a_grenze = 0.0
b_grenze = 20.0

# D) Die spezifischen Parameter-Sets, die geplottet werden sollen
params_konzentriert = {
    'id': 'SIMPLE_GABI (k)',
    'a': 0.9884340,
    'b': 1.4142030,
    'c': -0.0008300,
    'kategorie': 'konzentriert'
}

params_verteilt = {
    'id': 'SIMPLE_GABI (v)',
    'a': 0.6939150,
    'b': 1.7472510,
    'c': -0.0130610,
    'kategorie': 'verteilt'
}

# --- 2. Daten für die Plots generieren ---

# Erzeuge einen x-Wertebereich von 0 bis 20
# 400 Punkte für eine glatte Kurve
x_values = np.linspace(a_grenze, b_grenze, 400)

# Berechne die y-Werte für jeden x-Wert unter Verwendung der jeweiligen Parameter
# Wir müssen 'math.exp' verwenden, daher ist eine List Comprehension nötig
y_values_k = [meine_funktion(x, params_konzentriert) for x in x_values]
y_values_v = [meine_funktion(x, params_verteilt) for x in x_values]

# --- 3. Plot 1: Konzentriert (SIMPLE_GABI (k)) ---
plt.figure(figsize=(10, 6))
# Zeichne die Linie der Funktion
plt.plot(x_values, y_values_k, label=f"Funktion f(x) - {params_konzentriert['id']}", color='blue')
# Fülle die Fläche unter der Kurve (dem "Integral")
plt.fill_between(x_values, y_values_k, color='blue', alpha=0.3, label="Visualisierte Fläche (Integral)")

plt.title("Flächenintegral: SIMPLE_GABI (konzentriert)")
plt.xlabel("Funktionswert f(x)") # Wie von Ihnen gewünscht
plt.ylabel("Lokal Normierter Wert der ESE (x)")
plt.xlim(a_grenze, b_grenze) # X-Achse von 0 bis 20
plt.ylim(bottom=0) # Y-Achse startet bei 0
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()

# Speichere den Plot als Datei (oder zeige ihn an)
plt.savefig("konzentriert_integral_plot.png")
print("Plot 'konzentriert_integral_plot.png' gespeichert.")
# plt.show() # Einkommentieren, um den Plot direkt anzuzeigen

# --- 4. Plot 2: Verteilt (SIMPLE_GABI (v)) ---
plt.figure(figsize=(10, 6))
# Zeichne die Linie der Funktion
plt.plot(x_values, y_values_v, label=f"Funktion f(x) - {params_verteilt['id']}", color='green')
# Fülle die Fläche unter der Kurve (dem "Integral")
plt.fill_between(x_values, y_values_v, color='green', alpha=0.3, label="Visualisierte Fläche (Integral)")

plt.title("Flächenintegral: SIMPLE_GABI (verteilt)")
plt.xlabel("Funktionswert f(x)") # Wie von Ihnen gewünscht
plt.ylabel("Lokal Normierter Wert der ESE (x)")
plt.xlim(a_grenze, b_grenze) # X-Achse von 0 bis 20
plt.ylim(bottom=0) # Y-Achse startet bei 0
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()

# Speichere den Plot als Datei (oder zeige ihn an)
plt.savefig("verteilt_integral_plot.png")
print("Plot 'verteilt_integral_plot.png' gespeichert.")
# plt.show() # Einkommentieren, um den Plot direkt anzuzeigen