import pandas as pd
import os

def get_node_coordinates_numbered(folder_path):
    """
    Lädt alle CSV-Dateien im Ordner und extrahiert aus der 2. Spalte die x/y/z-Koordinaten.
    Gibt ein Dictionary zurück, das fortlaufend nummerierte DataFrames enthält:
        { 1: DataFrame, 2: DataFrame, ... }
    Zusätzlich: Liste mit Dateinamen zur Rückverfolgung.
    """
    result = {}
    filenames = []

    files = [f for f in os.listdir(folder_path) if f.lower().endswith('.csv')]
    files.sort()

    for i, filename in enumerate(files, start=1):
        fpath = os.path.join(folder_path, filename)
        try:
            df = pd.read_csv(fpath)
            # zweite Spalte splitten (Leerzeichen als Trenner) und in float umwandeln
            df[['x', 'y', 'z']] = df.iloc[:, 1].astype(str).str.split(expand=True).astype(float)
            # Index-Spalte hinzufügen (erste Spalte aus Originaldatei)
            df['Index'] = df.iloc[:, 0]
            # Ausgabedatenframe
            df_out = df[['Index', 'x', 'y']].copy()

            result[i] = df_out
            filenames.append(filename)

        except Exception as e:
            print(f"Fehler beim Verarbeiten von {filename}: {e}")

    # Ausgabe zur Zuordnung
    print("\nZuordnung Koordinaten-Dateien:")
    for i, name in enumerate(filenames, start=1):
        print(f"  df_coords{i} -> {name}")

    return result, filenames

def extract_physical_quantity_numbered(folder_path):
    """
    Extrahiert aus jeder CSV die 1. Spalte (Index) und 3. Spalte (physikalischer Wert).
    Gibt ein Dictionary mit nummerierten Schlüsseln zurück:
        { 1: DataFrame, 2: DataFrame, ... }
    Zusätzlich: Liste mit Dateinamen zur Rückverfolgung.
    """
    result = {}
    filenames = []

    #Einlesen aller Dateinamen in eine Liste
    files = [f for f in os.listdir(folder_path) if f.lower().endswith('.csv')]
    #Alphabetisch sortiert
    files.sort()


    for i, fname in enumerate(files, start=1):
        #bennen des Filepaths damit pd.read_csv die Datei findet im Ordner
        fpath = os.path.join(folder_path, fname)
        try:
            df = pd.read_csv(fpath)
            df_out = pd.DataFrame({
                'Index': df.iloc[:, 0],
                'Wert': df.iloc[:, 2]
            })
            result[i] = df_out
            filenames.append(fname)
        except Exception as e:
            print(f"Fehler bei Datei {fname}: {e}")

        # Ausgabe zur Zuordnung
    print("\nZuordnung Messdaten-Dateien:")
    for i, name in enumerate(filenames, start=1):
        print(f"  df{i} -> {name}")

    return result, filenames

