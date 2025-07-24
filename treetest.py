import ROOT as R
from apd import AnalysisData

# ROOT vorbereiten
R.ROOT.EnableImplicitMT()

# Parameters (Anpassen falls nötig)
decay_type = "2"
track2 = "DDD"
tree_name = f"TupleOmegac2OmegaPiPiPi_{track2}/DecayTree"

# Dataset laden (nur Beispiel für Zerfall 2 – anpassen wenn nötig)
datasets = AnalysisData("charm", "hyperon_spectroscopy")
root_files = (

    datasets(name="data_omegapipipi_17_magdown_job") +
    datasets(name="data_omegapipipi_18_magdown_job") +

    datasets(name="data_omegapipipi_17_magup_job") +
    datasets(name="data_omegapipipi_18_magup_job")
)

print(f"Gesamtzahl an Dateien: {len(root_files)}")
valid_files = []

# Dateien prüfen
for i, file_path in enumerate(root_files):
    print(f"[{i+1}/{len(root_files)}] Prüfe Datei: {file_path}")
    try:
        f = R.TFile.Open(file_path)
        if not f or f.IsZombie():
            print("  ❌ Datei konnte nicht geöffnet werden.")
            continue

        tree = f.Get(tree_name)
        if tree:
            print("  ✅ Tree gefunden.")
            valid_files.append(file_path)
        else:
            print("  ❌ Tree fehlt.")
        f.Close()
    except Exception as e:
        print(f"  ⚠️ Fehler beim Öffnen: {e}")

print()
print("Zusammenfassung:")
print(f"  ✅ {len(valid_files)} von {len(root_files)} Dateien enthalten den Tree '{tree_name}'")


