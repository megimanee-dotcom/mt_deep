"""
check_within_subject.py

Plausibilitätsprüfung (kein Hauptergebnis der Arbeit).

Frage: Liegt der Unterschied zwischen dem Notebook (SVM pro Proband, ~96 %) und mt_deep
(ein gemeinsames Modell für alle Probanden, ~75 %) an den Daten oder am Vorgehen?

Dafür wird auf GENAU DENSELBEN vorbereiteten Daten (data_haxby, MNI-Raum, 4er-Fenster)
eine SVM pro Proband trainiert, Test nach Runs getrennt (Leave-One-Run-Out), einmal mit der
Normierung aus mt_deep (z-Transformation pro Beispiel) und einmal pro Voxel.

Hohe Werte pro Proband → die Daten sind in Ordnung, der Unterschied kommt vom gemeinsamen
Modell über alle Probanden.

Aufruf (aus dem Ordner mt_deep):
    python scripts/check_within_subject.py face_house
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import scipy.stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def lade(datei):
    """Wie dataset.py (ohne boxcar): Mittelwert der 4 Volumen, z-Transformation pro Beispiel."""
    d = np.mean(np.load(datei), axis=3)
    d = scipy.stats.zscore(d, axis=None)
    d[~np.isfinite(d)] = 0
    return d.ravel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("aufgabe")
    args = parser.parse_args()
    ordner = os.path.join("data_haxby", args.aufgabe)
    tabelle = pd.read_csv(os.path.join(ordner, "beispiele.csv"))

    ergebnisse = []
    for s, gruppe in tabelle.groupby("proband"):
        X = np.stack([lade(os.path.join(ordner, d)) for d in gruppe["datei"]])
        y = gruppe["label"].to_numpy()
        runs = gruppe["run"].to_numpy()

        zeile = {"Proband": s, "Beispiele": len(y)}
        for name, schritte in [
            ("wie mt_deep", []),
            ("pro Voxel normiert", [("scale", StandardScaler())]),
        ]:
            pipe = Pipeline(schritte + [
                ("anova", SelectKBest(f_classif, k=500)),
                ("svm", LinearSVC(C=1.0, max_iter=10000)),
            ])
            acc = cross_val_score(pipe, X, y, groups=runs, cv=LeaveOneGroupOut()).mean()
            zeile[name] = round(acc, 3)
        ergebnisse.append(zeile)
        print(zeile)

    tabelle_erg = pd.DataFrame(ergebnisse)
    print()
    print(tabelle_erg.to_string(index=False))
    print()
    print("Mittelwerte:")
    print(tabelle_erg[["wie mt_deep", "pro Voxel normiert"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
