"""
prepare_haxby.py

Schneidet aus den MNI-Daten (Ergebnis von haxby_to_mni.py) die Beispiele
für eine Aufgabe aus und speichert sie im Format, das mt_deep erwartet.
Teil der Datenvorbereitung für die Bachelorarbeit (Phase C, Schritt 2).

Ein Beispiel = 4 aufeinanderfolgende Volumen innerhalb eines Blocks
(schon um 2 Volumen verschoben, siehe haxby_to_mni.py).
Ein Block hat 9 Volumen -> 6 überlappende Fenster pro Block
(Positionen 0-3, 1-4, 2-5, 3-6, 4-7, 5-8).

Grund für 4 Volumen: Das 3DCNN von Yotsutsuji et al. erwartet 4 Zeitpunkte
als Kanäle (inplanes=4). SVM, PLR und M2DCNN nehmen den Mittelwert der 4.
So bleiben alle vier Modelle unverändert.

Aufruf (aus dem Ordner mt_deep):
    python scripts/prepare_haxby.py face_house
    python scripts/prepare_haxby.py shoe_chair

Ergebnis im Ordner data_haxby/<aufgabe>/:
    sub{s}_{kategorie}_run{r}_w{k}.npy   ein Beispiel, Form (X, Y, Z, 4), float32
    beispiele.csv                         Tabelle: Datei, Proband, Run, Kategorie, Label, Fenster
    labels_dict.pickle                    {kategorie_a: 0, kategorie_b: 1}
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd

AUFGABEN = {
    "face_house": ("face", "house"),
    "shoe_chair": ("shoe", "chair"),
}
PROBANDEN = [1, 2, 3, 4, 5, 6]
FENSTER = 4           # Volumen pro Beispiel
BLOCKLAENGE = 9       # Volumen pro Block
IN_ORDNER = "data_mni"
OUT_ORDNER = "data_haxby"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("aufgabe", choices=list(AUFGABEN.keys()))
    args = parser.parse_args()
    kat_a, kat_b = AUFGABEN[args.aufgabe]
    labels_dict = {kat_a: 0, kat_b: 1}

    ziel = os.path.join(OUT_ORDNER, args.aufgabe)
    os.makedirs(ziel, exist_ok=True)

    zeilen = []
    for s in PROBANDEN:
        vols_pfad = os.path.join(IN_ORDNER, f"sub{s}_vols.npy")
        meta_pfad = os.path.join(IN_ORDNER, f"sub{s}_meta.csv")
        if not os.path.exists(vols_pfad):
            print(f"Proband {s}: {vols_pfad} fehlt, übersprungen")
            continue

        vols = np.load(vols_pfad, mmap_mode="r")   # nicht alles auf einmal in den Speicher laden
        meta = pd.read_csv(meta_pfad)
        meta = meta[meta["kategorie"].isin([kat_a, kat_b])]

        anzahl = 0
        for block, gruppe in meta.groupby("block"):
            gruppe = gruppe.sort_values("position")
            if len(gruppe) != BLOCKLAENGE:
                print(f"  Warnung: Proband {s}, Block {block} hat {len(gruppe)} Volumen, übersprungen")
                continue
            kat = gruppe["kategorie"].iloc[0]
            run = int(gruppe["run"].iloc[0])
            zeilen_idx = gruppe["zeile"].to_numpy()

            for k in range(BLOCKLAENGE - FENSTER + 1):
                fenster = np.stack([vols[i] for i in zeilen_idx[k:k + FENSTER]], axis=-1)
                datei = f"sub{s}_{kat}_run{run}_w{k}.npy"
                np.save(os.path.join(ziel, datei), fenster.astype(np.float32))
                zeilen.append({"datei": datei, "proband": s, "run": run,
                               "kategorie": kat, "label": labels_dict[kat], "fenster": k})
                anzahl += 1
        print(f"Proband {s}: {anzahl} Beispiele")

    tabelle = pd.DataFrame(zeilen)
    tabelle.to_csv(os.path.join(ziel, "beispiele.csv"), index=False)
    with open(os.path.join(ziel, "labels_dict.pickle"), "wb") as f:
        pickle.dump(labels_dict, f)

    print()
    print(f"Aufgabe {args.aufgabe}: {len(tabelle)} Beispiele gespeichert in {ziel}")
    if len(tabelle) > 0:
        print(tabelle.groupby("kategorie").size().to_string())
        print(f"Form eines Beispiels: {np.load(os.path.join(ziel, tabelle['datei'].iloc[0])).shape}")


if __name__ == "__main__":
    main()