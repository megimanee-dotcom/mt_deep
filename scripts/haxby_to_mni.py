"""
haxby_to_mni.py

Rechnet die Haxby-Daten eines Probanden auf das MNI-Standardgehirn (3 mm) um.
Teil der Datenvorbereitung für die Bachelorarbeit (Phase C, Schritt 1).

Vorgehen:
  1. Mittelwert-Bild der fMRT-Aufnahme berechnen (mean EPI)
  2. mean EPI auf das Anatomie-Bild des Probanden ausrichten (Rigid)
  3. Anatomie-Bild auf das MNI-Template ausrichten (SyN, nichtlinear)
  4. Beide Transformationen auf jedes benötigte fMRT-Volumen anwenden
     und auf ein 3-mm-Raster im MNI-Raum bringen
  5. Auf die Gehirnmaske zuschneiden und speichern
  6. Kontrollbild speichern (Gehirn des Probanden mit Umrissen des Templates)

Es werden nur die Volumen umgerechnet, die später gebraucht werden:
die Blöcke der Kategorien face, house, shoe und chair, jeweils um
2 Volumen (5 s) verschoben wegen der verzögerten Hirnantwort.

Aufruf (aus dem Ordner mt_deep):
    python scripts/haxby_to_mni.py 2

Ergebnis im Ordner data_mni/:
    sub2_vols.npy      Volumen im MNI-Raum, Form (Anzahl, X, Y, Z), float32
    sub2_meta.csv      zu jedem Volumen: Run, Kategorie, Block, Position im Block
    sub2_qc.png        Kontrollbild
    grid.json          Größe und Lage des Rasters (für alle Probanden gleich)
    template_3mm.nii.gz, maske_3mm.nii.gz
"""

import argparse
import json
import os
import time

import ants
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image, plotting

# ---------------------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------------------
KATEGORIEN = ["face", "house", "shoe", "chair"]
VERSCHIEBUNG = 2      # Volumen; 2 x 2,5 s = 5 s Verzögerung der Hirnantwort
BLOCKLAENGE = 9       # Volumen pro Block bei Haxby
AUFLOESUNG = 3.0      # mm, Zielraster im MNI-Raum
OUT = "data_mni"


def lade_template():
    """MNI-Template (ICBM152 2009) laden und auf 2 mm und 3 mm bringen."""
    icbm = datasets.fetch_icbm152_2009()
    t1 = ants.image_read(icbm["t1"])
    maske = ants.image_read(icbm["mask"])

    # 2 mm für die Registrierung (schneller als 1 mm), 3 mm als Zielraster
    t1_2mm = ants.resample_image(t1, (2.0, 2.0, 2.0), use_voxels=False, interp_type=0)
    t1_3mm = ants.resample_image(t1, (AUFLOESUNG,) * 3, use_voxels=False, interp_type=0)
    maske_3mm = ants.resample_image(maske, (AUFLOESUNG,) * 3, use_voxels=False, interp_type=1)
    return t1_2mm, t1_3mm, maske_3mm


def finde_volumen(labels):
    """Welche Volumen werden gebraucht? Gibt eine Tabelle mit einer Zeile pro Volumen zurück."""
    zeilen = []
    n = len(labels)
    block_nr = 0
    for i in range(n):
        kat = labels.loc[i, "labels"]
        run = labels.loc[i, "chunks"]
        neuer_block = kat in KATEGORIEN and (
            i == 0 or labels.loc[i - 1, "labels"] != kat or labels.loc[i - 1, "chunks"] != run
        )
        if not neuer_block:
            continue

        # Blocklänge prüfen (sollte immer 9 sein)
        laenge = 0
        while (i + laenge < n and labels.loc[i + laenge, "labels"] == kat
               and labels.loc[i + laenge, "chunks"] == run):
            laenge += 1
        if laenge != BLOCKLAENGE:
            print(f"  Warnung: Block {kat} in Run {run} hat {laenge} statt {BLOCKLAENGE} Volumen")

        for pos in range(laenge):
            idx = i + pos + VERSCHIEBUNG
            if idx >= n or labels.loc[idx, "chunks"] != run:
                print(f"  Warnung: verschobenes Volumen {idx} liegt außerhalb von Run {run}, übersprungen")
                continue
            zeilen.append({"volumen": idx, "run": int(run), "kategorie": kat,
                           "block": block_nr, "position": pos})
        block_nr += 1
    return pd.DataFrame(zeilen)


def zuschnitt(maske_np):
    """Kleinster Quader, der die Gehirnmaske enthält."""
    x, y, z = np.nonzero(maske_np)
    return [(int(a.min()), int(a.max()) + 1) for a in (x, y, z)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("subject", type=int, help="Proband 1 bis 6")
    args = parser.parse_args()
    s = args.subject
    os.makedirs(OUT, exist_ok=True)
    start = time.time()

    print(f"Proband {s}: Daten laden ...")
    haxby = datasets.fetch_haxby(subjects=[s])
    func_pfad = haxby.func[0]
    anat_pfad = haxby.anat[0] if haxby.anat and haxby.anat[0] else None
    labels = pd.read_csv(haxby.session_target[0], sep=" ")

    print("Template laden ...")
    t1_2mm, t1_3mm, maske_3mm = lade_template()

    # Raster und Zuschnitt festhalten (für alle Probanden gleich)
    maske_np = maske_3mm.numpy() > 0.5
    box = zuschnitt(maske_np)
    (x0, x1), (y0, y1), (z0, z1) = box
    ants.image_write(t1_3mm, os.path.join(OUT, "template_3mm.nii.gz"))
    ants.image_write(maske_3mm, os.path.join(OUT, "maske_3mm.nii.gz"))
    grid = {"aufloesung_mm": AUFLOESUNG, "zuschnitt": box,
            "form_nach_zuschnitt": [x1 - x0, y1 - y0, z1 - z0]}
    with open(os.path.join(OUT, "grid.json"), "w") as f:
        json.dump(grid, f, indent=2)
    print(f"  Zielraster nach Zuschnitt: {grid['form_nach_zuschnitt']} Voxel")

    # 1. mean EPI
    print("Mittelwert-Bild der fMRT-Aufnahme berechnen ...")
    func_img = nib.load(func_pfad)
    mean_pfad = os.path.join(OUT, f"sub{s}_mean_epi.nii.gz")
    image.mean_img(func_img).to_filename(mean_pfad)
    mean_epi = ants.image_read(mean_pfad)

    # 2. + 3. Registrierungen
    if anat_pfad is not None:
        print("mean EPI auf Anatomie ausrichten (Rigid) ...")
        anat = ants.image_read(anat_pfad)
        reg_epi = ants.registration(fixed=anat, moving=mean_epi, type_of_transform="Rigid")
        print("Anatomie auf MNI-Template ausrichten (SyN, dauert einige Minuten) ...")
        reg_anat = ants.registration(fixed=t1_2mm, moving=anat, type_of_transform="SyN")
        transformationen = reg_anat["fwdtransforms"] + reg_epi["fwdtransforms"]
        weg = "EPI -> Anatomie (Rigid) -> MNI (SyN)"
    else:
        print("Kein Anatomie-Bild vorhanden: mean EPI direkt auf MNI ausrichten (SyN) ...")
        reg = ants.registration(fixed=t1_2mm, moving=mean_epi, type_of_transform="SyN")
        transformationen = reg["fwdtransforms"]
        weg = "EPI -> MNI direkt (SyN), kein Anatomie-Bild"

    # 4. + 5. Volumen umrechnen
    meta = finde_volumen(labels)
    print(f"{len(meta)} Volumen umrechnen ...")
    daten = func_img.dataobj
    ausgabe = np.zeros((len(meta), x1 - x0, y1 - y0, z1 - z0), dtype=np.float32)
    for k, idx in enumerate(meta["volumen"]):
        vol = ants.from_numpy(np.asarray(daten[..., idx], dtype=np.float32),
                              origin=mean_epi.origin, spacing=mean_epi.spacing,
                              direction=mean_epi.direction)
        vol_mni = ants.apply_transforms(fixed=t1_3mm, moving=vol,
                                        transformlist=transformationen,
                                        interpolator="linear").numpy()
        vol_mni = vol_mni * maske_np          # alles außerhalb des Gehirns auf 0
        ausgabe[k] = vol_mni[x0:x1, y0:y1, z0:z1]
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(meta)}")

    np.save(os.path.join(OUT, f"sub{s}_vols.npy"), ausgabe)
    meta.insert(0, "zeile", range(len(meta)))
    meta.to_csv(os.path.join(OUT, f"sub{s}_meta.csv"), index=False)

    # 6. Kontrollbild
    print("Kontrollbild erstellen ...")
    template_nib = nib.load(os.path.join(OUT, "template_3mm.nii.gz"))
    template_crop = template_nib.slicer[x0:x1, y0:y1, z0:z1]
    mittel = nib.Nifti1Image(ausgabe.mean(axis=0), template_crop.affine)
    display = plotting.plot_epi(mittel, title=f"Proband {s} im MNI-Raum (rot: Umriss Template)",
                                cut_coords=(0, -20, 10))
    display.add_edges(template_crop)
    display.savefig(os.path.join(OUT, f"sub{s}_qc.png"))
    display.close()

    dauer = (time.time() - start) / 60
    print(f"Fertig in {dauer:.1f} Minuten. Weg: {weg}")
    print(f"Gespeichert: {OUT}/sub{s}_vols.npy {ausgabe.shape}, {OUT}/sub{s}_meta.csv, {OUT}/sub{s}_qc.png")


if __name__ == "__main__":
    main()