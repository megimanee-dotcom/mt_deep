# Anpassungen für den Haxby-Datensatz

Dieser Branch (`haxby`) überträgt den Code von Yotsutsuji et al. (2021) auf den öffentlichen
Haxby-Datensatz (Haxby et al., 2001). Er gehört zur Bachelorarbeit *Vergleich klassischer und
Deep-Learning-basierter Verfahren zur Auswertung funktioneller MRT-Daten*.

- Original: https://github.com/sn0422j/mt_deep (Branch `master`, unverändert)
- Alle Änderungen gegenüber dem Original anzeigen: `git diff master haxby`
- Jede geänderte Stelle im Code ist mit dem Kommentar `# Haxby:` markiert.

## Grundsatz

Die vier Verfahren (SVM, PLR, M2DCNN, 3DCNN), ihr Training, die Hyperparameter-Suche, die
Feature-Selektion und die Evaluation werden **unverändert** aus dem Original übernommen.
Angepasst werden nur:

1. die Datenvorbereitung, weil die Originaldaten nicht öffentlich sind
2. Stellen, an denen Zahlen fest auf das Originaldesign eingestellt sind
3. Befehle, die mit aktuellen Bibliotheksversionen nicht mehr funktionieren

## Daten und Entscheidungen

| Punkt | Original (Yotsutsuji et al.) | Haxby (dieser Branch) | Begründung |
|---|---|---|---|
| Probanden | 5 | 6 (Proband 5: nur 11 Runs) | Haxby-Datensatz |
| Runs pro Proband | 6 | 12 | Haxby-Datensatz |
| Design | Event-Design | Block-Design (9 Volumen pro Block, TR 2,5 s) | Haxby-Datensatz |
| Aufgaben | Säugetier vs. Werkzeug | Gesicht vs. Haus (leicht), Schuh vs. Stuhl (schwierig) | Vortest: Gesicht vs. Haus mit linearer SVM fast perfekt (Deckeneffekt), daher zusätzlich ein schwierigeres Paar |
| Raum | gemeinsamer Raum aller Probanden | MNI-Raum, 3 mm, Zuschnitt 48 × 61 × 52 Voxel | Modelle werden wie im Original über alle Probanden gemeinsam trainiert |
| Ein Beispiel | 4 Volumen nach Reizbeginn (Index 4:8 von 12) | 4 aufeinanderfolgende Volumen innerhalb eines Blocks, um 2 Volumen (5 s) verschoben | Verzögerung der Hirnantwort; 3DCNN erwartet 4 Zeitpunkte als Kanäle |
| Beispiele pro Block | 1 pro Reiz | 6 überlappende Fenster pro Block | ergibt 852 Beispiele pro Aufgabe (Original: 1200) |
| Hauptsplit | SessionShuffleSplit über 30 Sessions | SessionShuffleSplit über 71 Sessions | gleiche Logik, ganze Runs bleiben zusammen (kein Data Leakage durch überlappende Fenster) |

## Neue Dateien

### `scripts/haxby_to_mni.py`
Rechnet die Daten eines Probanden auf das MNI-Template (ICBM152 2009) um, mit ANTsPy:
mean EPI → Anatomie (Rigid) → MNI (SyN, auf 2-mm-Template), angewendet auf jedes benötigte Volumen,
Ausgabe im 3-mm-Raster, Gehirnmaske angewendet und zugeschnitten. Speichert ein Kontrollbild.
Proband 6 hat kein Anatomie-Bild und wird direkt EPI → MNI (SyN) ausgerichtet.
Kontrollbilder aller Probanden geprüft (01.12.2026).

### `scripts/prepare_haxby.py`
Schneidet pro Aufgabe aus jedem Block 6 überlappende 4er-Fenster aus und speichert sie als
`.npy` (Form 48 × 61 × 52 × 4), dazu `beispiele.csv` (Datei, Proband, Run, Kategorie, Label,
Fenster) und `labels_dict.pickle`. Ersetzt `prepare_dataset.py`, das nur für die Originaldaten
funktioniert.

## Geänderte Dateien

### `scripts/make_split.py`
- `make_datapath_list`: liest Dateien, Labels, Sessions und Probanden aus `beispiele.csv`
  statt `glob` und fester Indexrechnung (5 × 6 × 40). Labels aus `labels_dict` statt
  Regel `v < 20` (20 Säugetiere / 20 Werkzeuge).
- `SessionShuffleSplit`: Sessions aus der Tabelle (71) statt fest `6*5`; sonst gleiche Logik
  (KFold mit 5 Folds, `random_state=1234`, Validierung = nächster Fold).
- `plot_contrast`: Achsenbeschriftung aus den Probanden statt fest 5 × 240; Speicherort je Aufgabe.
- Leave-One-Subject-Out-Varianten sind fest auf 5 Probanden eingestellt und werden für Haxby
  nicht verwendet (Fehlermeldung statt falscher Aufteilung).

### `scripts/dataset.py`
- Kein Zeitfenster `4:8` und kein Zuschnitt `2:-4` mehr, weil jede Datei schon genau die
  richtigen 4 Volumen und das zugeschnittene Gehirn enthält. Mittelwert der 4 Volumen
  (SVM, PLR, M2DCNN) bzw. 4 Kanäle (3DCNN) und z-Transformation wie im Original.

### `scripts/train.py`
- Dritte Angabe `task` (face_house oder shoe_chair); Daten aus `data_haxby/<task>/`,
  Ergebnisse nach `results/<task>/`. Ersetzt `config.ini` und `./data/labels_dict.pickle`.
- `df.append` ersetzt (in pandas 2 entfernt).
- `tqdm.notebook` → `tqdm` (Start im Terminal).

### `scripts/train_sklearn.py`
- Parameter `multi_class='auto'` bei `LogisticRegression` entfernt (in scikit-learn ≥ 1.7
  entfernt; bei zwei Klassen ohne Wirkung).
- Hinweise neuer scikit-learn-Versionen zu `penalty` und `n_jobs` ausgeblendet. Die
  Einstellungen selbst bleiben unverändert.
- `ConvergenceWarning` ausgeblendet: Bei extremen C-Werten der Suche (bis 10^10) erreicht die
  SVM das Limit von 10.000 Iterationen. Das betrifft das Original genauso; die Auswahl des besten
  C auf den Validierungsdaten bleibt unverändert.

### `scripts/train_pytorch.py`
- `tqdm.notebook` → `tqdm`; `from torch.functional import F` → `import torch.nn.functional as F`.

### `.gitignore`
- `/data_mni/` und `/data_haxby/` ergänzt (große Datendateien gehören nicht ins Repository).

## Noch offen (Phase D)
- `model_m2dcnn.py` / `train_pytorch.py`: Bildgröße 48 × 61 × 52 statt 53 × 63 × 17 eintragen,
  `numFeatues` entsprechend (berechnet: 12256 statt 6528)
- `model_3dcnn.py`: Fenstergröße von `post_conv` (3, 4, 4) statt (4, 4, 2), damit am Ende 1 × 1 × 1 bleibt
- `permutation.py`, `aggregate.py`, `visualize.py`: `df.append` ersetzen, Aufgabe als Angabe

## Ausführen

```
python scripts/haxby_to_mni.py <proband>              # für 1 bis 6
python scripts/prepare_haxby.py face_house
python scripts/prepare_haxby.py shoe_chair
python scripts/train.py SessionShuffleSplit SVM face_house
python scripts/train.py SessionShuffleSplit PLR face_house
```

Umgebung: Python 3.11, nilearn 0.14, scikit-learn 1.9, pandas 3.1, antspyx 0.6, PyTorch.
