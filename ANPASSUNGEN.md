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
Schneidet pro Aufgabe aus jedem

## Auswertung (Phase E)
- permutation.py: Pfade wie train.py (Aufgabe als Argument), pd.concat statt df.append,
  Zwischenspeichern alle paar Wiederholungen. Permutationslogik unveraendert (100 Wiederholungen, PLR).
- aggregate.py: Ergebnisse je Aufgabe laden, nur SessionShuffleSplit. Teil 1 wie im Paper
  (Wilcoxon-Rangsummentest gegen Permutation, Schwelle p < 0.005). Neu: Teil 2, Vergleich
  CNN gegen SVM/PLR mit korrigiertem gepaarten t-Test (Nadeau & Bengio 2003), Holm-Korrektur.
- visualize.py: eine Abbildung fuer beide Aufgaben, Boxplot und Balkendiagramm wie Abb. 3 im Paper.