import os
import pandas as pd
import numpy as np
from glob import glob
from scipy import stats

# Haxby: Ergebnisse liegen je Aufgabe in ./results/<aufgabe>/ (3DCNN als eine Datei je Durchgang)
# Haxby: pd.concat statt df.append (in pandas 2 entfernt)
# Haxby: nur SessionShuffleSplit (Hauptergebnis der Arbeit)
# Haxby: zusaetzlich Teil 2 (Vergleich der Verfahren untereinander), im Original nicht enthalten

AUFGABEN = ['face_house', 'shoe_chair']
METHODEN = ['PLR', 'SVM', 'M2DCNN', '3DCNN']
SPLIT = 'SessionShuffleSplit'
ALPHA_PAPER = 0.005   # Schwelle wie bei Yotsutsuji et al. (2021)

# Groesse der Teilmengen im Session-Split (siehe Ausgabe von train.py): Mittelwert ueber die 5 Durchgaenge
N_TEST = np.mean([180, 168, 168, 168, 168])
N_TRAIN = np.mean([504, 516, 516, 516, 504])


def lade_methode(ordner, methode):
    ganz = os.path.join(ordner, 'result_{}_{}.csv'.format(SPLIT, methode))
    teile = sorted(glob(os.path.join(ordner, 'result_{}_{}_fold*.csv'.format(SPLIT, methode))))
    if os.path.exists(ganz):
        df = pd.read_csv(ganz)
    elif teile:
        df = pd.concat([pd.read_csv(f) for f in teile], ignore_index=True)
    else:
        return None
    return df.sort_values('fold').reset_index(drop=True)


def korrigierter_t_test(a, b):
    # gepaarter t-Test ueber die Durchgaenge mit Korrektur nach Nadeau & Bengio (2003):
    # die Trainingsmengen der Durchgaenge ueberlappen, daher wird die Varianz um n_test/n_train erhoeht
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return np.nan, 1.0
    t = d.mean() / np.sqrt((1 / k + N_TEST / N_TRAIN) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p


def holm(pwerte):
    # Holm-Bonferroni-Korrektur fuer mehrere Vergleiche
    p = np.asarray(pwerte, dtype=float)
    reihenfolge = np.argsort(p)
    korrigiert = np.empty(len(p))
    laufend = 0.0
    for rang, i in enumerate(reihenfolge):
        laufend = max(laufend, (len(p) - rang) * p[i])
        korrigiert[i] = min(1.0, laufend)
    return korrigiert


def main():
    zeilen_1, zeilen_2 = [], []

    for aufgabe in AUFGABEN:
        ordner = os.path.join('./results', aufgabe)
        perm_pfad = os.path.join(ordner, 'result_permutation_{}.csv'.format(SPLIT))
        perm = pd.read_csv(perm_pfad)['accuracy'] if os.path.exists(perm_pfad) else None
        daten = {m: lade_methode(ordner, m) for m in METHODEN}

        print('=' * 70)
        print('Aufgabe:', aufgabe)
        if perm is not None:
            print('Permutation: {} Wiederholungen, Mittelwert {:.3f} (Spannweite {:.3f} bis {:.3f})'.format(
                len(perm), perm.mean(), perm.min(), perm.max()))
        else:
            print('Permutation: noch keine Ergebnisse (permutation.py zuerst ausfuehren)')

        # Teil 1: jedes Verfahren gegen das Zufallsniveau (Vorgehen wie im Paper)
        print('\nTeil 1: Verfahren gegen Zufallsniveau (Wilcoxon-Rangsummentest, Schwelle p < {})'.format(ALPHA_PAPER))
        for m in METHODEN:
            df = daten[m]
            if df is None:
                print('  {:7s} keine Ergebnisse'.format(m))
                continue
            zeile = {'aufgabe': aufgabe, 'methode': m, 'durchgaenge': len(df),
                     'accuracy_mittel': df['accuracy'].mean(), 'accuracy_sd': df['accuracy'].std(ddof=1)}
            if perm is not None:
                _, p = stats.ranksums(df['accuracy'], perm)
                zeile.update({'zufall_mittel': perm.mean(), 'p_wert': p, 'signifikant': p < ALPHA_PAPER})
                print('  {:7s} Accuracy {:.3f}  p = {:.4f}  {}'.format(
                    m, zeile['accuracy_mittel'], p, 'signifikant ueber Zufall' if p < ALPHA_PAPER else 'nicht signifikant'))
            else:
                print('  {:7s} Accuracy {:.3f}'.format(m, zeile['accuracy_mittel']))
            zeilen_1.append(zeile)

        # Teil 2: Deep Learning gegen klassische Verfahren (Forschungsfrage)
        print('\nTeil 2: CNN gegen klassisches Verfahren (korrigierter gepaarter t-Test, Nadeau & Bengio 2003)')
        vergleiche = []
        for cnn in ['M2DCNN', '3DCNN']:
            for klassisch in ['SVM', 'PLR']:
                if daten[cnn] is None or daten[klassisch] is None:
                    continue
                a, b = daten[cnn]['accuracy'], daten[klassisch]['accuracy']
                t, p = korrigierter_t_test(a, b)
                vergleiche.append({'aufgabe': aufgabe, 'vergleich': '{} - {}'.format(cnn, klassisch),
                                   'differenz': (a - b).mean(), 't': t, 'p_wert': p})
        if vergleiche:
            for v, pk in zip(vergleiche, holm([v['p_wert'] for v in vergleiche])):
                v['p_holm'] = pk
                v['signifikant'] = pk < 0.05
                print('  {:14s} Differenz {:+6.1f} Prozentpunkte  t = {:6.2f}  p = {:.4f}  p (Holm) = {:.4f}  {}'.format(
                    v['vergleich'], v['differenz'] * 100, v['t'], v['p_wert'], pk,
                    'signifikant' if pk < 0.05 else 'nicht signifikant'))
            zeilen_2.extend(vergleiche)

    pd.DataFrame(zeilen_1).to_csv('./results/statistik_gegen_zufall.csv', index=False)
    pd.DataFrame(zeilen_2).to_csv('./results/statistik_methodenvergleich.csv', index=False)
    print('\nGespeichert: results/statistik_gegen_zufall.csv und results/statistik_methodenvergleich.csv')


if __name__ == "__main__":
    main()
