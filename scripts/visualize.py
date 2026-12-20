import os
import pandas as pd
from glob import glob
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Haxby: Grafiken nur speichern (Colab/Terminal)
import matplotlib.pyplot as plt
from matplotlib import ticker

# Haxby: eine Abbildung mit zwei Teilen (Gesicht vs. Haus, Schuh vs. Stuhl) statt drei Split-Methoden
# Haxby: Ergebnisse je Aufgabe aus ./results/<aufgabe>/ laden, pd.concat statt df.append
# Haxby: Darstellung wie Abb. 3 im Paper (Boxplot je Verfahren, Punkte = Durchgaenge)

sns.set_style("whitegrid")

AUFGABEN = {'face_house': 'Gesicht vs. Haus', 'shoe_chair': 'Schuh vs. Stuhl'}
HUE_ORDER = ['Permutation', 'PLR', 'SVM', 'M2DCNN', '3DCNN']
SPLIT = 'SessionShuffleSplit'


def lade_aufgabe(aufgabe):
    dateien = glob(os.path.join('./results', aufgabe, 'result_{}_*.csv'.format(SPLIT))) + \
              glob(os.path.join('./results', aufgabe, 'result_permutation_{}.csv'.format(SPLIT)))
    df = pd.concat([pd.read_csv(f) for f in dateien], ignore_index=True)
    df['aufgabe'] = AUFGABEN[aufgabe]
    return df


def main():
    results_df = pd.concat([lade_aufgabe(a) for a in AUFGABEN], ignore_index=True)
    order = list(AUFGABEN.values())
    hue_order = [m for m in HUE_ORDER if m in set(results_df['train_method'])]

    # Box Plot mit einzelnen Durchgaengen
    f, ax = plt.subplots(1, 1, figsize=(10, 5), dpi=200)
    sns.boxplot(x='aufgabe', y='accuracy', hue='train_method', order=order,
                hue_order=hue_order, showfliers=False, palette='Set1', data=results_df, ax=ax)
    sns.stripplot(x='aufgabe', y='accuracy', hue='train_method', order=order,
                  hue_order=hue_order, jitter=True, dodge=True, palette='dark:black', size=3,
                  data=results_df, ax=ax, legend=False)
    ax.axhline(0.5, color='grey', linestyle='--', linewidth=1)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[0:len(hue_order)], labels[0:len(hue_order)], frameon=False,
              loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=len(hue_order))
    ax.set_xlabel('')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0.3, 1)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    plt.tight_layout()
    plt.savefig('./results/accuracy_boxplot.png', bbox_inches='tight')
    plt.close()

    # Balkendiagramm (Mittelwerte) mit einzelnen Durchgaengen
    f, ax = plt.subplots(1, 1, figsize=(10, 5), dpi=200)
    sns.barplot(x='aufgabe', y='accuracy', hue='train_method', order=order,
                hue_order=hue_order, palette='Set1', errorbar=None, data=results_df, ax=ax)
    sns.stripplot(x='aufgabe', y='accuracy', hue='train_method', order=order,
                  hue_order=hue_order, jitter=True, dodge=True, palette='dark:black', size=3,
                  data=results_df, ax=ax, legend=False)
    ax.axhline(0.5, color='grey', linestyle='--', linewidth=1)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[0:len(hue_order)], labels[0:len(hue_order)], frameon=False,
              loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=len(hue_order))
    ax.set_xlabel('')
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    plt.tight_layout()
    plt.savefig('./results/accuracy_barplot.png', bbox_inches='tight')
    plt.close()
    print('Gespeichert: results/accuracy_boxplot.png und results/accuracy_barplot.png')


if __name__ == "__main__":
    main()
