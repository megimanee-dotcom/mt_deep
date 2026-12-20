from make_split import make_split
from train_sklearn import train_plr

import numpy as np
import pandas as pd
import pickle
import argparse
import os
from joblib import Parallel, delayed

# Haxby: Pfade wie in train.py (Aufgabe als Argument) statt config.ini und ./data/
# Haxby: Ergebnisse werden in Paketen gespeichert, damit ein Verbindungsabbruch nichts loescht

def label_check(dataset_path, label_list):
    for i,j in zip(dataset_path[0][0][:5],label_list[0][0][:5]):
        print(i,j)

def permute_labal(dataset_path, label_list, N):
    # unveraendert: pro Wiederholung zufaelliger Durchgang, Labels in train/valid/test getrennt gemischt
    np.random.seed(1234)
    permute_data_path = []
    permute_label_list = []
    for _ in range(N):
        cv = np.random.randint(5)
        permute_data_path.append(
            [ dataset_path[0][cv], dataset_path[1][cv], dataset_path[2][cv]]
        )
        permute_label_list.append(
            [
                np.random.permutation(label_list[0][cv]),
                np.random.permutation(label_list[1][cv]),
                np.random.permutation(label_list[2][cv])
            ]
        )

    return permute_data_path, permute_label_list

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split_method', help='splitting method (SampleShuffleSplit, SessionShuffleSplit, LeaveOneSubjectOut)', type=str)
    parser.add_argument('permute_number', help='the number of repetition for permutation test', type=int)
    parser.add_argument('task', help='Aufgabe (face_house, shoe_chair)', type=str)  # Haxby
    parser.add_argument('--paket', help='so viele Wiederholungen rechnen, dann speichern', type=int, default=10)  # Haxby
    args = parser.parse_args()
    print(args)

    dir_path = './data_haxby/{}/'.format(args.task)
    results_path = './results/{}/'.format(args.task)
    os.makedirs(results_path, exist_ok=True)
    with open(os.path.join(dir_path, 'labels_dict.pickle'), 'rb') as f: labels_dict = pickle.load(f)
    print(labels_dict,'\n')

    dataset_path, label_list = make_split(dir_path, labels_dict, args.split_method, results_path=results_path)
    for i in range(5):
        print('train:',len(dataset_path[0][i]),'valid:',len(dataset_path[1][i]),'test:',len(dataset_path[2][i]))
    label_check(dataset_path, label_list)

    permute_data_path, permute_label_list = permute_labal(dataset_path, label_list, args.permute_number)
    label_check(permute_data_path, permute_label_list)

    columns = ['split_method','train_method','fold','accuracy']
    csv_path = os.path.join(results_path, 'result_permutation_{}.csv'.format(args.split_method))

    # Haxby: bereits gerechnete Wiederholungen weiterverwenden (z. B. nach Verbindungsabbruch)
    if os.path.exists(csv_path):
        df_result = pd.read_csv(csv_path)
        print('Schon vorhanden:', len(df_result), 'Wiederholungen')
    else:
        df_result = pd.DataFrame(columns=columns)
    fertig = set(df_result['fold'].astype(int)) if len(df_result) else set()
    offen = [p for p in range(args.permute_number) if p not in fertig]

    def process(dataset_path, label_list, cv, split_method, columns):
        temp_accuracy = train_plr(dataset_path, label_list)
        return pd.Series( [split_method, 'Permutation', cv, temp_accuracy], index=columns, name=cv)

    for start in range(0, len(offen), args.paket):
        teil = offen[start:start+args.paket]
        se_list = Parallel(n_jobs=-1, verbose=0)( [delayed(process)(permute_data_path[cv], permute_label_list[cv], cv, args.split_method, columns) for cv in teil] )
        # Haxby: pd.concat statt df.append (in pandas 2 entfernt)
        neu = pd.DataFrame(se_list, columns=columns)
        df_result = neu if len(df_result) == 0 else pd.concat([df_result, neu], ignore_index=True)
        df_result.to_csv(csv_path, index=False)
        print('{} von {} Wiederholungen fertig, Mittelwert bisher {:.3f}'.format(
            len(df_result), args.permute_number, df_result['accuracy'].mean()), flush=True)

    print(df_result.head(5))
    print('Zufallsniveau (Mittelwert): {:.3f}, Spannweite {:.3f} bis {:.3f}'.format(
        df_result['accuracy'].mean(), df_result['accuracy'].min(), df_result['accuracy'].max()))

if __name__ == "__main__":
    main()
