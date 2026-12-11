from make_split import make_split
from train_sklearn import train_plr, train_svm
from train_pytorch import train_m2dcnn, train_3dcnn

import numpy as np
import pandas as pd
import pickle
import argparse
import os
from tqdm import tqdm  # Haxby: normales tqdm statt tqdm.notebook (Start im Terminal)
from configparser import ConfigParser


def label_check(dataset_path, label_list):
    for i,j in zip(dataset_path[0][0][:5],label_list[0][0][:5]):
        print(i,j)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split_method', help='splitting method (SampleShuffleSplit, SessionShuffleSplit, LeaveOneSubjectOut)', type=str)
    parser.add_argument('train_method', help='training method (PLR, SVM, )', type=str)
    # Haxby: dritte Angabe = Aufgabe (face_house oder shoe_chair); Daten und Ergebnisse je Aufgabe getrennt
    parser.add_argument('task', help='Aufgabe (face_house, shoe_chair)', type=str)
    # Haxby: optional nur einen Durchgang (0-4) rechnen, damit lange 3DCNN-Laeufe einzeln gesichert werden koennen.
    # Ergebnis ist identisch, weil der Zufallsstartwert in jedem Durchgang neu gesetzt wird (seed_everything).
    parser.add_argument('--fold', help='nur diesen Durchgang rechnen (0-4)', type=int, default=None)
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

    columns = ['split_method','train_method','fold','accuracy']
    folds = range(5) if args.fold is None else [args.fold]  # Haxby: siehe --fold
    rows = []  # Haxby: Liste statt df.append (in pandas 2 entfernt)
    if args.train_method == 'PLR':
        for cv in tqdm(folds):
            temp_accuracy = train_plr([path[cv] for path in dataset_path],
                                        [label[cv] for label in label_list])
            tmp_se = pd.Series( [args.split_method, args.train_method, cv, temp_accuracy], index=columns, name=cv)
            rows.append(tmp_se)
    elif args.train_method == 'SVM':
        for cv in tqdm(folds):
            temp_accuracy = train_svm([path[cv] for path in dataset_path],
                                        [label[cv] for label in label_list])
            tmp_se = pd.Series( [args.split_method, args.train_method, cv, temp_accuracy], index=columns, name=cv)
            rows.append(tmp_se)
    elif args.train_method == 'M2DCNN':
        for cv in tqdm(folds):
            temp_accuracy = train_m2dcnn([path[cv] for path in dataset_path],
                                        [label[cv] for label in label_list],
                                        condition='{}/M2DCNN_{}_cv{}'.format(args.task,args.split_method,cv))
            tmp_se = pd.Series( [args.split_method, args.train_method, cv, temp_accuracy], index=columns, name=cv)
            rows.append(tmp_se)
    elif args.train_method == '3DCNN':
        for cv in tqdm(folds):
            temp_accuracy = train_3dcnn([path[cv] for path in dataset_path],
                                        [label[cv] for label in label_list],
                                        condition='{}/3DCNN_{}_cv{}'.format(args.task,args.split_method,cv))
            tmp_se = pd.Series( [args.split_method, args.train_method, cv, temp_accuracy], index=columns, name=cv)
            rows.append(tmp_se)
    else:
        raise ValueError

    df_result = pd.DataFrame(rows, columns=columns)
    print(df_result.head(5))
    suffix = '' if args.fold is None else '_fold{}'.format(args.fold)  # Haxby: eigene Datei je Durchgang
    df_result.to_csv(os.path.join(results_path, 'result_{}_{}{}.csv'.format(args.split_method, args.train_method, suffix)), index=False)
    

if __name__ == "__main__":
    main()