import glob
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split, StratifiedKFold, StratifiedShuffleSplit
import matplotlib
matplotlib.use('Agg')  # Grafiken nur speichern, kein Fenster
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from configparser import ConfigParser


def make_datapath_list(dir_path, labels_dict):
    # Haxby: Dateiliste, Labels und Sessions aus der Tabelle von prepare_haxby.py lesen
    # (statt glob und fester Index-Rechnung fuer das Originaldesign mit 5 x 6 x 40 Trials)
    tabelle = pd.read_csv(os.path.join(dir_path, 'beispiele.csv'))
    tabelle = tabelle.sort_values(['proband', 'run', 'kategorie', 'fenster']).reset_index(drop=True)

    path_list = np.array([os.path.join(dir_path, d) for d in tabelle['datei']])
    labels = np.array([labels_dict[k] for k in tabelle['kategorie']])
    oh_labels = np.eye(2)[labels]
    sessions = (tabelle['proband'].astype(str) + '_' + tabelle['run'].astype(str)).to_numpy()
    subjects = tabelle['proband'].to_numpy()

    if len(path_list) != len(oh_labels):
        print('Error!')
        raise ValueError

    return path_list, oh_labels, labels, sessions, subjects

def LeaveOneSubjectOut(path_list, labels, fold = 5):
    kf = KFold(n_splits=fold, shuffle=False, random_state=None)
    test_index = []
    for _, test in kf.split(path_list):
        test_index.append(test)

    train_index, valid_index = [], []
    for i in range(fold):
        test = test_index[i]
        valid = test_index[(i+1)%fold]
        train = np.array([i for i in range(len(path_list)) if i not in test and i not in valid])
        train_index.append(train)
        valid_index.append(valid)
    
    return train_index, valid_index, test_index

def SessionShuffleSplit(path_list, labels, sessions, fold = 5):
    # Haxby: 6 Probanden x 12 Runs (Proband 5: 11 Runs) = 71 Sessions statt 6*5 = 30
    # Logik wie im Original: Sessions zufaellig in 5 Gruppen, Test = Gruppe i, Validierung = Gruppe i+1
    skf = KFold(n_splits = fold, shuffle=True, random_state = 1234)
    unique_sessions = np.array(sorted(set(sessions)))
    test_index = []
    for _, test in skf.split(unique_sessions):
        test_sessions = set(unique_sessions[test])
        temp_test = [i for i, ses in enumerate(sessions) if ses in test_sessions]
        test_index.append(np.array(temp_test))
        
    train_index, valid_index = [], []
    for i in range(fold):
        test = test_index[i]
        valid = test_index[(i+1)%fold]
        train = np.array([i for i in range(len(path_list)) if i not in test and i not in valid])
        train_index.append(train)
        valid_index.append(valid)
    
    return train_index, valid_index, test_index

def SampleShuffleSplit(path_list, labels, fold = 5):
    skf = StratifiedKFold(n_splits = fold, shuffle=True, random_state = 1234)
    test_index = []
    for _, test in skf.split(path_list, labels):
        test_index.append(test)
        

    train_index, valid_index = [], []
    for i in range(fold):
        test = test_index[i]
        valid = test_index[(i+1)%fold]
        train = np.array([i for i in range(len(path_list)) if i not in test and i not in valid])
        train_index.append(train)
        valid_index.append(valid)
    
    return train_index, valid_index, test_index

# Added Split Methods
def LeaveOneSubjectOut_SessionShuffleSplit(path_list, labels, fold = 5):
    kf = KFold(n_splits=fold, shuffle=False, random_state=None)
    test_index = []
    valid_index = []
    for _, test in kf.split(path_list):
        test_index.append(test)

        skf = KFold(n_splits = fold-1, shuffle=True, random_state = test[0]*40)
        sessions = [i for i in range(6*5) if not i*40 in test]
        for _, valid in skf.split(sessions):
            temp_valid = []
            for i in np.array(sessions)[valid]:
                temp_valid.extend([i*40+j for j in range(40)])
            valid_index.append(temp_valid)
            break

    train_index = []
    for i in range(fold):
        test = test_index[i]
        valid = valid_index[i]
        train = np.array([i for i in range(len(path_list)) if i not in test and i not in valid])
        train_index.append(train)
        if len(test.tolist()+valid+train.tolist()) != len(set(test.tolist()+valid+train.tolist())):
            raise ValueError
    
    return train_index, valid_index, test_index
    
def LeaveOneSubjectOut_SampleShuffleSplit(path_list, labels, fold = 5):
    kf = KFold(n_splits=fold, shuffle=False, random_state=None)
    test_index = []
    valid_index = []
    for train_valid, test in kf.split(path_list):
        test_index.append(test)

        skf = KFold(n_splits = fold-1, shuffle=True, random_state = test[0]*40)
        skf = StratifiedKFold(n_splits = fold-1, shuffle=True, random_state = test[0]*40)
        for _, valid in skf.split(path_list[train_valid], labels[train_valid]):
            valid = np.arange(len(path_list))[train_valid][valid]
            valid_index.append(valid)
            break

    train_index = []
    for i in range(fold):
        test = test_index[i]
        valid = valid_index[i]
        train = np.array([i for i in range(len(path_list)) if i not in test and i not in valid])
        train_index.append(train)
        if len(test.tolist()+valid.tolist()+train.tolist()) != len(set(test.tolist()+valid.tolist()+train.tolist())):
            raise ValueError
    
    return train_index, valid_index, test_index

def plot_contrast(contrast, split, subjects=None, results_path='./results'):
    f,ax = plt.subplots(1,1,figsize=(25,6), dpi=300)
    cmap = LinearSegmentedColormap.from_list('mycmap', [(0, 'seagreen'), (0.5, 'skyblue'), (1, 'sandybrown')])
    im = ax.imshow(np.array(contrast), aspect='auto', cmap=cmap)
    #f.colorbar(im)
    if split == 'SampleShuffleSplit':
        ax.set_title('Sample Shuffle Split', fontsize=25)
    elif split == 'SessionShuffleSplit':
        ax.set_title('Session Shuffle Split', fontsize=25)
    elif split == 'LeaveOneSubjectOut':
        ax.set_title('Leave-One-Subject-Out CV', fontsize=25)
    elif split == 'LeaveOneSubjectOut_SessionShuffleSplit':
        ax.set_title('Leave-One-Subject-Out CV (Session Shuffle Split Tuning)', fontsize=25)
    elif split == 'LeaveOneSubjectOut_SampleShuffleSplit':
        ax.set_title('Leave-One-Subject-Out CV (Sample Shuffle Split Tuning)', fontsize=25)
    ax.set_xlabel('sample (trials)', fontsize=25)
    ax.set_ylabel('fold', fontsize=25)
    # Haxby: Achsenbeschriftung aus den Probanden-Nummern (statt fest 5 x 240 Trials)
    grenzen = [i for i in range(1, len(subjects)) if subjects[i] != subjects[i-1]] + [len(subjects)]
    starts = [0] + grenzen[:-1]
    ax.set_xticks([(a + b) / 2 for a, b in zip(starts, grenzen)], minor=False)
    ax.set_yticks([0,1,2,3,4], minor=False)
    ax.set_xticklabels(['subject{}'.format(subjects[a]) for a in starts], fontsize=20)
    ax.set_yticklabels(['1','2','3','4','5'], fontsize=20)
    plt.grid(False)
    plt.savefig(os.path.join(results_path, '{}.png'.format(split)), bbox_inches="tight")
    plt.close()

def make_split(dir_path, labels_dict, split, fold = 5, results_path='./results'):
    path_list, oh_labels, labels, sessions, subjects = make_datapath_list(dir_path, labels_dict)
    
    train_list, valid_list, test_list = [], [], []
    train_labels, valid_labels, test_labels = [], [], []
    contrast = np.zeros((fold,len(path_list)))

    if split == 'SampleShuffleSplit':
        train_index, valid_index, test_index = SampleShuffleSplit(path_list, labels)
    elif split == 'SessionShuffleSplit':
        train_index, valid_index, test_index = SessionShuffleSplit(path_list, labels, sessions)
    elif split.startswith('LeaveOneSubjectOut'):
        # Haxby: diese Splits sind im Original fest auf 5 Probanden eingestellt und werden nicht verwendet
        raise NotImplementedError('LeaveOneSubjectOut ist fuer Haxby nicht angepasst')
    else:
        raise ValueError

    for i, (train, valid, test) in enumerate(zip(train_index, valid_index, test_index)):
        train_list.append(path_list[train].tolist())
        valid_list.append(path_list[valid].tolist())
        test_list.append(path_list[test].tolist())
        train_labels.append(oh_labels[train].tolist())
        valid_labels.append(oh_labels[valid].tolist())
        test_labels.append(oh_labels[test].tolist())
        contrast[i,valid], contrast[i,test] = 1, 2
        
    plot_contrast(contrast, split, subjects, results_path)
    return [train_list, valid_list, test_list], [train_labels, valid_labels, test_labels]

def make_figure():
    config_ini = ConfigParser()
    config_ini.read('config.ini', encoding='utf-8')
    dir_path = config_ini.get('PATH','dir_path')
    with open('./data/labels_dict.pickle', 'rb') as f: labels_dict = pickle.load(f)

    _, _ = make_split(dir_path, labels_dict, 'LeaveOneSubjectOut')
    _, _ = make_split(dir_path, labels_dict, 'SessionShuffleSplit')
    _, _ = make_split(dir_path, labels_dict, 'SampleShuffleSplit')
    _, _ = make_split(dir_path, labels_dict, 'LeaveOneSubjectOut_SessionShuffleSplit')
    _, _ = make_split(dir_path, labels_dict, 'LeaveOneSubjectOut_SampleShuffleSplit')

if __name__ == "__main__":
    make_figure()