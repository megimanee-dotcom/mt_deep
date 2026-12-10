import numpy as np
from torch.utils.data import Dataset
import scipy.stats

class mt_Dataset(Dataset):
    def __init__(self, file_list, label_list, boxcar=False):
        self.boxcar = boxcar
        self.file_list = file_list
        self.label_list = label_list
        self.cache = {}  # Haxby: jedes Beispiel nur einmal laden (nur schneller)

    def __getitem__(self, index):
        if index not in self.cache:
            self.cache[index] = self.normalize_data(np.load(self.file_list[index]))
        img = self.cache[index]
        target = np.argmax(self.label_list[index])
        return img, target
    
    def __len__(self):
        return len(self.label_list)
    
    def normalize_data(self, data):
        # Data auguentaion
        # Haxby: Jede Datei enthaelt schon genau die 4 richtigen Volumen (verschoben um
        # die Verzoegerung der Hirnantwort) und das ganze Gehirn im MNI-Raum (48 x 61 x 52).
        # Deshalb kein Zeitfenster 4:8 und kein Zuschnitt 2:-4 wie im Original.
        if self.boxcar:
            data = data
        else:
            data = np.mean(data,axis=3)
        
        data = scipy.stats.zscore(data, axis=None)
        data[~ np.isfinite(data)] = 0

        if self.boxcar:
            return data.transpose(3, 0, 1, 2)
        else:
            return data.transpose(2, 1, 0)