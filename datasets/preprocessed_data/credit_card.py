import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize, StandardScaler
def preprocess_data(name):
    if name=="creditcard":
        raw_data=pd.read_csv(r"F:\major_project\datasets\raw\creditcard.csv")
        print(raw_data)
        # standardize features by removing the mean and scaling to unit variance
        raw_data.iloc[:, 1:30] = StandardScaler().fit_transform(raw_data.iloc[:, 1:30])
        data_matrix = raw_data.values

        # X: feature matrix (for this analysis, we exclude the Time variable from the dataset)
        X = data_matrix[:, 1:30]

        # y: labels vector
        y = data_matrix[:, 30]

        # data normalization
        X = normalize(X, norm="l1")
        print(X)
        print(y)
        
        return X,y
