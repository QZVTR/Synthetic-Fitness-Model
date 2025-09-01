import numpy as np 
import pandas as pd 
import os
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch 
from torch.utils.data import TensorDataset, DataLoader

def createDataloaders(dataLocation='./data/fitness_dataset.csv', batchSize=16, numWorkers=0, device="cpu"):
    data = pd.read_csv(dataLocation)
    data = data.dropna()

    data["smokes"] = data["smokes"].astype(str).str.lower().map({
        "1": True,
        "yes": True,
        "0": False,
        "no": False
    })

    leEncoder = OneHotEncoder(sparse_output=False, drop=None, dtype=int)
    smokesEncoded = leEncoder.fit_transform(data[["smokes"]])
    smokesDf = pd.DataFrame(smokesEncoded, columns=leEncoder.get_feature_names_out(["smokes"]))
    data = data.drop(columns=["smokes"])
    data = pd.concat([data.reset_index(drop=True), smokesDf.reset_index(drop=True)], axis=1)

    data["gender"] = data["gender"].astype(str).str.upper().map({"M": "M", "F": "F"})
    genderEncoder = OneHotEncoder(sparse_output=False, drop=None, dtype=int)
    genderEncoded = genderEncoder.fit_transform(data[["gender"]])
    genderDf = pd.DataFrame(genderEncoded, columns=genderEncoder.get_feature_names_out(["gender"]))
    data = data.drop(columns=["gender"])
    data = pd.concat([data.reset_index(drop=True), genderDf.reset_index(drop=True)], axis=1)

    numericCols = [
        "age",
        "height_cm",
        "weight_kg",
        "heart_rate",
        "blood_pressure",
        "sleep_hours",
        "nutrition_quality",
        "activity_index"
    ]

    

    if "weight_kg" in data.columns:
        Q1 = data["weight_kg"].quantile(0.25)
        Q3 = data["weight_kg"].quantile(0.75)
        IQR = Q3 - Q1

        lowerBound = Q1 - 1.5 * IQR
        upperBound = Q3 + 1.5 * IQR

        beforeCount = len(data)
        data = data[(data["weight_kg"] >= lowerBound) & (data["weight_kg"] <= upperBound)]
        afterCount = len(data)

    scaler = StandardScaler()
    data[numericCols] = scaler.fit_transform(data[numericCols])
    
    target = 'is_fit'
    X = data.drop(columns=[target]).values 
    y = data[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_TrainTensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_TestTensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_TrainTensor = torch.tensor(y_train, dtype=torch.long).to(device)
    y_TestTensor = torch.tensor(y_test, dtype=torch.long).to(device)

    trainDataset = TensorDataset(X_TrainTensor, y_TrainTensor)
    testDataset = TensorDataset(X_TestTensor, y_TestTensor)

    trainLoader = DataLoader(trainDataset, batch_size=batchSize, shuffle=True, num_workers=numWorkers)
    testLoader = DataLoader(testDataset, batch_size=batchSize, shuffle=False, num_workers=numWorkers)

    #print(f"Train samples: {len(trainDataset)}, Test samples: {len(testDataset)}")
    #print(data.shape)
    return trainLoader, testLoader



#createDataloaders()