import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif


def load_data():
    red = pd.read_csv("data/winequality-red.csv", sep=";")
    white = pd.read_csv("data/winequality-white.csv", sep=";")
    data = pd.concat([red.assign(red=1), white.assign(red=0)], ignore_index=True)
    X = data.drop(columns="quality")
    # Keep the first occurrence without consulting ratings.
    keep = ~X.duplicated()
    print("Source rows, repeated profiles:", len(data), (~keep).sum())
    y = (data.quality >= 7).astype(int)
    return train_test_split(X[keep], y[keep], test_size=0.2, stratify=y[keep],
                            random_state=42)


def pipeline(model, scale=True, select=False):
    steps = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if select:
        steps.append(("select", SelectKBest(f_classif, k=6)))
    steps.append(("model", model))
    return Pipeline(steps)
