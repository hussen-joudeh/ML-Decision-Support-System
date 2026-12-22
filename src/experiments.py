import matplotlib
matplotlib.use("Agg")
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, GridSearchCV, StratifiedKFold,
                                     learning_curve)
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, accuracy_score, roc_curve,
                             ConfusionMatrixDisplay)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from preprocessing import load_data, pipeline
import knn_scratch

MISS_COST = 5  # cost of a false negative; a false positive costs 1
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
COLORS = ["#16647a", "#dc8035", "#648b43", "#71539b", "#b03a48", "#777777"]


def save(name, table, columns, line=False, ylabel=None):
    print(name, table.round(4))
    table.to_csv("results/" + name + ".csv")
    style = {"kind": "line", "marker": "o"} if line else {"kind": "bar"}
    ax = table[columns].plot(rot=0, figsize=(7, 3.5), color=COLORS, **style)
    ax.set_title(name.replace("_", " ").title())
    ax.set_ylabel(ylabel or "")
    if not line:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig("results/" + name + ".png", dpi=160)
    plt.close()


def metrics(y, score, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), F1=f1_score(y, pred),
                AUC=roc_auc_score(y, score), TN=tn, FP=fp, FN=fn, TP=tp,
                cost=fp + MISS_COST * fn)


def positive_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate(model, X, y):
    return metrics(y, positive_score(model, X), model.predict(X))


def cost_at(score, truth, cut):
    return ((score >= cut) & (truth == 0)).sum() + MISS_COST * ((score < cut) & (truth == 1)).sum()


def best_cut(score, truth):
    # Every distinct cutoff plus the option to flag nobody.
    cuts = np.append(np.unique(score), np.nextafter(score.max(), np.inf))
    return pd.Series([cost_at(score, truth, c) for c in cuts], index=cuts)


dev, test, target, actual = load_data()
train, val, y, truth = train_test_split(dev, target, test_size=0.25,
                                        random_state=42, stratify=target)
print("Train and validation counts", y.value_counts(), truth.value_counts())
stats = train.describe().T
stats["missing"] = train.isna().sum()
iqr = stats["75%"] - stats["25%"]
outside = (train < stats["25%"] - 1.5 * iqr) | (train > stats["75%"] + 1.5 * iqr)
stats["flags"] = outside.sum()
stats.loc["red", "flags"] = np.nan  # binary category
stats.to_csv("results/audit.csv")
print(stats[["missing", "flags"]])

# 1. Change only scaling within each pair (KNN keeps k = 7 here on purpose).
rows = {}
for name, model in [("KNN", KNeighborsClassifier(7)), ("SVM", SVC(random_state=42))]:
    for scale in [False, True]:
        fit = pipeline(model, scale).fit(train, y)
        rows[name + (" scaled" if scale else " raw")] = evaluate(fit, val, truth)
save("scaling", pd.DataFrame(rows).T, ["F1", "AUC"], ylabel="validation score")

# 2. Number of ANOVA-ranked inputs for logistic regression, chosen by fold AUC.
cv = StratifiedKFold(5, shuffle=True, random_state=42)
search = GridSearchCV(pipeline(LogisticRegression(random_state=42), select=True),
                      {"select__k": [2, 4, 6, 8, 10, 12]}, scoring="roc_auc",
                      cv=cv, return_train_score=True).fit(train, y)
res = search.cv_results_
selection = pd.DataFrame({"train": res["mean_train_score"],
                          "held-out": res["mean_test_score"],
                          "sd": res["std_test_score"]},
                         index=pd.Index(res["param_select__k"], name="inputs"))
save("selection", selection, ["train", "held-out"], True, "mean fold ROC-AUC")
six = pipeline(LogisticRegression(), select=True).fit(train, y)["select"]
print("Six highest F scores", list(train.columns[six.get_support()]))
print("Best number of inputs", search.best_params_)

# 3. Tune every model on the same five training folds with the same score.
grids = {
    "KNN": (pipeline(KNeighborsClassifier()),
            {"model__n_neighbors": [3, 7, 15, 31, 51]}),
    "SVM": (pipeline(SVC(random_state=42)), {"model__C": [0.1, 1, 10]}),
    "Logistic": (pipeline(LogisticRegression(random_state=42)),
                 {"model__C": [0.01, 0.1, 1, 10]}),
    "Tree": (pipeline(DecisionTreeClassifier(random_state=42), False),
             {"model__max_depth": [1, 2, 3, 4, 6, 10, 20]}),
    "Forest": (pipeline(RandomForestClassifier(n_estimators=200, random_state=42), False),
               {"model__min_samples_leaf": [1, 3, 5, 10]}),
}
searches, tuning = {}, {}
for name, (model, grid) in grids.items():
    searches[name] = GridSearchCV(model, grid, scoring="roc_auc", cv=cv,
                                  return_train_score=True).fit(train, y)
    res, i = searches[name].cv_results_, searches[name].best_index_
    tuning[name] = {"setting": str(searches[name].best_params_),
                    "train": res["mean_train_score"][i],
                    "held-out": res["mean_test_score"][i],
                    "sd": res["std_test_score"][i]}
    print(name, pd.DataFrame({"params": res["params"],
                              "train": res["mean_train_score"].round(4),
                              "fold AUC": res["mean_test_score"].round(4)}).to_string())
tuning = pd.DataFrame(tuning).T
tuning[["train", "held-out", "sd"]] = tuning[["train", "held-out", "sd"]].astype(float)
save("tuning", tuning, ["train", "held-out"], ylabel="mean fold ROC-AUC")

res = searches["Tree"].cv_results_
curve = pd.DataFrame({"train": res["mean_train_score"],
                      "held-out": res["mean_test_score"],
                      "sd": res["std_test_score"]},
                     index=pd.Index(res["param_model__max_depth"], name="depth"))
save("depth", curve, ["train", "held-out"], True, "mean fold ROC-AUC")

# 4. Compare tuned models on the validation set. Choose by mean fold AUC.
models = {"Dummy": pipeline(DummyClassifier(strategy="most_frequent"), False).fit(train, y)}
models.update({name: s.best_estimator_ for name, s in searches.items()})
table = pd.DataFrame({name: evaluate(fit, val, truth) for name, fit in models.items()}).T
save("validation", table, ["precision", "recall", "F1", "AUC"], ylabel="validation score")

plt.figure(figsize=(5, 5))
for (name, fit), color in zip(models.items(), COLORS):
    fpr, tpr, _ = roc_curve(truth, positive_score(fit, val))
    plt.plot(fpr, tpr, color=color, label=f"{name} {table.AUC[name]:.3f}")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Validation ROC")
plt.legend()
plt.tight_layout()
plt.savefig("results/roc.png", dpi=160)
plt.close()

k = searches["KNN"].best_params_["model__n_neighbors"]
knn = models["KNN"]
share = knn_scratch.vote_share(knn[:-1].transform(train), y.to_numpy(),
                               knn[:-1].transform(val), k)
guess = (share > 0.5).astype(int)
ref = knn.predict(val)
print("KNN k, agreement, scratch accuracy, sklearn accuracy, scratch AUC, sklearn AUC:",
      k, np.mean(guess == ref), accuracy_score(truth, guess), accuracy_score(truth, ref),
      roc_auc_score(truth, share), roc_auc_score(truth, knn.predict_proba(val)[:, 1]))

winner = tuning["held-out"].idxmax()
best = models[winner]
print("Winner by mean fold AUC:", winner)

sizes, fold_train, fold_val = learning_curve(
    best, train, y, cv=cv, scoring="roc_auc", train_sizes=np.linspace(0.1, 1, 6))
learning = pd.DataFrame({"train": fold_train.mean(axis=1),
                         "held-out": fold_val.mean(axis=1),
                         "sd": fold_val.std(axis=1)},
                        index=pd.Index(sizes, name="training rows"))
save("learning", learning, ["train", "held-out"], True, "mean fold ROC-AUC")

s = positive_score(best, val)
cost = best_cut(s, truth).rename("cost").rename_axis("threshold")
save("threshold", cost.to_frame(), ["cost"], True, "validation cost (FP + 5 FN)")
cut = cost.idxmin()
print(winner, cut, metrics(truth, s, s >= cut))

# How stable is the chosen cutoff? Repeat the search on resampled validation rows.
rng = np.random.default_rng(42)
t = truth.to_numpy()
draws = [best_cut(s[i], t[i]).idxmin()
         for i in (rng.integers(0, len(s), len(s)) for _ in range(200))]
print("Bootstrap cutoff 5th, 50th, 95th percentile:", np.percentile(draws, [5, 50, 95]))

with open("results/model.pkl", "wb") as file:
    pickle.dump(dict(model=best, name=winner, cut=cut, miss_cost=MISS_COST, defaults=train.median(),
                     low=train.min(), high=train.max()), file)

# 5. First use of holdout. Freeze the same model and cutoff for all copies.
rng = np.random.default_rng(42)
cols = train.columns.drop("red")
missing = test.copy()
missing[cols] = test[cols].mask(rng.random(test[cols].shape) < 0.2)
noise = test.copy()
noise[cols] += rng.normal(size=test[cols].shape) * train[cols].std().to_numpy() * 0.25
shift = test.copy()
shift["alcohol"] += train.alcohol.std()
rows = {}
for name, X in [("Clean", test), ("Missing", missing), ("Noise", noise), ("Shift", shift)]:
    s = positive_score(best, X)
    rows[name] = metrics(actual, s, s >= cut)
    if name == "Clean":
        errors = X.copy()
        errors["actual"] = actual
        errors["score"] = s
        errors[(s >= cut) != actual].to_csv("results/errors.csv")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(
            actual, (s >= cut).astype(int), display_labels=["below 7", "7 or more"],
            cmap="Blues", colorbar=False, ax=ax)
        plt.xlabel("Predicted (7 or more = refer)")
        plt.ylabel("Actual rating")
        plt.title(f"Holdout, {winner}, cutoff {cut:.3f}")
        plt.tight_layout()
        plt.savefig("results/confusion.png", dpi=160)
        plt.close()
save("robustness", pd.DataFrame(rows).T, ["precision", "recall", "F1", "AUC"], ylabel="holdout score")
