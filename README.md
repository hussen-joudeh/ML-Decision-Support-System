# Wine tasting shortlist

Machine Learning Decision Support System

|Item|Details|
|---|---|
|University|An-Najah National University|
|Department|Computer Engineering|
|Course|Data Mining|
|Instructor|Dr. Bashar Tahayna|
|Student 1|Hussein Mohammed Joudeh, ID 12341264|
|Student 2|Yamen Hisham Mashaqi, ID 12324229|

A winery technician enters lab measurements before sensory review. The app recommends a second tasting when a wine looks likely to score at least 7. A false positive uses panel time (1 unit). A false negative loses a promising candidate (5 units). These are illustrative opportunity costs. The threshold and rating definition are project choices.

[UCI Wine Quality](https://doi.org/10.24432/C56S3T) by Cortez et al. (2009), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original red and white CSVs are included unchanged. This dataset offers real pre-decision measurements in different units, an imbalanced target and a clear reason to investigate duplicates. See [dictionary](data/data_dictionary.md).

## Run from the project folder

Use Python 3.12. The tested interpreter was 3.12.14. Run every command from the project folder, the one containing app.py. In a terminal on Linux or macOS run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/test_knn.py
python src/experiments.py > results/run.txt
python -m streamlit run app.py
```

In Windows PowerShell run

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tests/test_knn.py
python src/experiments.py | Out-File -Encoding utf8 results/run.txt
python -m streamlit run app.py
```

The `Out-File -Encoding utf8` form keeps run.txt readable, because a plain `>` in Windows PowerShell 5.1 writes UTF-16. The test script prints "All KNN checks passed". The experiments take about one minute. Open the local address printed by Streamlit. The packaged model also allows launching after installation without retraining. Only load trusted pickle files. Running experiments replaces the generated CSVs, plots and model.

## Contents

|Path|What it holds|
|---|---|
|data/|Original UCI CSVs, unchanged, and the data dictionary|
|src/preprocessing.py|Loading, duplicate removal, splits and the shared pipeline|
|src/knn_scratch.py|NumPy KNN implemented from scratch|
|src/experiments.py|All experiments, model selection, cutoff and holdout evaluation|
|tests/test_knn.py|Checks of the NumPy KNN against hand examples and scikit-learn|
|app.py|Streamlit decision support application|
|results/|Generated tables, figures, run.txt and the trained model.pkl|
|report.pdf|Technical report|
|experiment_log.md|Experiments tried, including unsuccessful ones, and the decisions taken|

## Read in order

1. Read src/preprocessing.py. From 6,497 rows, keep 5,320 unique profiles. Hold out 20%, then reserve 25% of the remainder for validation. Stratification preserves the target mix. Seed 42 controls splits, shuffled folds, stochastic estimators and disturbances.
2. Follow the numbered sections in src/experiments.py and the short vote in src/knn_scratch.py. Every model is tuned on the same five training folds and the winner has the highest mean fold AUC. The cutoff uses validation. The frozen model scores the holdout and its copies only in section 5.
3. Compare results/run.txt with report.pdf and experiment_log.md. The app uses the stored column order, medians, pipeline and cutoff.

## AI-use disclosure

This project was prepared with substantial AI assistance.

- OpenAI Codex helped select the dataset, design the validation and cost assumptions, generate the Python implementation and Streamlit interface, run and debug the experiments, and draft the report and defense notes.
- Claude Code (Anthropic) was then used to audit the project, extend model tuning and the experiments, correct the NumPy KNN and the application, add the KNN tests, revise the report and documentation, and test the final package.

The reported metrics come from actual program runs. The authors are responsible for checking the results and explaining the submitted work.
