# Data dictionary

[UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis (2009). [Original study](https://doi.org/10.1016/j.dss.2009.05.016). The two semicolon-delimited files contain one wine sample per row. Input lab measurements are numeric. The app uses the same units.

|Column|Meaning|Unit or coding|
|---|---|---|
|fixed acidity|Nonvolatile acids expressed as tartaric acid|g/L|
|volatile acidity|Volatile acids expressed as acetic acid|g/L|
|citric acid|Citric acid concentration|g/L|
|residual sugar|Sugar remaining after fermentation|g/L|
|chlorides|Salt expressed as sodium chloride|g/L|
|free sulfur dioxide|Unbound sulfur dioxide|mg/L|
|total sulfur dioxide|Free and bound sulfur dioxide|mg/L|
|density|Mass per unit volume|g/mL|
|pH|Acidity on a logarithmic scale|unitless|
|sulphates|Sulphates expressed as potassium sulphate|g/L|
|alcohol|Alcohol by volume|% vol|
|red|Derived from filename|1 red, 0 white|
|quality|Sensory panel score, excluded from inputs|integer 0 to 10|
|y|Derived binary target|1 if quality ≥ 7, else 0|

The unlabeled index in errors.csv is the zero-based combined source row, red file first. The actual column is y and score is the positive-class model output.
