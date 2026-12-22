# Denim Fabric Wash Property Prediction
## Clean final modelling workflow

This notebook consolidates the necessary data preparation, model validation, final model fitting, model-package export, and single-fabric prediction workflow.

**Prediction targets:** Wash Weight, Wash Width, Stretch, and Growth.

**Model inputs:** 11 numerical construction/process variables and 2 categorical variables (Weave and Denting).

> The source notebook loaded 41 complete fabric records. This notebook checks the actual row count and reports any records excluded because required inputs or targets are missing. The nested cross-validation results are model-development estimates, not a substitute for independent production validation or laboratory wash testing.

## 1. Import libraries and set file locations

Place the original Excel workbook in the same folder as this notebook, or update `DATA_FILE` below.


```python
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import joblib
import sklearn

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)
pd.set_option("display.precision", 4)

DATA_FILE = Path("ORIGNAL DATA SET.xlsx")
SHEET_NAME = "ORIGNAL DATASET"
CLEAN_DATA_FILE = Path("Denim_Clean_Master_Dataset.xlsx")
MODEL_FILE = Path("denim_final_models.joblib")

RANDOM_STATE = 42

print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Working folder:", Path.cwd())
```

    Pandas: 2.0.3
    NumPy: 1.26.4
    Scikit-learn: 1.3.0
    Working folder: C:\Users\Ammar.Kamran
    

## 2. Load the original workbook

The original worksheet has a two-row heading structure: `S.NO` and `ARTICLE` are taken from the first row, while the remaining feature headings are taken from the second row. Fabric records begin on the third worksheet row.


```python
if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_FILE.resolve()}. "
        "Place the workbook beside this notebook or update DATA_FILE."
    )

raw = pd.read_excel(
    DATA_FILE,
    sheet_name=SHEET_NAME,
    header=None
)

headers = raw.iloc[0].tolist()
for col_index in range(2, raw.shape[1]):
    headers[col_index] = raw.iloc[1, col_index]

df = raw.iloc[2:].copy()
df.columns = headers
df = df.dropna(how="all").reset_index(drop=True)

print("Original data dimensions:", df.shape)
display(df.head())
```

    Original data dimensions: (76, 19)
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>S.NO</th>
      <th>ARTICLE</th>
      <th>Warp Count</th>
      <th>Weft Count</th>
      <th>Reed</th>
      <th>Reed Width</th>
      <th>Greige Width</th>
      <th>Greige Weight</th>
      <th>Width Contraction (%)</th>
      <th>Space Per Dent (%)</th>
      <th>EPI</th>
      <th>PPI</th>
      <th>Weave</th>
      <th>Denting</th>
      <th>Spandex Denier</th>
      <th>Wash Weight</th>
      <th>Wash Width</th>
      <th>Stretch</th>
      <th>Growth</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>AMX-53275-Y</td>
      <td>6</td>
      <td>9.5</td>
      <td>5.11</td>
      <td>70.5</td>
      <td>67.5</td>
      <td>10.15</td>
      <td>4.2553</td>
      <td>24.3026</td>
      <td>51.92</td>
      <td>44</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>35D</td>
      <td>14.28</td>
      <td>51.75</td>
      <td>23.2</td>
      <td>8.8</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>AMX-55804-A</td>
      <td>8</td>
      <td>9</td>
      <td>5.51</td>
      <td>75.45</td>
      <td>67.25</td>
      <td>9.85</td>
      <td>10.8681</td>
      <td>29.3126</td>
      <td>55.98</td>
      <td>46</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>40D</td>
      <td>15.66</td>
      <td>46.62</td>
      <td>42.4</td>
      <td>4.4</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>AMX-54868-I</td>
      <td>7</td>
      <td>11.25</td>
      <td>5.9</td>
      <td>68.86</td>
      <td>65.06</td>
      <td>9.85</td>
      <td>5.5184</td>
      <td>19.0832</td>
      <td>59.94</td>
      <td>48</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>40D</td>
      <td>14.13</td>
      <td>50.18</td>
      <td>23.2</td>
      <td>6</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>AMX-55719-A</td>
      <td>9</td>
      <td>18</td>
      <td>5.11</td>
      <td>85.29</td>
      <td>55.25</td>
      <td>8.55</td>
      <td>35.221</td>
      <td>38.1933</td>
      <td>51.92</td>
      <td>49</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>108D</td>
      <td>12.98</td>
      <td>42.93</td>
      <td>71.6</td>
      <td>6.4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>AMX-55708-A</td>
      <td>7.5</td>
      <td>12</td>
      <td>5.51</td>
      <td>73.74</td>
      <td>67.87</td>
      <td>8.9</td>
      <td>7.9604</td>
      <td>26.9943</td>
      <td>55.98</td>
      <td>46</td>
      <td>3/1 LHT</td>
      <td>4</td>
      <td>40D</td>
      <td>12.89</td>
      <td>52.06</td>
      <td>27.6</td>
      <td>5.2</td>
    </tr>
  </tbody>
</table>
</div>


## 3. Define variables and prepare the dataset

`Spandex Denier` is converted from text such as `40D` or `48.7D` into its numeric denier value. `Weave` and `Denting` remain categorical features.

Rows with missing required model inputs or target values are excluded from model development. No imputation is applied.


```python
identifier_cols = ["S.NO", "ARTICLE"]

numeric_input_cols = [
    "Warp Count",
    "Weft Count",
    "Reed",
    "Reed Width",
    "Greige Width",
    "Greige Weight",
    "Width Contraction (%)",
    "Space Per Dent (%)",
    "EPI",
    "PPI",
    "Spandex Denier Numeric"
]

categorical_cols = ["Weave", "Denting"]

target_cols = [
    "Wash Weight",
    "Wash Width",
    "Stretch",
    "Growth"
]

required_cols = identifier_cols + [
    "Warp Count", "Weft Count", "Reed", "Reed Width",
    "Greige Width", "Greige Weight", "Width Contraction (%)",
    "Space Per Dent (%)", "EPI", "PPI", "Weave", "Denting",
    "Spandex Denier"
] + target_cols

missing_columns = [col for col in required_cols if col not in df.columns]
if missing_columns:
    raise KeyError(f"Required columns missing from source workbook: {missing_columns}")

identifiers = df[identifier_cols].copy()

X = df[
    [
        "Warp Count", "Weft Count", "Reed", "Reed Width",
        "Greige Width", "Greige Weight", "Width Contraction (%)",
        "Space Per Dent (%)", "EPI", "PPI", "Weave", "Denting",
        "Spandex Denier"
    ]
].copy()

y = df[target_cols].copy()

# Extract numeric denier while retaining decimal values (e.g. 48.7D).
X["Spandex Denier Numeric"] = (
    X["Spandex Denier"]
    .astype("string")
    .str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    .astype(float)
)
X = X.drop(columns=["Spandex Denier"])

# Convert numerical features and targets to numeric values.
for col in numeric_input_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

for col in target_cols:
    y[col] = pd.to_numeric(y[col], errors="coerce")

# Clean categorical text without converting missing values into the word "nan".
for col in categorical_cols:
    X[col] = X[col].astype("string").str.strip()
    X[col] = X[col].replace("", pd.NA)

# Retain only rows with complete identifiers, inputs, and targets.
valid_rows = (
    identifiers.notna().all(axis=1)
    & X.notna().all(axis=1)
    & y.notna().all(axis=1)
)

excluded_count = int((~valid_rows).sum())
if excluded_count:
    print(f"Excluding {excluded_count} row(s) with missing/invalid required data.")

identifiers = identifiers.loc[valid_rows].reset_index(drop=True)
X = X.loc[valid_rows].reset_index(drop=True)
y = y.loc[valid_rows].reset_index(drop=True)

print("Usable fabric records:", len(X))
print("Input shape:", X.shape)
print("Target shape:", y.shape)
print("Duplicate ARTICLE identifiers:", identifiers["ARTICLE"].duplicated().sum())

if len(X) < 12:
    raise ValueError("Too few complete records for the configured cross-validation workflow.")

display(X.head())
display(y.head())
```

    Usable fabric records: 76
    Input shape: (76, 13)
    Target shape: (76, 4)
    Duplicate ARTICLE identifiers: 0
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Warp Count</th>
      <th>Weft Count</th>
      <th>Reed</th>
      <th>Reed Width</th>
      <th>Greige Width</th>
      <th>Greige Weight</th>
      <th>Width Contraction (%)</th>
      <th>Space Per Dent (%)</th>
      <th>EPI</th>
      <th>PPI</th>
      <th>Weave</th>
      <th>Denting</th>
      <th>Spandex Denier Numeric</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>6.0</td>
      <td>9.50</td>
      <td>5.11</td>
      <td>70.50</td>
      <td>67.50</td>
      <td>10.15</td>
      <td>4.2553</td>
      <td>24.3026</td>
      <td>51.92</td>
      <td>44</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>35.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>8.0</td>
      <td>9.00</td>
      <td>5.51</td>
      <td>75.45</td>
      <td>67.25</td>
      <td>9.85</td>
      <td>10.8681</td>
      <td>29.3126</td>
      <td>55.98</td>
      <td>46</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>40.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>7.0</td>
      <td>11.25</td>
      <td>5.90</td>
      <td>68.86</td>
      <td>65.06</td>
      <td>9.85</td>
      <td>5.5184</td>
      <td>19.0832</td>
      <td>59.94</td>
      <td>48</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>40.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>9.0</td>
      <td>18.00</td>
      <td>5.11</td>
      <td>85.29</td>
      <td>55.25</td>
      <td>8.55</td>
      <td>35.2210</td>
      <td>38.1933</td>
      <td>51.92</td>
      <td>49</td>
      <td>3/1 RHT</td>
      <td>4</td>
      <td>108.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>7.5</td>
      <td>12.00</td>
      <td>5.51</td>
      <td>73.74</td>
      <td>67.87</td>
      <td>8.90</td>
      <td>7.9604</td>
      <td>26.9943</td>
      <td>55.98</td>
      <td>46</td>
      <td>3/1 LHT</td>
      <td>4</td>
      <td>40.0</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Wash Weight</th>
      <th>Wash Width</th>
      <th>Stretch</th>
      <th>Growth</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>14.28</td>
      <td>51.75</td>
      <td>23.2</td>
      <td>8.8</td>
    </tr>
    <tr>
      <th>1</th>
      <td>15.66</td>
      <td>46.62</td>
      <td>42.4</td>
      <td>4.4</td>
    </tr>
    <tr>
      <th>2</th>
      <td>14.13</td>
      <td>50.18</td>
      <td>23.2</td>
      <td>6.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>12.98</td>
      <td>42.93</td>
      <td>71.6</td>
      <td>6.4</td>
    </tr>
    <tr>
      <th>4</th>
      <td>12.89</td>
      <td>52.06</td>
      <td>27.6</td>
      <td>5.2</td>
    </tr>
  </tbody>
</table>
</div>


## 4. Validate and export the clean master dataset


```python
print("Numerical input summary:")
display(X[numeric_input_cols].describe().T.round(3))

print("Categorical values:")
for col in categorical_cols:
    print(f"{col}: {sorted(X[col].dropna().unique().tolist())}")

print("Target summary:")
display(y.describe().T.round(3))

clean_data = pd.concat([identifiers, X, y], axis=1)
clean_data.to_excel(CLEAN_DATA_FILE, index=False)

print(f"Clean dataset exported to: {CLEAN_DATA_FILE.resolve()}")
```

    Numerical input summary:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Warp Count</th>
      <td>76.0</td>
      <td>9.195</td>
      <td>3.076</td>
      <td>6.000</td>
      <td>7.000</td>
      <td>8.250</td>
      <td>10.000</td>
      <td>20.000</td>
    </tr>
    <tr>
      <th>Weft Count</th>
      <td>76.0</td>
      <td>12.480</td>
      <td>3.150</td>
      <td>7.000</td>
      <td>10.000</td>
      <td>12.000</td>
      <td>16.000</td>
      <td>20.000</td>
    </tr>
    <tr>
      <th>Reed</th>
      <td>76.0</td>
      <td>6.129</td>
      <td>2.486</td>
      <td>4.000</td>
      <td>5.110</td>
      <td>5.510</td>
      <td>6.220</td>
      <td>20.000</td>
    </tr>
    <tr>
      <th>Reed Width</th>
      <td>76.0</td>
      <td>74.362</td>
      <td>5.521</td>
      <td>66.300</td>
      <td>70.500</td>
      <td>73.870</td>
      <td>74.090</td>
      <td>86.450</td>
    </tr>
    <tr>
      <th>Greige Width</th>
      <td>76.0</td>
      <td>64.912</td>
      <td>3.793</td>
      <td>55.250</td>
      <td>62.855</td>
      <td>65.310</td>
      <td>67.358</td>
      <td>73.870</td>
    </tr>
    <tr>
      <th>Greige Weight</th>
      <td>76.0</td>
      <td>8.748</td>
      <td>1.053</td>
      <td>6.630</td>
      <td>7.925</td>
      <td>8.700</td>
      <td>9.432</td>
      <td>11.000</td>
    </tr>
    <tr>
      <th>Width Contraction (%)</th>
      <td>76.0</td>
      <td>12.395</td>
      <td>6.306</td>
      <td>4.255</td>
      <td>7.506</td>
      <td>10.497</td>
      <td>15.947</td>
      <td>35.221</td>
    </tr>
    <tr>
      <th>Space Per Dent (%)</th>
      <td>76.0</td>
      <td>28.722</td>
      <td>6.869</td>
      <td>9.286</td>
      <td>24.420</td>
      <td>28.975</td>
      <td>34.444</td>
      <td>43.070</td>
    </tr>
    <tr>
      <th>EPI</th>
      <td>76.0</td>
      <td>59.992</td>
      <td>12.033</td>
      <td>40.640</td>
      <td>51.920</td>
      <td>58.940</td>
      <td>63.200</td>
      <td>101.600</td>
    </tr>
    <tr>
      <th>PPI</th>
      <td>76.0</td>
      <td>46.105</td>
      <td>4.390</td>
      <td>39.000</td>
      <td>43.000</td>
      <td>46.000</td>
      <td>48.000</td>
      <td>60.000</td>
    </tr>
    <tr>
      <th>Spandex Denier Numeric</th>
      <td>76.0</td>
      <td>56.568</td>
      <td>27.490</td>
      <td>30.000</td>
      <td>40.000</td>
      <td>40.000</td>
      <td>70.000</td>
      <td>170.000</td>
    </tr>
  </tbody>
</table>
</div>


    Categorical values:
    Weave: ['3/1 LHT', '3/1 RHT', '4/1 Z SATIN', '4/2 LHT', '6/2 RHT', 'CAVALRY LHT', 'DOBBY']
    Denting: ['2', '4', '5']
    Target summary:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>count</th>
      <th>mean</th>
      <th>std</th>
      <th>min</th>
      <th>25%</th>
      <th>50%</th>
      <th>75%</th>
      <th>max</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Wash Weight</th>
      <td>76.0</td>
      <td>14.306</td>
      <td>1.263</td>
      <td>11.77</td>
      <td>13.458</td>
      <td>14.14</td>
      <td>15.002</td>
      <td>17.99</td>
    </tr>
    <tr>
      <th>Wash Width</th>
      <td>76.0</td>
      <td>44.764</td>
      <td>5.915</td>
      <td>31.43</td>
      <td>39.822</td>
      <td>44.87</td>
      <td>49.795</td>
      <td>54.68</td>
    </tr>
    <tr>
      <th>Stretch</th>
      <td>76.0</td>
      <td>47.456</td>
      <td>23.108</td>
      <td>8.00</td>
      <td>27.600</td>
      <td>46.00</td>
      <td>63.900</td>
      <td>114.40</td>
    </tr>
    <tr>
      <th>Growth</th>
      <td>76.0</td>
      <td>6.195</td>
      <td>2.314</td>
      <td>1.60</td>
      <td>4.700</td>
      <td>6.00</td>
      <td>7.300</td>
      <td>14.40</td>
    </tr>
  </tbody>
</table>
</div>


    Clean dataset exported to: C:\Users\Ammar.Kamran\Denim_Clean_Master_Dataset.xlsx
    

## 5. Define preprocessing pipelines and candidate algorithms

Numerical features are standardized for Ridge and SVR. Tree-based models use numerical features without scaling. Categorical features are one-hot encoded, with unseen categories safely ignored during prediction.


```python
def make_one_hot_encoder():
    # Compatibility with both newer and older scikit-learn versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


tree_preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_input_cols),
        ("cat", make_one_hot_encoder(), categorical_cols)
    ],
    remainder="drop"
)

scaled_preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_input_cols),
        ("cat", make_one_hot_encoder(), categorical_cols)
    ],
    remainder="drop"
)

model_configs = {
    "Random Forest": {
        "pipeline": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("model", RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1
            ))
        ]),
        "params": {
            "model__n_estimators": [200, 500],
            "model__max_depth": [None, 3, 5],
            "model__min_samples_leaf": [1, 2]
        }
    },

    "Extra Trees": {
        "pipeline": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("model", ExtraTreesRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1
            ))
        ]),
        "params": {
            "model__n_estimators": [200, 500],
            "model__max_depth": [None, 3, 5],
            "model__min_samples_leaf": [1, 2]
        }
    },

    "SVR": {
        "pipeline": Pipeline([
            ("preprocessor", scaled_preprocessor),
            ("model", TransformedTargetRegressor(
                regressor=SVR(kernel="rbf"),
                transformer=StandardScaler()
            ))
        ]),
        "params": {
            "model__regressor__C": [0.1, 1, 10],
            "model__regressor__epsilon": [0.1, 0.2],
            "model__regressor__gamma": ["scale", "auto"]
        }
    },

    "Ridge": {
        "pipeline": Pipeline([
            ("preprocessor", scaled_preprocessor),
            ("model", TransformedTargetRegressor(
                regressor=Ridge(),
                transformer=StandardScaler()
            ))
        ]),
        "params": {
            "model__regressor__alpha": [0.01, 0.1, 1, 10, 100]
        }
    }
}

print("Candidate algorithms:", list(model_configs))
```

    Candidate algorithms: ['Random Forest', 'Extra Trees', 'SVR', 'Ridge']
    

## 6. Nested cross-validation for model evaluation

The outer 4-fold loop estimates performance on held-out folds. Within each outer training fold, the inner 3-fold grid search selects hyperparameters. This keeps the outer validation fold separate from hyperparameter selection.

The reported pooled out-of-fold metrics are estimates from the available dataset; with a small dataset, they should be interpreted cautiously.


```python
outer_cv = KFold(n_splits=4, shuffle=True, random_state=42)
inner_cv = KFold(n_splits=3, shuffle=True, random_state=123)

nested_fold_results = []
nested_oof = {
    target: {
        model_name: np.full(len(X), np.nan)
        for model_name in model_configs
    }
    for target in target_cols
}

for target in target_cols:
    print(f"\n{'=' * 60}\nTARGET: {target}\n{'=' * 60}")

    y_target = y[target]

    for fold, (train_idx, valid_idx) in enumerate(outer_cv.split(X), start=1):
        X_outer_train = X.iloc[train_idx]
        X_outer_valid = X.iloc[valid_idx]
        y_outer_train = y_target.iloc[train_idx]
        y_outer_valid = y_target.iloc[valid_idx]

        for model_name, config in model_configs.items():
            search = GridSearchCV(
                estimator=clone(config["pipeline"]),
                param_grid=config["params"],
                scoring="neg_mean_absolute_error",
                cv=inner_cv,
                n_jobs=-1,
                refit=True,
                error_score="raise"
            )

            search.fit(X_outer_train, y_outer_train)
            predictions = search.best_estimator_.predict(X_outer_valid)
            nested_oof[target][model_name][valid_idx] = predictions

            nested_fold_results.append({
                "Target": target,
                "Model": model_name,
                "Fold": fold,
                "R2": r2_score(y_outer_valid, predictions),
                "MAE": mean_absolute_error(y_outer_valid, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_outer_valid, predictions))
            })

print("\nNested cross-validation completed.")
```

    
    ============================================================
    TARGET: Wash Weight
    ============================================================
    
    ============================================================
    TARGET: Wash Width
    ============================================================
    
    ============================================================
    TARGET: Stretch
    ============================================================
    
    ============================================================
    TARGET: Growth
    ============================================================
    
    Nested cross-validation completed.
    

## 7. Summarize nested cross-validation performance


```python
nested_fold_df = pd.DataFrame(nested_fold_results)

pooled_results = []
for target in target_cols:
    actual = y[target].to_numpy()

    for model_name in model_configs:
        predicted = nested_oof[target][model_name]

        if np.isnan(predicted).any():
            raise RuntimeError(f"Missing out-of-fold predictions for {target} / {model_name}.")

        pooled_results.append({
            "Target": target,
            "Model": model_name,
            "R2": r2_score(actual, predicted),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted))
        })

pooled_results_df = pd.DataFrame(pooled_results).sort_values(
    ["Target", "MAE"]
).reset_index(drop=True)

fold_summary_df = (
    nested_fold_df
    .groupby(["Target", "Model"])[["R2", "MAE", "RMSE"]]
    .agg(["mean", "std"])
    .round(4)
)

display(pooled_results_df.round(4))
display(fold_summary_df)

pooled_results_df.to_excel("Nested_CV_Pooled_Results.xlsx", index=False)
nested_fold_df.to_excel("Nested_CV_Fold_Results.xlsx", index=False)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Target</th>
      <th>Model</th>
      <th>R2</th>
      <th>MAE</th>
      <th>RMSE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Growth</td>
      <td>Random Forest</td>
      <td>0.3143</td>
      <td>1.3177</td>
      <td>1.9038</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Growth</td>
      <td>SVR</td>
      <td>0.2540</td>
      <td>1.4887</td>
      <td>1.9858</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Growth</td>
      <td>Ridge</td>
      <td>0.1782</td>
      <td>1.4910</td>
      <td>2.0842</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Growth</td>
      <td>Extra Trees</td>
      <td>0.1421</td>
      <td>1.5650</td>
      <td>2.1295</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Stretch</td>
      <td>SVR</td>
      <td>0.7437</td>
      <td>7.6188</td>
      <td>11.6212</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Stretch</td>
      <td>Random Forest</td>
      <td>0.6922</td>
      <td>8.3584</td>
      <td>12.7356</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Stretch</td>
      <td>Ridge</td>
      <td>0.7607</td>
      <td>8.4307</td>
      <td>11.2297</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Stretch</td>
      <td>Extra Trees</td>
      <td>0.7074</td>
      <td>8.6487</td>
      <td>12.4177</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Wash Weight</td>
      <td>Extra Trees</td>
      <td>0.4304</td>
      <td>0.6315</td>
      <td>0.9471</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Wash Weight</td>
      <td>SVR</td>
      <td>0.4497</td>
      <td>0.6692</td>
      <td>0.9309</td>
    </tr>
    <tr>
      <th>10</th>
      <td>Wash Weight</td>
      <td>Random Forest</td>
      <td>0.3957</td>
      <td>0.7324</td>
      <td>0.9755</td>
    </tr>
    <tr>
      <th>11</th>
      <td>Wash Weight</td>
      <td>Ridge</td>
      <td>0.3983</td>
      <td>0.7441</td>
      <td>0.9734</td>
    </tr>
    <tr>
      <th>12</th>
      <td>Wash Width</td>
      <td>SVR</td>
      <td>0.8209</td>
      <td>1.9587</td>
      <td>2.4867</td>
    </tr>
    <tr>
      <th>13</th>
      <td>Wash Width</td>
      <td>Extra Trees</td>
      <td>0.8013</td>
      <td>2.0258</td>
      <td>2.6190</td>
    </tr>
    <tr>
      <th>14</th>
      <td>Wash Width</td>
      <td>Random Forest</td>
      <td>0.7740</td>
      <td>2.1099</td>
      <td>2.7937</td>
    </tr>
    <tr>
      <th>15</th>
      <td>Wash Width</td>
      <td>Ridge</td>
      <td>0.7813</td>
      <td>2.1908</td>
      <td>2.7480</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead tr th {
        text-align: left;
    }

    .dataframe thead tr:last-of-type th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr>
      <th></th>
      <th></th>
      <th colspan="2" halign="left">R2</th>
      <th colspan="2" halign="left">MAE</th>
      <th colspan="2" halign="left">RMSE</th>
    </tr>
    <tr>
      <th></th>
      <th></th>
      <th>mean</th>
      <th>std</th>
      <th>mean</th>
      <th>std</th>
      <th>mean</th>
      <th>std</th>
    </tr>
    <tr>
      <th>Target</th>
      <th>Model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="4" valign="top">Growth</th>
      <th>Extra Trees</th>
      <td>0.1022</td>
      <td>0.0894</td>
      <td>1.5650</td>
      <td>0.2380</td>
      <td>2.1170</td>
      <td>0.2652</td>
    </tr>
    <tr>
      <th>Random Forest</th>
      <td>0.2890</td>
      <td>0.0786</td>
      <td>1.3177</td>
      <td>0.2424</td>
      <td>1.8875</td>
      <td>0.2870</td>
    </tr>
    <tr>
      <th>Ridge</th>
      <td>0.1524</td>
      <td>0.1174</td>
      <td>1.4910</td>
      <td>0.3278</td>
      <td>2.0631</td>
      <td>0.3420</td>
    </tr>
    <tr>
      <th>SVR</th>
      <td>0.2046</td>
      <td>0.1973</td>
      <td>1.4887</td>
      <td>0.2345</td>
      <td>1.9726</td>
      <td>0.2641</td>
    </tr>
    <tr>
      <th rowspan="4" valign="top">Stretch</th>
      <th>Extra Trees</th>
      <td>0.6808</td>
      <td>0.1226</td>
      <td>8.6487</td>
      <td>1.2162</td>
      <td>12.3076</td>
      <td>1.9048</td>
    </tr>
    <tr>
      <th>Random Forest</th>
      <td>0.6711</td>
      <td>0.0950</td>
      <td>8.3584</td>
      <td>1.0036</td>
      <td>12.6397</td>
      <td>1.8012</td>
    </tr>
    <tr>
      <th>Ridge</th>
      <td>0.7273</td>
      <td>0.1542</td>
      <td>8.4307</td>
      <td>1.0264</td>
      <td>11.1010</td>
      <td>1.9570</td>
    </tr>
    <tr>
      <th>SVR</th>
      <td>0.7239</td>
      <td>0.1183</td>
      <td>7.6188</td>
      <td>0.9226</td>
      <td>11.4473</td>
      <td>2.3129</td>
    </tr>
    <tr>
      <th rowspan="4" valign="top">Wash Weight</th>
      <th>Extra Trees</th>
      <td>0.4321</td>
      <td>0.2776</td>
      <td>0.6315</td>
      <td>0.1293</td>
      <td>0.9144</td>
      <td>0.2850</td>
    </tr>
    <tr>
      <th>Random Forest</th>
      <td>0.3902</td>
      <td>0.1661</td>
      <td>0.7324</td>
      <td>0.1382</td>
      <td>0.9609</td>
      <td>0.1940</td>
    </tr>
    <tr>
      <th>Ridge</th>
      <td>0.3699</td>
      <td>0.2044</td>
      <td>0.7441</td>
      <td>0.1280</td>
      <td>0.9642</td>
      <td>0.1539</td>
    </tr>
    <tr>
      <th>SVR</th>
      <td>0.4340</td>
      <td>0.2034</td>
      <td>0.6692</td>
      <td>0.1453</td>
      <td>0.9137</td>
      <td>0.2053</td>
    </tr>
    <tr>
      <th rowspan="4" valign="top">Wash Width</th>
      <th>Extra Trees</th>
      <td>0.7818</td>
      <td>0.0791</td>
      <td>2.0258</td>
      <td>0.1657</td>
      <td>2.6112</td>
      <td>0.2321</td>
    </tr>
    <tr>
      <th>Random Forest</th>
      <td>0.7471</td>
      <td>0.1283</td>
      <td>2.1099</td>
      <td>0.2597</td>
      <td>2.7647</td>
      <td>0.4641</td>
    </tr>
    <tr>
      <th>Ridge</th>
      <td>0.7516</td>
      <td>0.1129</td>
      <td>2.1908</td>
      <td>0.1764</td>
      <td>2.7411</td>
      <td>0.2248</td>
    </tr>
    <tr>
      <th>SVR</th>
      <td>0.7970</td>
      <td>0.0895</td>
      <td>1.9587</td>
      <td>0.1699</td>
      <td>2.4844</td>
      <td>0.1225</td>
    </tr>
  </tbody>
</table>
</div>


## 8. Fit the final target-specific models and tune their hyperparameters

The final model choices below follow the final target-specific search in the supplied notebook:

- Wash Weight — Ridge
- Wash Width — SVR
- Stretch — Ridge
- Growth — SVR, compared against Extra Trees

Grid search is run on the complete usable dataset to obtain the final fitted estimators for deployment. The nested cross-validation results above remain the separate performance-estimation exercise.


```python
final_model_candidates = {
    "Wash Weight": ["Ridge"],
    "Wash Width": ["SVR"],
    "Stretch": ["Ridge"],
    "Growth": ["SVR", "Extra Trees"]
}

final_models = {}
final_search_rows = []

final_cv = KFold(n_splits=4, shuffle=True, random_state=42)

for target, candidate_names in final_model_candidates.items():
    print(f"\n{'=' * 60}\nFINAL TARGET: {target}\n{'=' * 60}")

    best_search = None
    best_mae = float("inf")
    best_name = None

    for model_name in candidate_names:
        config = model_configs[model_name]

        search = GridSearchCV(
            estimator=clone(config["pipeline"]),
            param_grid=config["params"],
            scoring="neg_mean_absolute_error",
            cv=final_cv,
            n_jobs=-1,
            refit=True,
            error_score="raise"
        )

        search.fit(X, y[target])
        cv_mae = -search.best_score_

        final_search_rows.append({
            "Target": target,
            "Model": model_name,
            "CV MAE": cv_mae,
            "Best Parameters": search.best_params_
        })

        print(model_name, "| CV MAE:", round(cv_mae, 4))
        print("Best parameters:", search.best_params_)

        if cv_mae < best_mae:
            best_mae = cv_mae
            best_search = search
            best_name = model_name

    final_models[target] = best_search.best_estimator_
    print("Selected:", best_name, "| CV MAE:", round(best_mae, 4))

final_search_results_df = pd.DataFrame(final_search_rows)
display(final_search_results_df)
```

    
    ============================================================
    FINAL TARGET: Wash Weight
    ============================================================
    Ridge | CV MAE: 0.6978
    Best parameters: {'model__regressor__alpha': 1}
    Selected: Ridge | CV MAE: 0.6978
    
    ============================================================
    FINAL TARGET: Wash Width
    ============================================================
    SVR | CV MAE: 1.8908
    Best parameters: {'model__regressor__C': 1, 'model__regressor__epsilon': 0.1, 'model__regressor__gamma': 'scale'}
    Selected: SVR | CV MAE: 1.8908
    
    ============================================================
    FINAL TARGET: Stretch
    ============================================================
    Ridge | CV MAE: 8.1491
    Best parameters: {'model__regressor__alpha': 1}
    Selected: Ridge | CV MAE: 8.1491
    
    ============================================================
    FINAL TARGET: Growth
    ============================================================
    SVR | CV MAE: 1.4381
    Best parameters: {'model__regressor__C': 10, 'model__regressor__epsilon': 0.2, 'model__regressor__gamma': 'auto'}
    Extra Trees | CV MAE: 1.497
    Best parameters: {'model__max_depth': None, 'model__min_samples_leaf': 2, 'model__n_estimators': 500}
    Selected: SVR | CV MAE: 1.4381
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Target</th>
      <th>Model</th>
      <th>CV MAE</th>
      <th>Best Parameters</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Wash Weight</td>
      <td>Ridge</td>
      <td>0.6978</td>
      <td>{'model__regressor__alpha': 1}</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Wash Width</td>
      <td>SVR</td>
      <td>1.8908</td>
      <td>{'model__regressor__C': 1, 'model__regressor__...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Stretch</td>
      <td>Ridge</td>
      <td>8.1491</td>
      <td>{'model__regressor__alpha': 1}</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Growth</td>
      <td>SVR</td>
      <td>1.4381</td>
      <td>{'model__regressor__C': 10, 'model__regressor_...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Growth</td>
      <td>Extra Trees</td>
      <td>1.4970</td>
      <td>{'model__max_depth': None, 'model__min_samples...</td>
    </tr>
  </tbody>
</table>
</div>


## 9. Save the final model package for the prediction application

The bundle contains the fitted models, feature order, numerical and categorical feature names, target names, training ranges, and observed training categories. The Streamlit application can load this single file.


```python
training_ranges = X[numeric_input_cols].agg(["min", "max"])

training_categories = {
    col: sorted(X[col].dropna().astype(str).unique().tolist())
    for col in categorical_cols
}

model_bundle = {
    "models": final_models,
    "input_columns": numeric_input_cols + categorical_cols,
    "numeric_columns": numeric_input_cols,
    "categorical_columns": categorical_cols,
    "target_columns": target_cols,
    "training_ranges": training_ranges,
    "training_categories": training_categories
}

joblib.dump(model_bundle, MODEL_FILE)

print(f"Model package saved: {MODEL_FILE.resolve()}")
print("Saved model targets:", list(final_models.keys()))
```

    Model package saved: C:\Users\Ammar.Kamran\denim_final_models.joblib
    Saved model targets: ['Wash Weight', 'Wash Width', 'Stretch', 'Growth']
    

## 10. Load the saved package and define a reusable prediction function

The function accepts one fabric construction as a dictionary. It checks individual numerical ranges and categorical values against the training data, then returns predictions and any warnings.


```python
loaded_bundle = joblib.load(MODEL_FILE)

loaded_models = loaded_bundle["models"]
input_columns = loaded_bundle["input_columns"]
numeric_columns = loaded_bundle["numeric_columns"]
categorical_columns = loaded_bundle["categorical_columns"]
target_columns = loaded_bundle["target_columns"]
training_ranges = loaded_bundle["training_ranges"]
training_categories = loaded_bundle["training_categories"]


def predict_new_denim(input_data):
    """
    Predict wash properties for one fabric construction.

    input_data must contain all 11 numerical and 2 categorical
    input fields using the exact names in input_columns.
    """
    missing = [col for col in input_columns if col not in input_data]
    extra = [col for col in input_data if col not in input_columns]

    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    if extra:
        warnings.warn(f"Extra input fields will be ignored: {extra}")

    new_fabric = pd.DataFrame(
        [{col: input_data[col] for col in input_columns}],
        columns=input_columns
    )

    for col in numeric_columns:
        new_fabric[col] = pd.to_numeric(new_fabric[col], errors="raise")

    for col in categorical_columns:
        new_fabric[col] = new_fabric[col].astype(str).str.strip()

    range_warnings = []
    for col in numeric_columns:
        value = float(new_fabric.loc[0, col])
        minimum = float(training_ranges.loc["min", col])
        maximum = float(training_ranges.loc["max", col])

        if value < minimum or value > maximum:
            range_warnings.append(
                f"{col}: {value} is outside the training range "
                f"({minimum} to {maximum})."
            )

    category_warnings = []
    for col in categorical_columns:
        value = str(new_fabric.loc[0, col])
        if value not in training_categories[col]:
            category_warnings.append(
                f"{col}: '{value}' was not present in the training data."
            )

    predictions = {}
    for target in target_columns:
        predictions[target] = float(
            loaded_models[target].predict(new_fabric)[0]
        )

    prediction_table = pd.DataFrame({
        "Wash Property": target_columns,
        "Predicted Value": [predictions[target] for target in target_columns]
    })

    return prediction_table, range_warnings, category_warnings


print("Model package loaded and prediction function is ready.")
```

    Model package loaded and prediction function is ready.
    

## 11. Example prediction template

Replace the example values with a real fabric construction before running. The numerical inputs should use the same units and definitions as the training dataset.


```python
# Example structure only — replace every value with the construction to be tested.
example_fabric = {
    "Warp Count": 7.0,
    "Weft Count": 7.0,
    "Reed": 5.11,
    "Reed Width": 70.5,
    "Greige Width": 65.25,
    "Greige Weight": 10.91,
    "Width Contraction (%)": 7.446,
    "Space Per Dent (%)": 29.917,
    "EPI": 51.92,
    "PPI": 44,
    "Spandex Denier Numeric": 40.0,
    "Weave": "3/1 RHT",
    "Denting": "4"
}

# Uncomment to run:
# predictions, range_warnings, category_warnings = predict_new_denim(example_fabric)
# display(predictions)
# print("Range warnings:", range_warnings)
# print("Category warnings:", category_warnings)
```

## 12. Final notes

- `denim_final_models.joblib` is the model package required by the Streamlit application.
- Keep the model package and the application's `app.py` in the locations expected by the application.
- If the source data changes, rerun the notebook from the beginning and regenerate the model package.
- Predictions are estimates based on the available historical constructions. Confirm new developments through the applicable physical wash-testing and approval process.
