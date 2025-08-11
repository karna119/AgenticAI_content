import nbformat as nbf


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()

    md_intro = nbf.v4.new_markdown_cell(
        """
## Data Preprocessing and Statistical Analysis Pipeline

This notebook implements a comprehensive preprocessing and statistical analysis workflow for datasets with missing values, mixed data types, and outliers.

### Objectives
- Load and explore data; summarize schema and missingness
- Impute missing values (mean, median, KNN for numerics; most-frequent/constant for categoricals)
- Encode categorical variables (One-Hot nominal; Ordinal for ordered features)
- Scale numerics (Standard, Min-Max, Robust)
- Detect and cap outliers (IQR-based)
- Compute descriptive statistics before/after preprocessing
- Assemble reproducible pipelines and export processed data
        """.strip()
    )

    code_setup = nbf.v4.new_code_cell(
        """
# Setup
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin

import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
print('pandas', pd.__version__)
        """.strip()
    )

    md_loading = nbf.v4.new_markdown_cell(
        """
### 1) Data loading strategy

This notebook tries to load a dataset at `data/input.csv`. If not found, it generates a semi-realistic synthetic dataset with:
- Numeric variables with missing values and outliers
- Categorical variables including nominal and ordinal examples

You can replace the input path or point to your own dataset (CSV/Parquet).
        """.strip()
    )

    code_loading = nbf.v4.new_code_cell(
        """
# 2) Load dataset (or synthetic fallback)
DATA_DIR = Path('/workspace/data')
DATA_DIR.mkdir(parents=True, exist_ok=True)
INPUT_PATH = DATA_DIR / 'input.csv'


def generate_synthetic_dataset(n_samples: int = 800, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    # Numeric features
    age = rng.normal(40, 12, size=n_samples).round(0)
    income = rng.lognormal(mean=10.5, sigma=0.5, size=n_samples)
    spend_score = rng.normal(50, 15, size=n_samples)
    tenure = rng.integers(1, 240, size=n_samples)

    # Outliers
    outlier_idx = rng.choice(n_samples, size=max(5, n_samples // 50), replace=False)
    income[outlier_idx] *= 5
    spend_score[outlier_idx] += 100

    # Categoricals
    gender = rng.choice(['Male', 'Female', 'Other'], size=n_samples, p=[0.49, 0.49, 0.02])
    city = rng.choice(['NYC', 'SF', 'LA', 'CHI', 'SEA', 'DAL'], size=n_samples)
    segment = rng.choice(['Low', 'Medium', 'High'], size=n_samples, p=[0.3, 0.5, 0.2])

    df = pd.DataFrame({
        'age': age,
        'income': income,
        'spend_score': spend_score,
        'tenure_months': tenure,
        'gender': gender,
        'city': city,
        'segment': segment,
    })

    # Missingness
    for col in ['age', 'income', 'spend_score', 'tenure_months']:
        mask = rng.random(n_samples) < 0.08
        df.loc[mask, col] = np.nan
    for col in ['gender', 'city', 'segment']:
        mask = rng.random(n_samples) < 0.05
        df.loc[mask, col] = np.nan

    return df


if INPUT_PATH.exists():
    df_raw = pd.read_csv(INPUT_PATH)
    source = f'Read from {INPUT_PATH}'
else:
    df_raw = generate_synthetic_dataset()
    source = 'Generated synthetic dataset (fallback)'

print(source)
df_raw.head()
        """.strip()
    )

    md_eda = nbf.v4.new_markdown_cell(
        """
### 3) Initial exploration and schema inference

We inspect shape, dtypes, missingness, and basic stats. We also auto-infer candidate numeric and categorical columns; you can override if needed.
        """.strip()
    )

    code_eda = nbf.v4.new_code_cell(
        """
# 3a) EDA: shape, dtypes, missingness, basic stats
print('Source:', source)
print('Shape:', df_raw.shape)
print('\nDtypes:')
print(df_raw.dtypes)

print('\nMissingness per column (%):')
print((df_raw.isna().mean() * 100).sort_values(ascending=False).round(2))

print('\nNumeric describe:')
print(df_raw.describe(include=[np.number]).T)

print('\nCategorical value counts (top 5):')
for col in df_raw.select_dtypes(include=['object', 'category']).columns:
    print(f'\n{col}:')
    print(df_raw[col].value_counts(dropna=False).head(5))
        """.strip()
    )

    md_feature_typing = nbf.v4.new_markdown_cell(
        """
### 4) Feature typing (numeric, nominal categorical, ordinal categorical)

We infer numeric and categorical columns. If an ordinal feature like `segment` exists, we encode its order.
        """.strip()
    )

    code_feature_typing = nbf.v4.new_code_cell(
        """
# 4) Feature typing
all_columns = df_raw.columns.tolist()
numeric_features = df_raw.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = [c for c in all_columns if c not in numeric_features]

# Optional ordinal feature order (applied if column exists)
ordinal_mappings = {
    'segment': ['Low', 'Medium', 'High']
}
ordinal_features = [c for c in ordinal_mappings.keys() if c in df_raw.columns]
nominal_categorical_features = [c for c in categorical_features if c not in ordinal_features]

print('Numeric features:', numeric_features)
print('Nominal categorical:', nominal_categorical_features)
print('Ordinal categorical:', ordinal_features)
        """.strip()
    )

    md_stats = nbf.v4.new_markdown_cell(
        """
### 5) Descriptive statistics utilities

We compute mean, median, mode, and standard deviation for numeric variables. For categorical, we show the top mode.
        """.strip()
    )

    code_stats = nbf.v4.new_code_cell(
        """
# 5) Descriptive stats utilities
from scipy import stats as scipy_stats

def compute_numeric_stats(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    out = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            out.append({'feature': col, 'mean': np.nan, 'median': np.nan, 'mode': np.nan, 'std': np.nan})
            continue
        mode_val = series.mode().iloc[0] if not series.mode().empty else np.nan
        out.append({
            'feature': col,
            'mean': series.mean(),
            'median': series.median(),
            'mode': mode_val,
            'std': series.std(ddof=1)
        })
    return pd.DataFrame(out).set_index('feature')

print('Numeric stats (raw):')
compute_numeric_stats(df_raw)
        """.strip()
    )

    md_outliers = nbf.v4.new_markdown_cell(
        """
### 6) Outlier detection and capping (IQR-based)

We implement an `IQRCapper` transformer to cap extreme values at lower/upper fences based on the Interquartile Range.
        """.strip()
    )

    code_outliers = nbf.v4.new_code_cell(
        """
# 6) IQR-based outlier capping transformer
class IQRCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factors: Tuple[float, float] = (1.5, 1.5)):
        self.factors = factors
        self.feature_names_in_ = None
        self.bounds_ = None

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy()
        self.feature_names_in_ = X_df.columns.tolist()
        bounds = {}
        for col in self.feature_names_in_:
            series = pd.to_numeric(X_df[col], errors='coerce')
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - self.factors[0] * iqr
            upper = q3 + self.factors[1] * iqr
            bounds[col] = (lower, upper)
        self.bounds_ = bounds
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col, (lower, upper) in self.bounds_.items():
            X_df[col] = pd.to_numeric(X_df[col], errors='coerce')
            X_df[col] = X_df[col].clip(lower=lower, upper=upper)
        return X_df.values
        """.strip()
    )

    md_pipelines = nbf.v4.new_markdown_cell(
        """
### 7) Preprocessing pipelines (imputation, encoding, scaling)

We provide three numeric strategies and apply categorical encodings. Ordinal columns (if present) use an `OrdinalEncoder` with predefined order.
        """.strip()
    )

    code_pipelines = nbf.v4.new_code_cell(
        """
# 7) Build preprocessing pipelines

def build_preprocessor(strategy: str = 'mean_standard', use_ordinal: bool = True) -> ColumnTransformer:
    # Numeric branch
    if strategy == 'mean_standard':
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('capper', IQRCapper((1.5, 1.5))),
            ('scaler', StandardScaler())
        ])
    elif strategy == 'median_minmax':
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('capper', IQRCapper((1.5, 1.5))),
            ('scaler', MinMaxScaler())
        ])
    elif strategy == 'knn_robust':
        num_transformer = Pipeline(steps=[
            ('imputer', KNNImputer(n_neighbors=5)),
            ('capper', IQRCapper((1.5, 1.5))),
            ('scaler', RobustScaler())
        ])
    else:
        raise ValueError('Unknown strategy')

    # Categorical branch
    transformers = []
    if numeric_features:
        transformers.append(('num', num_transformer, numeric_features))

    if use_ordinal and ordinal_features:
        ordinal_categories = [ordinal_mappings[col] for col in ordinal_features]
        ord_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(categories=ordinal_categories))
        ])
        transformers.append(('ord', ord_transformer, ordinal_features))

    if nominal_categorical_features:
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        transformers.append(('cat', cat_transformer, nominal_categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
    return preprocessor
        """.strip()
    )

    md_split = nbf.v4.new_markdown_cell(
        """
### 8) Train/test split and transformations

We split the data and transform with multiple preprocessing strategies for comparison.
        """.strip()
    )

    code_split = nbf.v4.new_code_cell(
        """
# 8) Split and transform
train_df, test_df = train_test_split(df_raw, test_size=0.2, random_state=RANDOM_STATE)

strategies = ['mean_standard', 'median_minmax', 'knn_robust']
preprocessors: Dict[str, ColumnTransformer] = {}
transformed: Dict[str, Dict[str, pd.DataFrame]] = {}

for strat in strategies:
    pre = build_preprocessor(strategy=strat, use_ordinal=True)
    preprocessors[strat] = pre.fit(train_df)

    # Helper: extract feature names
    def get_feature_names(pre: ColumnTransformer) -> List[str]:
        names = []
        for name, trans, cols in pre.transformers_:
            if name == 'remainder':
                continue
            if hasattr(trans, 'named_steps') and 'encoder' in trans.named_steps and hasattr(trans.named_steps['encoder'], 'get_feature_names_out'):
                enc = trans.named_steps['encoder']
                try:
                    out = enc.get_feature_names_out(cols)
                except Exception:
                    out = [f"{c}_{i}" for c in cols for i in range(1)]
                names.extend(list(out))
            else:
                # Non-encoded columns keep original names
                names.extend(cols)
        return names

    train_arr = pre.transform(train_df)
    test_arr = pre.transform(test_df)
    feat_names = get_feature_names(pre)

    train_out = pd.DataFrame(train_arr, columns=feat_names, index=train_df.index)
    test_out = pd.DataFrame(test_arr, columns=feat_names, index=test_df.index)

    transformed[strat] = {'train': train_out, 'test': test_out}

print({k: v['train'].shape for k, v in transformed.items()})
        """.strip()
    )

    md_compare = nbf.v4.new_markdown_cell(
        """
### 9) Descriptive statistics before vs after preprocessing

We compare numeric descriptive statistics for the raw data vs each transformed variant.
        """.strip()
    )

    code_compare = nbf.v4.new_code_cell(
        """
# 9) Stats comparison
raw_stats = compute_numeric_stats(df_raw)
comparison_tables = {}
for strat in strategies:
    stats_df = compute_numeric_stats(transformed[strat]['train'])
    comparison_tables[strat] = stats_df

print('Raw numeric stats:')
print(raw_stats.head())
for strat in strategies:
    print(f"\n[{strat}] numeric stats (head):")
    print(comparison_tables[strat].head())
        """.strip()
    )

    md_viz = nbf.v4.new_markdown_cell(
        """
### 10) Visualizations: distributions and outliers

We visualize distributions before/after preprocessing for selected numeric features.
        """.strip()
    )

    code_viz = nbf.v4.new_code_cell(
        """
# 10) Visualization
numeric_to_plot = numeric_features[:3] if len(numeric_features) >= 3 else numeric_features

fig, axes = plt.subplots(len(numeric_to_plot), 2, figsize=(10, 4 * max(1, len(numeric_to_plot))))
if len(numeric_to_plot) == 1:
    axes = np.array([axes])

for i, col in enumerate(numeric_to_plot):
    sns.boxplot(x=df_raw[col], ax=axes[i, 0], color='#99c2a2')
    axes[i, 0].set_title(f'Raw {col}')

    sns.boxplot(x=transformed['mean_standard']['train'][transformed['mean_standard']['train'].columns[i]], ax=axes[i, 1], color='#a2b9ff')
    axes[i, 1].set_title(f'Processed (mean_standard) col_{i}')

plt.tight_layout()
plt.show()
        """.strip()
    )

    md_export = nbf.v4.new_markdown_cell(
        """
### 11) Export processed data and artifacts

We save the processed training sets for each strategy and the fitted preprocessors for reuse.
        """.strip()
    )

    code_export = nbf.v4.new_code_cell(
        """
# 11) Export
OUTPUT_DIR = Path('/workspace/outputs')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for strat in strategies:
    transformed[strat]['train'].to_csv(OUTPUT_DIR / f'processed_train_{strat}.csv', index=False)
    transformed[strat]['test'].to_csv(OUTPUT_DIR / f'processed_test_{strat}.csv', index=False)
    joblib.dump(preprocessors[strat], OUTPUT_DIR / f'preprocessor_{strat}.joblib')

print('Saved to', OUTPUT_DIR)
        """.strip()
    )

    nb.cells = [
        md_intro,
        code_setup,
        md_loading,
        code_loading,
        md_eda,
        code_eda,
        md_feature_typing,
        code_feature_typing,
        md_stats,
        code_stats,
        md_outliers,
        code_outliers,
        md_pipelines,
        code_pipelines,
        md_split,
        code_split,
        md_compare,
        code_compare,
        md_viz,
        code_viz,
        md_export,
        code_export,
    ]

    return nb


def main():
    nb = build_notebook()
    out_path = Path('/workspace/data_preprocessing_stat_analysis.ipynb')
    nbf.write(nb, out_path)
    print(f'Notebook written to: {out_path}')


if __name__ == '__main__':
    main()