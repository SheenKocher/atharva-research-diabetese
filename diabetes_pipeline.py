"""Shared raw-input contract and leakage-free model training.

Input limits are the observed dataset envelope, not clinical reference ranges.
Zeros in ZERO_AS_MISSING are dataset placeholders; zero pregnancies is valid.
"""
from pathlib import Path
import hashlib
import json
import pickle
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'diabetes1.csv'
MODEL_PATH = ROOT / 'trained_model.sav'
SEED = 12
FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
            'BMI', 'DiabetesPedigreeFunction', 'Age']
ZERO_AS_MISSING = FEATURES[1:7]
# Inclusive bounds derived from the supplied dataset's input envelope.
BOUNDS = {'Pregnancies': (0, 17), 'Glucose': (0, 199), 'BloodPressure': (0, 122),
          'SkinThickness': (0, 99), 'Insulin': (0, 846), 'BMI': (0, 67.1),
          'DiabetesPedigreeFunction': (0, 2.42), 'Age': (21, 81)}
LABELS = ['Pregnancies (count)', 'Glucose (mg/dL)', 'Blood pressure (mm Hg)',
          'Skin thickness (mm)', 'Insulin (µU/mL)', 'BMI (kg/m²)',
          'Diabetes pedigree function', 'Age (years)']


def validate_inputs(values):
    """Return a named raw row, or a helpful error before model invocation."""
    if len(values) != len(FEATURES):
        raise ValueError('Complete all eight fields.')
    cleaned = []
    for name, value in zip(FEATURES, values):
        if value is None or isinstance(value, str) and not value.strip():
            raise ValueError(f'{name}: enter a value.')
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f'{name}: enter a number.') from None
        if not np.isfinite(value):
            raise ValueError(f'{name}: enter a finite number.')
        low, high = BOUNDS[name]
        if not low <= value <= high:
            raise ValueError(f'{name}: use a value between {low} and {high} (dataset limits).')
        if name in ('Pregnancies', 'Age') and not value.is_integer():
            raise ValueError(f'{name}: enter a whole number.')
        cleaned.append(value)
    return pd.DataFrame([cleaned], columns=FEATURES)


def make_pipeline(classifier=None):
    # SimpleImputer handles zero placeholders directly, avoiding custom pickle classes.
    measurements = SklearnPipeline([
        ('impute', SimpleImputer(missing_values=0, strategy='median')),
        ('scale', MinMaxScaler()),
    ])
    preprocess = ColumnTransformer([
        ('measurements', measurements, ZERO_AS_MISSING),
        ('counts', SimpleImputer(strategy='median'), ['Pregnancies', 'Age']),
    ])
    return Pipeline([
        ('preprocess', preprocess),
        ('smote', SMOTE(random_state=SEED)),
        ('classifier', classifier if classifier is not None else
         LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def split_data():
    data = pd.read_csv(DATA_PATH)
    return train_test_split(data[FEATURES], data['Outcome'], test_size=0.2,
                            stratify=data['Outcome'], random_state=SEED)


def make_search():
    # SMOTE and preprocessing are fitted separately inside every CV training fold.
    grids = [
        {'classifier': [LogisticRegression(max_iter=2000, random_state=SEED)],
         'classifier__C': [0.1, 1.0, 10.0]},
        {'classifier': [RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)],
         'classifier__max_depth': [None, 8]},
        {'classifier': [SVC()], 'classifier__C': [0.1, 1.0, 10.0]},
        {'classifier': [KNeighborsClassifier()], 'classifier__n_neighbors': [5, 11]},
        {'classifier': [AdaBoostClassifier(random_state=SEED)],
         'classifier__n_estimators': [50, 100]},
        {'classifier': [GradientBoostingClassifier(random_state=SEED)],
         'classifier__n_estimators': [50, 100]},
        {'classifier': [XGBClassifier(n_estimators=100, random_state=SEED, n_jobs=1)],
         'classifier__max_depth': [3, 5]},
    ]
    return GridSearchCV(make_pipeline(), grids, scoring='balanced_accuracy',
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        n_jobs=1, refit=True, error_score='raise')


def evaluate(model, x_test, y_test):
    predicted = model.predict(x_test)
    return {
        'accuracy': accuracy_score(y_test, predicted),
        'balanced_accuracy': balanced_accuracy_score(y_test, predicted),
        'classification_report': classification_report(
            y_test, predicted, labels=[0, 1], output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
    }


def train_and_save():
    x_train, x_test, y_train, y_test = split_data()
    search = make_search().fit(x_train, y_train)
    model = search.best_estimator_
    metrics = evaluate(model, x_test, y_test)
    metadata = {
        'features': FEATURES, 'zero_as_missing': ZERO_AS_MISSING,
        'input_bounds': BOUNDS, 'input_bounds_basis': 'Supplied dataset envelope; not clinical reference ranges',
        'seed': SEED, 'train_rows': len(x_train), 'test_rows': len(x_test),
        'test_indices': x_test.index.tolist(),
        'selection_metric': '5-fold training-only balanced_accuracy',
        'best_cv_score': search.best_score_,
        'best_parameters': {k: str(v) if k == 'classifier' else v for k, v in search.best_params_.items()},
        'python_version': platform.python_version(),
        'dependencies': {name: version(name) for name in
                         ['numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'xgboost']},
        'dataset_sha256': hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        'held_out_metrics': metrics,
    }
    artifact = pickle.dumps(model)
    MODEL_PATH.write_bytes(artifact)
    # Keep the legacy artifact location synchronized for existing external users.
    (ROOT / 'Diabetes Predictor' / 'trained_model.sav').write_bytes(artifact)
    metadata['model_sha256'] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    (ROOT / 'model_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return model, metadata


if __name__ == '__main__':
    _, metadata = train_and_save()
    print(json.dumps(metadata, indent=2))
