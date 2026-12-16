"""Contrôles de qualité, séparation stratifiée et transformations sans fuite."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

from src.common import BINARY, CATEGORICAL, DATA, FEATURES, NUMERICAL, RAW, REPORTS, SEED, TARGET, logger, write_json

log = logger(__name__)
MAP = {'Dropout': 1, 'Enrolled': 0, 'Graduate': 0}


def validate_features(frame, allow_missing=True):
    if set(frame.columns) != set(FEATURES) or frame.columns.duplicated().any():
        raise ValueError(f'Schema incorrect; manquants={sorted(set(FEATURES)-set(frame.columns))}; extras={sorted(set(frame.columns)-set(FEATURES))}')
    result = frame[FEATURES].apply(pd.to_numeric, errors='raise').astype(float)
    if np.isinf(result.to_numpy()).any() or (not allow_missing and result.isna().any().any()):
        raise ValueError('Valeurs non finies ou manquantes interdites')
    for col in CATEGORICAL:
        values = result[col].dropna()
        if ((values % 1 != 0) | (values < 0)).any():
            raise ValueError(f'Code catégoriel invalide: {col}')
    for col in BINARY:
        if not result[col].dropna().isin([0, 1]).all():
            raise ValueError(f'Code binaire invalide: {col}')
    for col in NUMERICAL:
        values = result[col].dropna()
        if col.startswith('Curricular units'):
            if (values < 0).any() or ('(grade)' in col and (values > 20).any()) or ('(grade)' not in col and (values % 1 != 0).any()):
                raise ValueError(f'Valeur académique invalide: {col}')
        if col in ['Admission grade', 'Previous qualification (grade)'] and not values.between(0, 200).all():
            raise ValueError(f'Note invalide: {col}')
        if col == 'Age at enrollment' and not (values.between(0, 120) & (values % 1 == 0)).all():
            raise ValueError('Age invalide')
    return result


def load(path=RAW):
    frame = pd.read_csv(path, sep=';')
    frame.columns = frame.columns.str.strip()
    if TARGET not in frame or not frame[TARGET].isin(MAP).all():
        raise ValueError('Cible absente ou inconnue')
    features = validate_features(frame.drop(columns=TARGET))
    return features.assign(Target=frame[TARGET].map(MAP).astype(int))


def split(frame):
    train, rest = train_test_split(frame, test_size=0.4, random_state=SEED, stratify=frame[TARGET])
    validation, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=rest[TARGET])
    return {'train': train, 'validation': validation, 'test': test}


DERIVED_FEATURES = [
    'approval_rate_1st',
    'approval_rate_2nd',
    'grade_change'
]


def feature_engineering(frame):
    df = frame.copy()

    for semester in ('1st', '2nd'):
        enrolled = df[f'Curricular units {semester} sem (enrolled)']
        approved = df[f'Curricular units {semester} sem (approved)']

        df[f'approval_rate_{semester}'] = (
            approved / enrolled.replace(0, np.nan)
        )

    df['grade_change'] = (
        df['Curricular units 2nd sem (grade)']
        - df['Curricular units 1st sem (grade)']
    )

    return df


def transformer():
    preprocessing = ColumnTransformer([
        ('num', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), NUMERICAL + DERIVED_FEATURES),

        ('cat', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(handle_unknown='ignore'))
        ]), CATEGORICAL),
    ])

    return Pipeline([
        ('features', FunctionTransformer(feature_engineering)),
        ('preprocessing', preprocessing)
    ])

def prepare(path=RAW):
    frame = load(path)
    REPORTS.mkdir(exist_ok=True)
    quality = {'rows': len(frame), 'features': len(FEATURES), 'missing': frame.isna().sum().to_dict(),
               'exact_duplicate_rows': int(frame.duplicated().sum()), 'classes': frame[TARGET].value_counts().to_dict()}
    # Sans identifiant étudiant, les lignes identiques ne prouvent pas des doublons réels.
    parts = split(frame)
    for name, part in parts.items():
        output = DATA / 'processed' / f'{name}.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(output, index=False)
    quality['split'] = {name: len(part) for name, part in parts.items()}
    write_json(REPORTS / 'quality.json', quality)
    log.info('preparation_complete', extra={'context': {'rows': len(frame), 'split': quality['split']}})
    return parts
