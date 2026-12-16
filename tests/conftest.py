import numpy as np
import pandas as pd
import pytest
from src.common import FEATURES, NUMERICAL, TARGET


@pytest.fixture
def students():
    """Données synthétiques de test exclusivement; jamais utilisées pour le modèle final."""
    rng = np.random.default_rng(42)
    n = 120
    data = pd.DataFrame({name: rng.integers(0, 2, n) for name in FEATURES}).astype(float)
    for col in NUMERICAL:
        if '(grade)' in col:
            data[col] = rng.uniform(0, 20, n)
    data['Age at enrollment'] = rng.integers(18, 45, n)
    data['Admission grade'] = rng.uniform(100, 200, n)
    data[TARGET] = (data['Curricular units 2nd sem (grade)'] < 10).astype(int)
    return data
