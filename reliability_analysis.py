from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression
from data import FEATURES, load_data, prepare_data, load_epa
from model_comparison import candidates, compare_models

ROOT = Path(__file__).resolve().parent


def _metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return {
        'Games': len(y), 'Accuracy': float(accuracy_score(y, p >= 0.5)),
        'Brier': float(brier_score_loss(y, p)),
        'Log Loss': float(log_loss(y, p, labels=[0, 1])),
    }


def _validate_table(table):
    missing = [c for c in FEATURES + ['season', 'home_win'] if c not in table]
    if missing:
        raise ValueError(f'Missing training columns: {missing}')
    if table.empty:
        raise ValueError('No completed NFL games found.')
    values = table[FEATURES].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError('Training features contain missing or non-finite values.')


def _quality(games, table):
    rows = []
    epa = load_epa()
    ids = set(games['game_id'].astype(str))
    matched = ids.intersection(set(map(str, epa.keys())))
    epa_features = [f for f in FEATURES if f.endswith(('off_epa', 'def_epa'))]
    epa_nonzero = (table[epa_features].abs() > 1e-9).any(axis=1).sum() if epa_features else 0
    rows.append({'Check': 'EPA game file found', 'Result': 'Yes' if epa else 'No',
                 'Details': f'{len(matched):,} of {len(ids):,} completed games have matching EPA records'})
    rows.append({'Check': 'Nonzero pregame EPA', 'Result': f'{int(epa_nonzero):,} / {len(table):,}',
                 'Details': 'Zero can be legitimate early in a season; all-zero EPA usually means missing source data'})
    elo_cols = [f for f in FEATURES if f.endswith('_elo')]
    rows.append({'Check': 'Elo feature variation',
                 'Result': 'Yes' if elo_cols and any(table[c].nunique() > 1 for c in elo_cols) else 'No',
                 'Details': 'Elo should change across games; preseason defaults are expected'})
    rows.append({'Check': 'Missing/non-finite training features', 'Result': '0',
                 'Details': 'Feature table checked before fitting'})
    rows.append({'Check': 'Training data window', 'Result': f"{int(table.season.min())}–{int(table.season.max())}",
                 'Details': 'Feature generation uses only results from prior weeks; verify raw EPA inputs are game-specific'})
    return pd.DataFrame(rows)


def _calibration_bins(y, p, bins=8):
    df = pd.DataFrame({'actual': np.asarray(y), 'probability': np.asarray(p)})
    df['bucket'] = pd.cut(df['probability'], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    result = df.groupby('bucket', observed=True).agg(
        predicted=('probability', 'mean'), observed=('actual', 'mean'), games=('actual', 'size')
    ).reset_index(drop=True)
    return result


def _confidence_table(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    confidence = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    rows = []
    for cutoff in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        selected = confidence >= cutoff
        n = int(selected.sum())
        rows.append({'Minimum confidence': cutoff, 'Games': n,
                     'Coverage': n / len(y) if len(y) else np.nan,
                     'Accuracy': float(correct[selected].mean()) if n else np.nan})
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def build_report():
    games = load_data()
    table = prepare_data(games)
    _validate_table(table)
    _, selected_name = compare_models()
    selected_template = candidates()[selected_name]
    folds = []
    validation_y, validation_p = [], []
    history = []
    for year in sorted(int(s) for s in table['season'].unique() if 2022 <= int(s) <= 2025):
        train = table[table['season'] < year]
        test = table[table['season'] == year]
        if len(train) < 100 or test.empty:
            continue
        model = clone(selected_template).fit(train[FEATURES], train['home_win'])
        y = test['home_win'].to_numpy(dtype=int)
        p = model.predict_proba(test[FEATURES])[:, 1]
        score = _metrics(y, p)
        home_baseline = float(np.mean(y))
        folds.append({'Season': year, **score, 'Always home accuracy': home_baseline})
        if year in (2023, 2024):
            validation_y.extend(y.tolist())
            validation_p.extend(p.tolist())
        if year == 2025:
            for (_, game), actual, prob in zip(test.iterrows(), y, p):
                history.append({'Season': year, 'Week': int(game['week']) if 'week' in game else None,
                                'Actual home win': int(actual), 'Home win probability': float(prob),
                                'Predicted home win': int(prob >= 0.5),
                                'Correct': bool((prob >= 0.5) == actual),
                                'Confidence': float(max(prob, 1-prob))})
            test_y, test_p = y, p
    if not history or not validation_y:
        raise ValueError('Need 2023–2025 completed games for validation and 2025 evaluation.')
    calibration = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
    calibration.fit(np.asarray(validation_p), np.asarray(validation_y))
    calibrated_p = np.clip(calibration.predict(test_p), 1e-8, 1 - 1e-8)
    return {
        'selected': selected_name,
        'folds': pd.DataFrame(folds),
        'quality': _quality(games, table),
        'calibration': _calibration_bins(test_y, test_p),
        'confidence': _confidence_table(test_y, test_p),
        'history': pd.DataFrame(history),
        'raw_metrics': _metrics(test_y, test_p),
        'calibrated_metrics': _metrics(test_y, calibrated_p),
        'calibrated_bins': _calibration_bins(test_y, calibrated_p),
        'validation_metrics': _metrics(validation_y, validation_p),
    }


if __name__ == '__main__':
    report = build_report()
    print('Validation-selected model:', report['selected'])
    print('\nWalk-forward performance:')
    print(report['folds'].to_string(index=False))
    print('\nData quality:')
    print(report['quality'].to_string(index=False))
    print('\n2025 raw probability metrics:', report['raw_metrics'])
    print('2025 experimental calibrated metrics:', report['calibrated_metrics'])
    print('Calibration is diagnostic only; it does not change the live predictor.')
