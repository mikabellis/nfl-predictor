
from functools import lru_cache
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import FEATURES, load_data, prepare_data


def candidates():
    models = {}

    for c in (0.05, 0.5, 2.0):
        models[f'Logistic Regression (C={c})'] = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, max_iter=2000)
        )

    for leaf in (5, 12, 25):
        models[f'Random Forest (leaf={leaf})'] = RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=leaf,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )

    for leaf in (10, 25, 40):
        models[f'Gradient Boosting (leaf={leaf})'] = HistGradientBoostingClassifier(
            max_iter=140,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=leaf,
            l2_regularization=2,
            random_state=42
        )

    return models


def score(model, frame):
    y = frame['home_win']
    prob = model.predict_proba(frame[FEATURES])[:, 1]

    return {
        'Accuracy': accuracy_score(y, prob >= 0.5),
        'Brier': brier_score_loss(y, prob),
        'Log Loss': log_loss(y, prob, labels=[0, 1]),
        'Games': len(y)
    }


def _table():
    table = prepare_data(load_data())

    if not {2023, 2024, 2025}.issubset(set(table['season'])):
        raise ValueError(
            'Need completed 2020–2025 seasons for validation and 2025 testing.'
        )

    return table


@lru_cache(maxsize=1)
def _results():
    table = _table()
    rows = []

    for name, template in candidates().items():
        folds = []

        for year in (2023, 2024):
            train = table[table['season'] < year]
            val = table[table['season'] == year]

            if train.empty or val.empty:
                continue

            model = clone(template).fit(
                train[FEATURES],
                train['home_win']
            )

            folds.append(score(model, val))

        if not folds:
            continue

        total = sum(f['Games'] for f in folds)

        rows.append({
            'Model': name,
            'Validation Accuracy': sum(
                f['Accuracy'] * f['Games'] for f in folds
            ) / total,
            'Validation Brier': sum(
                f['Brier'] * f['Games'] for f in folds
            ) / total,
            'Validation Log Loss': sum(
                f['Log Loss'] * f['Games'] for f in folds
            ) / total
        })

    ranking = pd.DataFrame(rows).sort_values(
        ['Validation Brier', 'Validation Log Loss']
    ).reset_index(drop=True)

    best = ranking.iloc[0]['Model']

    train = table[table['season'] <= 2024]
    test = table[table['season'] == 2025]

    for i, row in ranking.iterrows():
        model = clone(candidates()[row['Model']]).fit(
            train[FEATURES],
            train['home_win']
        )

        result = score(model, test)

        for k, v in {
            '2025 Accuracy': result['Accuracy'],
            '2025 Brier': result['Brier'],
            '2025 Log Loss': result['Log Loss'],
            '2025 Games': result['Games']
        }.items():
            ranking.loc[i, k] = v

    return ranking, best


def compare_models():
    ranking, best = _results()
    return ranking.copy(), best


def fit_selected_model(table=None):
    if table is None:
        table = _table()

    _, best = _results()

    train = table[table['season'] <= 2025]

    model = clone(candidates()[best]).fit(
        train[FEATURES],
        train['home_win']
    )

    return model, best


if __name__ == '__main__':
    result, best = compare_models()
    print(result.to_string(index=False))
    print('\nSelected on 2023–2024 validation:', best)
