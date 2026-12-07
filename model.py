
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, brier_score_loss

from data import FEATURES, STAT_NAMES, load_data, prepare_data
from model_comparison import fit_selected_model


def train_model():
    games = load_data()
    table = prepare_data(games)

    model, _ = fit_selected_model(table)

    test = table[table["season"] == 2026]

    if test.empty:
        raise ValueError("No completed 2026 games available.")

    predictions = model.predict(test[FEATURES])

    return (
        model,
        games,
        accuracy_score(test["home_win"], predictions),
        test["home_win"],
        predictions
    )


def make_features(team_stats, home, away, home_rest=7, away_rest=7):
    h, a = team_stats[home], team_stats[away]

    values = {}

    for side, stats in (("home", h), ("away", a)):
        values.update({
            f"{side}_{name}": float(value)
            for name, value in zip(STAT_NAMES, stats)
        })

    values.update(
        home_rest_days=float(home_rest),
        away_rest_days=float(away_rest)
    )

    return pd.DataFrame([values])[FEATURES]


def predict_game(model, team_stats, home, away, home_rest=7, away_rest=7):
    frame = make_features(
        team_stats,
        home,
        away,
        home_rest,
        away_rest
    )

    probability = float(model.predict_proba(frame)[0, 1])

    winner = home if probability >= 0.5 else away

    return winner, probability


def explain_prediction(model, team_stats, home, away, home_rest=7, away_rest=7):
    frame = make_features(
        team_stats,
        home,
        away,
        home_rest,
        away_rest
    )

    base = float(model.predict_proba(frame)[0, 1])

    neutral = {
        "elo": 1500.0,
        "win_pct": 0.5,
        "last5_win_pct": 0.5,
        "weighted_win_pct": 0.5,
        "avg_scored": 22.0,
        "avg_allowed": 22.0,
        "schedule_strength": 0.5,
        "rest_days": 7.0
    }

    impacts = []

    for feature in FEATURES:
        modified = frame.copy()

        stat = feature.removeprefix("home_").removeprefix("away_")

        modified.loc[0, feature] = neutral.get(stat, 0.0)

        new_probability = float(
            model.predict_proba(modified)[0, 1]
        )

        difference = base - new_probability
        impacts.append(difference)

    result = pd.DataFrame({
        "Statistic": FEATURES,
        "Contribution": impacts
    })

    result["Impact"] = result["Contribution"].abs()

    return result.sort_values("Impact", ascending=False)


def get_feature_importance(model):
    table = prepare_data(load_data())

    validation = table[table["season"] == 2026]

    if validation.empty:
        raise ValueError("Need completed 2026 games for feature importance.")

    result = permutation_importance(
        model,
        validation[FEATURES],
        validation["home_win"],
        scoring="neg_brier_score",
        n_repeats=3,
        random_state=42
    )

    frame = pd.DataFrame({
        "Statistic": FEATURES,
        "Importance": result.importances_mean
    })

    return frame.sort_values("Importance", ascending=False)


if __name__ == "__main__":
    model, games, accuracy, actual, pred = train_model()

    print(f"2026 accuracy: {accuracy:.1%}")

    print(
        classification_report(
            actual,
            pred,
            zero_division=0
        )
    )

    test = prepare_data(games)
    test = test[test["season"] == 2026]

    probabilities = model.predict_proba(test[FEATURES])[:, 1]

    print(
        "2026 Brier:",
        round(
            brier_score_loss(actual, probabilities),
            4
        )
    )
