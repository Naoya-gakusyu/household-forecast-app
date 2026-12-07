import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


DATA_FILE = Path("data/processed/training_dataset.csv")

TARGET_COLUMNS = [
    "food",
    "housing",
    "utilities",
    "medical",
    "transport_comm",
    "entertainment",
    "other",
]


def create_features(series):

    df = pd.DataFrame()

    df["lag1"] = series.shift(1)
    df["lag2"] = series.shift(2)
    df["lag3"] = series.shift(3)

    return df


def evaluate_category(df, target):

    features = create_features(df[target])

    dataset = pd.concat(
        [df[["month"]], features, df[target]],
        axis=1
    ).dropna()

    train_df = dataset[
        dataset["month"] < "2025-01"
    ]
    test_df = dataset[
        dataset["month"] >= "2025-01"
    ]

    X_train = train_df[
        ["lag1", "lag2", "lag3"]
    ]
    y_train = train_df[target]

    X_test = test_df[["lag1", "lag2", "lag3"]]
    y_test = test_df[target]

    # 評価専用モデルを学習
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    # RandomForest予測
    y_pred = model.predict(X_test)

    rf_mae = mean_absolute_error(
        y_test,
        y_pred
    )

    # 3か月移動平均
    baseline_pred = (
        X_test["lag1"]
        + X_test["lag2"]
        + X_test["lag3"]
    ) / 3

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_pred
    )

    improvement = (
        (baseline_mae - rf_mae)
        / baseline_mae
        * 100
    )

    return (
        rf_mae,
        baseline_mae,
        improvement
    )


def main():

    df = pd.read_csv(DATA_FILE)

    print("=" * 70)
    print("Evaluation (Train: ~2024-12 / Test: 2025-01~)")
    print("=" * 70)

    for target in TARGET_COLUMNS:

        (
            rf_mae,
            baseline_mae,
            improvement 
        ) = evaluate_category(
            df,
            target
        )

        print(f"\n[{target}]")
        print(
            f"RandomForest MAE : "
            f"{rf_mae:.2f}"
        )

        if improvement > 0:

            print(
                f"Improvement      : "
                f"{improvement:.2f}%"
            )

            print("Result           : RF Wins")

        else:

            print(
                f"Degradation      : "
                f"{abs(improvement):.2f}%"
            )

            print("Result           : Baseline Wins")


if __name__ == "__main__":
    main()