import pandas as pd
import joblib
from pathlib import Path

from sklearn.metrics import mean_absolute_error


DATA_FILE = Path("data/processed/training_dataset.csv")
MODEL_DIR = Path("models")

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

    X = create_features(df[target])

    dataset = pd.concat(
        [df[["month"]], X, df[target]],
        axis=1
    ).dropna()

    train_mask = dataset["month"] < "2025-01"
    test_mask = dataset["month"] >= "2025-01"

    train_df = dataset[train_mask]
    test_df = dataset[test_mask]

    X_test = test_df[["lag1", "lag2", "lag3"]]
    y_test = test_df[target]

    model_path = MODEL_DIR / f"{target}_model.pkl"

    model = joblib.load(model_path)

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

    return rf_mae, baseline_mae


def main():

    df = pd.read_csv(DATA_FILE)

    print("=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    for target in TARGET_COLUMNS:

        rf_mae, baseline_mae = evaluate_category(
            df,
            target
        )

        print(f"\n[{target}]")
        print(
            f"RandomForest MAE : "
            f"{rf_mae:.2f}"
        )

        print(
            f"MovingAvg MAE    : "
            f"{baseline_mae:.2f}"
        )

        if rf_mae < baseline_mae:
            print("Result           : RF Wins")
        else:
            print("Result           : Baseline Wins")


if __name__ == "__main__":
    main()