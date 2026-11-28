import pandas as pd
import joblib
from pathlib import Path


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


def make_feature(df, target):

    latest = df[target].tail(3).tolist()

    return pd.DataFrame(
        {
            "lag1": [latest[2]],
            "lag2": [latest[1]],
            "lag3": [latest[0]],
        }
    )


def predict_category(df, target):

    model_path = MODEL_DIR / f"{target}_model.pkl"

    model = joblib.load(model_path)

    X = make_feature(df, target)

    prediction = model.predict(X)[0]

    return round(prediction, 0)


def main():

    df = pd.read_csv(DATA_FILE)

    predictions = {}

    total = 0

    print("=" * 50)
    print("Next Month Forecast")
    print("=" * 50)

    for target in TARGET_COLUMNS:

        value = predict_category(df, target)

        predictions[target] = value

        total += value

        print(f"{target:20s}: {value:,.0f} 円")

    print("-" * 50)
    print(f"{'TOTAL':20s}: {total:,.0f} 円")


if __name__ == "__main__":
    main()