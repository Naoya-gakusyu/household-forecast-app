import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
import joblib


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


def train_one_category(df, target):

    X = create_features(df[target])

    y = df[target]

    dataset = pd.concat([X, y], axis=1).dropna()

    X = dataset[["lag1", "lag2", "lag3"]]
    y = dataset[target]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model


def main():

    MODEL_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_FILE)

    for target in TARGET_COLUMNS:

        model = train_one_category(df, target)

        output = MODEL_DIR / f"{target}_model.pkl"

        joblib.dump(model, output)

        print(f"saved: {output}")


if __name__ == "__main__":
    main()