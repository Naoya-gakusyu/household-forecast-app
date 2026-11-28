import pandas as pd
from pathlib import Path


RAW_FILE = Path("data/raw/h-mon-a.csv")
OUTPUT_FILE = Path("data/processed/training_dataset.csv")


TARGET_ITEMS = {
    "食料": "food",
    "住居(財・サービス)": "housing",
    "光熱・水道": "utilities",
    "保健医療(財・サービス)": "medical",
    "交通・通信(財・サービス)": "transport_comm",
    "教養娯楽(財・サービス)": "entertainment",
    "その他の消費支出": "other"
}


def load_raw_csv():

    df = pd.read_csv(
        RAW_FILE,
        encoding="cp932",
        header=None,
        engine="python"
    )

    print(df.shape)

    for i in range(10):
        print(f"\n--- row {i} ---")
        print(df.iloc[i, :20].tolist())

    return df


def create_month_columns(df):

    years = df.iloc[1]
    months = df.iloc[3]

    month_labels = []

    current_year = None

    for col in range(6, len(df.columns)):

        year_value = years[col]

        if pd.notna(year_value):

            text = str(year_value)

            if "年" in text and "平成" not in text:

                current_year = int(
                    text.replace("年", "")
                )

        month_value = months[col]

        if pd.notna(month_value) and current_year is not None:

            month_text = str(month_value)

            if "月" in month_text:

                month_num = int(
                    month_text.replace("月", "")
                )

                month_labels.append(
                    (
                        col,
                        f"{current_year}-{month_num:02d}"
                    )
                )

    return month_labels


def extract_series(df, item_name):

    row = df[df.iloc[:, 5] == item_name]

    if row.empty:
        raise ValueError(f"{item_name} が見つかりません")

    return row.iloc[0]


def build_dataset():

    df = load_raw_csv()

    month_info = create_month_columns(df)

    print("month count =", len(month_info))
    print(month_info[:10])

    result = pd.DataFrame()

    result["month"] = [
        m for _, m in month_info
    ]

    for jp_name, en_name in TARGET_ITEMS.items():

        row = extract_series(df, jp_name)

        values = []

        for col_idx, _ in month_info:

            values.append(
                pd.to_numeric(
                    row[col_idx],
                    errors="coerce"
                )
            )

        result[en_name] = values

    return result


def main():

    dataset = build_dataset()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("saved:")
    print(OUTPUT_FILE)

    print(dataset.head())
    print(dataset.shape)


if __name__ == "__main__":
    main()