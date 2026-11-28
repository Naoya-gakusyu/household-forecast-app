import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


DATA_FILE = Path("data/processed/training_dataset.csv")
MODEL_DIR = Path("models")

TARGET_COLUMNS = {
    "food": "食料",
    "housing": "住居",
    "utilities": "光熱・水道",
    "medical": "保健医療",
    "transport_comm": "交通・通信",
    "entertainment": "教養娯楽",
    "other": "その他"
}


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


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

    return max(0, round(prediction))


def main():

    st.set_page_config(
        page_title="家計支出予測",
        page_icon="💰",
        layout="wide"
    )

    st.title("💰 家計支出予測アプリ")

    st.write(
        "家計調査データを利用して翌月の支出を予測します。"
    )

    df = load_data()

    st.subheader("データ概要")

    col1, col2 = st.columns(2)

    st.subheader("支出推移")
    
    chart_columns = [
        "food",
        "housing",
        "utilities",
        "medical"
    ]

    st.line_chart(
        df.set_index("month")[chart_columns]
    )

    with col1:
        st.metric(
            "学習データ件数",
            len(df)
        )

    with col2:
        st.metric(
            "対象期間",
            f"{df['month'].iloc[0]} ～ {df['month'].iloc[-1]}"
        )

    st.divider()

    if st.button("翌月予測を実行"):

        total = 0

        results = []

        for key, label in TARGET_COLUMNS.items():

            pred = predict_category(df, key)

            total += pred

            results.append(
                {
                    "カテゴリ": label,
                    "予測額(円)": pred
                }
            )

        result_df = pd.DataFrame(results)

        import plotly.express as px

        fig = px.pie(
            result_df,
            names="カテゴリ",
            values="予測額(円)",
            title="予測支出の構成比"
        )

        st.plotly_chart(fig)

        st.subheader("カテゴリ別予測")

        st.dataframe(
            result_df,
            use_container_width=True
        )

        st.subheader("総支出予測")

        st.metric(
            "翌月予測支出",
            f"{total:,.0f} 円"
        )

        st.bar_chart(
            result_df.set_index("カテゴリ")
        )


if __name__ == "__main__":
    main()