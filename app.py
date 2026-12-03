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

    st.header("家計入力")

    salary = st.number_input(
        "給与",
        min_value=0,
        value=300000,
        step=1000
    )

    other_income = st.number_input(
        "副収入",
        min_value=0,
        value=0,
        step=1000
    )

    rent = st.number_input(
        "家賃",
        min_value=0,
        value=70000,
        step=1000
    )

    food_cost = st.number_input(
        "食費",
        min_value=0,
        value=60000,
        step=1000
    )

    communication = st.number_input(
        "通信費",
        min_value=0,
        value=8000,
        step=1000
    )

    medical = st.number_input(
        "医療費",
        min_value=0,
        value=5000,
        step=1000
    )

    entertainment = st.number_input(
        "娯楽費",
        min_value=0,
        value=20000,
        step=1000
    )

    user_expense = (
        rent
        + food_cost
        + communication
        + medical
        + entertainment
    )
    
    income_total = salary + other_income
    
    saving = income_total - user_expense

    if st.button("翌月予測を実行"):

        total = 0

        results = []

        predictions = {}

        for key, label in TARGET_COLUMNS.items():

            pred = predict_category(df, key)

            predictions[key] = pred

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


        st.subheader("貯蓄予測")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "総収入",
                f"{income_total:,.0f} 円"
            )

        with col2:
            st.metric(
                "総支出",
                f"{user_expense:,.0f} 円"
            )

        with col3:
            st.metric(
                "予測貯蓄",
                f"{saving:,.0f} 円"
            )

        st.subheader("診断結果")

        if income_total > 0:
            saving_rate = saving / income_total
        else:
            saving_rate = 0

        if saving < 0:

            st.error(
                "赤字予測です。支出の見直しが必要です。"
            )

        elif saving_rate < 0.1:

            st.warning(
                "貯蓄率が低めです。固定費の削減を検討してください。"
            )

        elif saving_rate < 0.2:

            st.info(
                "標準的な家計状況です。"
            )

        else:

            st.success(
                "健全な家計状況です。"
            )

        food_avg = predictions["food"]
        
        diff = food_cost - food_avg
        
        st.subheader("全国平均との差")
        
        if diff > 0:
        
            st.warning(
                f"食費は全国平均より {diff:,.0f} 円高いです。"
            )
        
        else:
        
            st.success(
                f"食費は全国平均より {abs(diff):,.0f} 円低いです。"
            )


if __name__ == "__main__":
    main()