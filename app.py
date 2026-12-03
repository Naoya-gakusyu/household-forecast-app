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

    utilities = st.number_input(
        "光熱・水道費",
        min_value=0,
        value=15000,
        step=1000
    )

    transport = st.number_input(
        "交通費",
        min_value=0,
        value=5000,
        step=1000
    )

    communication = st.number_input(
        "通信費",
        min_value=0,
        value=8000,
        step=1000
    )

    insurance = st.number_input(
        "保険料",
        min_value=0,
        value=5000,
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
        + utilities
        + transport
        + communication
        + insurance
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

            if income_total > 0:
                saving_rate = saving / income_total * 100
            else:
                saving_rate = 0

            st.metric(
                "貯蓄率",
                f"{saving_rate:.1f}%"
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
        
        st.subheader("全国平均との差")
        
        comparison_data = [
        {
            "項目": "食費",
            "あなた": food_cost,
            "全国予測": predictions["food"],
            "差額": food_cost - predictions["food"]
        },
        {
            "項目": "光熱・水道",
            "あなた": utilities,
            "全国予測": predictions["utilities"],
            "差額": utilities - predictions["utilities"]
        },
        {
            "項目": "医療・保険",
            "あなた": medical + insurance,
            "全国予測": predictions["medical"],
            "差額": medical - predictions["medical"]
        },
        {
            "項目": "交通・通信",
            "あなた": transport + communication,
            "全国予測": predictions["transport_comm"],
            "差額": (transport + communication)
                    - predictions["transport_comm"]
        },
        {
            "項目": "娯楽費",
            "あなた": entertainment,
            "全国予測": predictions["entertainment"],
            "差額": entertainment - predictions["entertainment"]
        }
        ]

        comparison_df = pd.DataFrame(comparison_data)

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

        score = 100

        if saving_rate < 0.2:
            score -= 20

        if food_cost > predictions["food"] * 1.2:
            score -= 10

        if utilities > predictions["utilities"] * 1.2:
            score -= 10

        if (transport + communication) > predictions["transport_comm"] * 1.2:
            score -= 10

        st.subheader("家計スコア")

        st.metric(
            "スコア",
            f"{score}/100"
        )

        st.subheader("家計改善アドバイス")

        advice = []

        if food_cost > predictions["food"] * 1.2:
            advice.append(
                "食費が全国平均より高い傾向があります。外食費や食品購入費を見直してみましょう。"
            )

        if communication > 10000:
            advice.append(
                "通信費が高めです。格安SIMやプラン変更で削減できる可能性があります。"
            )
        if utilities > predictions["utilities"] * 1.2:
            advice.append(
                "光熱・水道費が全国平均より高めです。電気料金プランや水道使用量を見直してみましょう。"
            )

        if (transport + communication) > predictions["transport_comm"] * 1.2:
            advice.append(
                "交通・通信費が高めです。定期券や通信契約の見直しで改善できる可能性があります。"
            )

        if (medical + insurance) > predictions["medical"] * 1.5:
            advice.append(
                "医療・保険関連支出が平均を上回っています。保険契約内容の確認をおすすめします。"
            )

        if entertainment > predictions["entertainment"] * 1.3:
            advice.append(
                "娯楽費が平均を上回っています。サブスクや趣味支出の見直しを検討してください。"
            )

        if len(advice) == 0:
            st.success(
                "大きな改善ポイントは見つかりませんでした。現在の支出バランスは良好です。"
            )
        else:
            for item in advice:
                st.info(item)


if __name__ == "__main__":
    main()