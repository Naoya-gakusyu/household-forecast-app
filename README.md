
# 家計診断支援アプリ
## 概要
総務省家計調査データを利用し、翌月の支出予測と家計診断を行うWebアプリです。

## 使用技術
- Python
- Pandas
- Scikit-learn
- Streamlit
- Plotly

## 機械学習モデル
RandomForestRegressor

## 主な機能
- 翌月支出予測
- 全国平均との比較
- 貯蓄率算出
- 家計改善アドバイス

## 実行方法
pip install -r requirements.txt

python src/make_dataset.py

python src/train.py

python src/evaluate.py

python -m streamlit run app.py
