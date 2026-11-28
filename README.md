家計支出予測アプリ
概要
総務省家計調査データを利用して、 翌月の家計支出を予測するWebアプリです。

使用技術
Python
Pandas
Scikit-learn
Streamlit
Plotly
モデル
RandomForestRegressor

評価
MAEで評価

移動平均法との比較を実施

実行方法
pip install -r requirements.txt
python src/make_dataset.py
python src/train.py
python src/evaluate.py
python -m streamlit run app.py