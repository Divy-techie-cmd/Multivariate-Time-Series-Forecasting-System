import joblib
import pandas as pd
import streamlit as st
from main import OUT, run
from src.data_loader import load_data
from src.generate_data import FEATURES, IS_CLF, TARGET, TITLE, is_whole
from src.model import predict

st.set_page_config(page_title=TITLE, layout="wide")
st.title(TITLE)
st.caption("Demo built on synthetic data.")

if not (OUT / "best_model.joblib").exists():
    with st.spinner("Training models for the first run..."):
        run()
bundle = joblib.load(OUT / "best_model.joblib")
board = pd.read_csv(OUT / "leaderboard.csv")
results = pd.read_csv(OUT / "results.csv")
data = load_data()

a, b, c = st.columns(3)
a.metric("Records", f"{len(data):,}")
b.metric("Best model", bundle["name"])
metric = "ROC-AUC" if IS_CLF else "R2"
c.metric(f"Test {metric}", f"{board.iloc[0][metric]:.3f}")

form_tab, charts_tab, models_tab, results_tab = st.tabs(["Predict", "Analytics", "Models", "Results"])
with form_tab:
    with st.form("predict"):
        values = {}
        for name, (low, high, _) in FEATURES.items():
            cast = int if is_whole(name, low, high) else float
            low, high = cast(low), cast(high)
            values[name] = [st.number_input(name.replace("_", " ").capitalize(), low, high, cast((low + high) / 2),
                                            format="%d" if cast is int else "%.4f")]
        if st.form_submit_button("Predict"):
            output = predict(bundle["model"], values)[0]
            st.success(f"Probability of {TARGET}: {output:.1%}" if IS_CLF else f"Predicted {TARGET}: {output:.2f}")
with charts_tab:
    st.subheader("Target distribution")
    bins = data[TARGET] if IS_CLF else pd.cut(data[TARGET], 15).map(lambda i: round(i.mid))
    st.bar_chart(bins.value_counts().sort_index())
    st.subheader("Feature importance")
    st.bar_chart(pd.read_csv(OUT / "feature_importance.csv", index_col=0))
    feature = st.selectbox("Compare a feature with the target", list(FEATURES))
    st.scatter_chart(data, x=feature, y=TARGET)
with models_tab:
    st.dataframe(board, hide_index=True)
    st.bar_chart(board.set_index("Model")["ROC-AUC" if IS_CLF else "RMSE"])
with results_tab:
    st.dataframe(results)
    st.download_button("Download results CSV", results.to_csv(index=False), "results.csv", "text/csv")
