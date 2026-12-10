from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from src.data_loader import load_data
from src.generate_data import IS_CLF, TARGET
from src.model import train

OUT = Path(__file__).parent / "outputs"


def save_chart(series, title, filename):
    ax = series.plot.barh(figsize=(8, 4), title=title, color="#2f6f8f")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / filename)
    plt.close(ax.figure)


def run():
    OUT.mkdir(exist_ok=True)
    model, best, board, X_test, y_test = train(load_data())
    board.to_csv(OUT / "leaderboard.csv", index=False)
    results = X_test.copy()
    results["actual"] = y_test
    results["predicted"] = model.predict(X_test)
    if IS_CLF:
        results["probability"] = model.predict_proba(X_test)[:, 1]
    results.to_csv(OUT / "results.csv", index=False)
    metric = "ROC-AUC" if IS_CLF else "RMSE"
    save_chart(board.set_index("Model")[metric], f"Test {metric} by model", "model_comparison.png")
    imp = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
    importance = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
    save_chart(importance, f"Feature importance for {TARGET}", "feature_importance.png")
    importance.rename("importance").to_csv(OUT / "feature_importance.csv")
    joblib.dump({"model": model, "name": best}, OUT / "best_model.joblib")
    print(board.to_string(index=False))
    print("Best model:", best)


if __name__ == "__main__":
    run()
