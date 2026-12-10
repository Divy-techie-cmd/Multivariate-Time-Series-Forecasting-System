import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, r2_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .generate_data import ENGINEERED, FEATURES, IS_CLF, TARGET


def add_features(df):
    X = df[list(FEATURES)].copy()
    for name, expr in ENGINEERED.items():
        X[name] = X.eval(expr, engine="python")
    return X


def candidates():
    forest = dict(n_estimators=100, min_samples_leaf=3, random_state=42)
    if IS_CLF:
        return {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                "Random Forest": RandomForestClassifier(**forest),
                "Extra Trees": ExtraTreesClassifier(**forest),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42)}
    return {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
            "Random Forest": RandomForestRegressor(**forest),
            "Extra Trees": ExtraTreesRegressor(**forest),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42)}


def train(df):
    X, y = add_features(df), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if IS_CLF else None)
    scoring = "roc_auc" if IS_CLF else "neg_root_mean_squared_error"
    rows, models = [], {}
    for name, model in candidates().items():
        cv = cross_val_score(model, X_train, y_train, cv=3, scoring=scoring).mean()
        models[name] = model.fit(X_train, y_train)
        pred = model.predict(X_test)
        if IS_CLF:
            m = {"CV ROC-AUC": cv, "ROC-AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
                 "F1": f1_score(y_test, pred), "Accuracy": accuracy_score(y_test, pred)}
        else:
            m = {"CV RMSE": -cv, "RMSE": root_mean_squared_error(y_test, pred),
                 "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)}
        rows.append({"Model": name, **m})
    # The winner is chosen by cross-validation, so the test set stays unbiased.
    key = "CV ROC-AUC" if IS_CLF else "CV RMSE"
    board = pd.DataFrame(rows).sort_values(key, ascending=not IS_CLF).round(4)
    best = board.iloc[0]["Model"]
    return models[best], best, board, X_test, y_test


def predict(model, values):
    """Return the probability (classification) or value (regression) for each row."""
    X = add_features(pd.DataFrame(values))
    return model.predict_proba(X)[:, 1] if IS_CLF else np.asarray(model.predict(X))
