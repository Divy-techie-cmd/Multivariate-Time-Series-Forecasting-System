from pathlib import Path
import numpy as np
import pandas as pd

TITLE = 'Domain LLM Fine-Tuning'
TARGET = 'eval_score'
IS_CLF = False
TARGET_SPEC = (30,95)  # positive rate, or (min, max)
FEATURES = {'train_examples': (100, 50000, 1.2), 'learning_rate_e5': (0.1, 10, -0.5), 'epochs': (1, 10, 0.5), 'data_quality': (0, 1, 1.5)}  # name: (low, high, effect)
ENGINEERED = {'effective_examples': 'train_examples*data_quality', 'lr_epochs': 'learning_rate_e5*epochs'}
PATH = Path(__file__).resolve().parents[1] / "data" / "dataset.csv"


def is_whole(name, low, high):
    ints = isinstance(low, int) and isinstance(high, int)
    return ints and (high - low > 2 or name == "promo")


def generate(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df, score = pd.DataFrame(), np.zeros(n)
    for name, (low, high, effect) in FEATURES.items():
        u = rng.beta(2, 2, n)
        values = low + u * (high - low)
        whole = is_whole(name, low, high)
        df[name] = values.round() if whole else values.round(4)
        score += effect * (u - 0.5) / 0.22
    names = list(FEATURES)
    z = (df - df.mean()) / df.std()
    score += 0.5 * z[names[0]] * z[names[1]] + rng.normal(0, 1, n)
    if IS_CLF:
        df[TARGET] = (score > np.quantile(score, 1 - TARGET_SPEC)).astype(int)
    else:
        low, high = TARGET_SPEC
        scaled = (score - score.min()) / (score.max() - score.min())
        df[TARGET] = (low + scaled * (high - low)).round(2)
    PATH.parent.mkdir(exist_ok=True)
    df.to_csv(PATH, index=False)
    return PATH


if __name__ == "__main__":
    print(generate())
