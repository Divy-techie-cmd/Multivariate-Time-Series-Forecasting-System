import pandas as pd
from .generate_data import PATH, generate


def load_data():
    if not PATH.exists():
        generate()
    return pd.read_csv(PATH)
