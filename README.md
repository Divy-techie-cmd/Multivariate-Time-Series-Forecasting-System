# Domain LLM Fine-Tuning

## Overview
Estimates a fine-tuning run's score from its settings. No LLM is trained.

The project generates 2,000 synthetic records and predicts `eval_score` (regression). Scores show how well models recover simulated patterns, not real-world performance.

## Features
- Inputs: train_examples, learning_rate_e5, epochs, data_quality
- Engineered features: `effective_examples = train_examples*data_quality`, `lr_epochs = learning_rate_e5*epochs`
- Compares Linear Regression, Random Forest, Extra Trees and Gradient Boosting
- Picks the best model by 3-fold cross-validated RMSE, then reports held-out test scores
- Saves a leaderboard, results CSV, charts and the best model to `outputs/`
- Streamlit dashboard with prediction form, analytics and CSV download

## Project structure
```
Domain-LLM-Fine-Tuning/
├── README.md
├── app.py
├── main.py
├── requirements.txt
├── LICENSE
├── .gitignore
├── outputs/.gitkeep
└── src/
    ├── __init__.py
    ├── generate_data.py
    ├── data_loader.py
    └── model.py
```

## Run
Requires Python 3.10 or newer.
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.generate_data
python main.py
streamlit run app.py
```

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Streamlit, joblib

## Author
Divytosh Upadhyay, [GitHub](https://github.com/Divya-techie-cmd)
