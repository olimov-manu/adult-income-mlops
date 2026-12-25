"""Построение, обучение и оценка модели."""

from dataclasses import asdict

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from adult_income.config import ModelParams
from adult_income.data import TARGET

CATEGORICAL = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]
NUMERIC = ["age", "capital_gain", "capital_loss", "hours_per_week"]


def build_model(params: ModelParams) -> Pipeline:
    """Собирает предобработку и дерево в один объект, чтобы кодировщик не видел тест."""
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    preprocess = ColumnTransformer(
        [("categorical", categorical, CATEGORICAL), ("numeric", "passthrough", NUMERIC)]
    )
    return Pipeline(
        [("preprocess", preprocess), ("tree", DecisionTreeClassifier(**asdict(params)))]
    )


def train(train_df: pd.DataFrame, params: ModelParams) -> Pipeline:
    """Обучает модель на обучающей выборке."""
    model = build_model(params)
    model.fit(train_df[CATEGORICAL + NUMERIC], train_df[TARGET])
    return model


def predict_proba(model: Pipeline, df: pd.DataFrame) -> pd.Series:
    """Возвращает вероятность дохода выше 50K для каждой строки."""
    probability = model.predict_proba(df[CATEGORICAL + NUMERIC])[:, 1]
    return pd.Series(probability, index=df.index, name="probability")


def evaluate(model: Pipeline, test_df: pd.DataFrame) -> dict[str, float]:
    """Считает метрики качества на тестовой выборке."""
    target = test_df[TARGET]
    probability = predict_proba(model, test_df)
    predicted = (probability > 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted),
        "recall": recall_score(target, predicted),
        "f1": f1_score(target, predicted),
        "roc_auc": roc_auc_score(target, probability),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}
