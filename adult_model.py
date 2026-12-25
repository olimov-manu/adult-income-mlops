"""Обучение дерева решений на датасете Adult Income."""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path("data/raw/adults.csv")
MODEL_PATH = Path("model.pkl")
TARGET = "class"
DROP_COLUMNS = ["fnlwgt", "education_num"]
CATEGORICAL_COLUMNS = [
    "workclass",
    "race",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "sex",
    "native_country",
    TARGET,
]
MARITAL_STATUS_GROUPS = {
    "Divorced": "divorced",
    "Married-AF-spouse": "married",
    "Married-civ-spouse": "married",
    "Married-spouse-absent": "married",
    "Never-married": "not married",
    "Separated": "not married",
    "Widowed": "not married",
}
RANDOM_STATE = 100


def load_data(path: Path) -> pd.DataFrame:
    """Читает CSV; значения в файле начинаются с пробела, а пропуски записаны как «?»."""
    return pd.read_csv(path, skipinitialspace=True, na_values="?")


def preprocess(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Заполняет пропуски модой, укрупняет семейное положение и кодирует категории."""
    df = df_raw.drop(columns=DROP_COLUMNS)
    df = df.fillna(df.mode().iloc[0])
    df["marital_status"] = df["marital_status"].map(MARITAL_STATUS_GROUPS)
    for column in CATEGORICAL_COLUMNS:
        df[column] = LabelEncoder().fit_transform(df[column])
    return df


def train(features: pd.DataFrame, target: pd.Series) -> DecisionTreeClassifier:
    """Обучает дерево решений."""
    model = DecisionTreeClassifier(
        criterion="entropy",
        random_state=RANDOM_STATE,
        max_depth=10,
        min_samples_leaf=5,
    )
    model.fit(features, target)
    return model


def main() -> None:
    """Запускает весь расчёт: данные, обучение, метрики, сохранение модели."""
    df = preprocess(load_data(DATA_PATH))
    x_train, x_test, y_train, y_test = train_test_split(
        df.drop(columns=TARGET), df[TARGET], test_size=0.3, random_state=RANDOM_STATE
    )
    model = train(x_train, y_train)
    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]

    print(f"Accuracy: {accuracy_score(y_test, predicted):.4f}")
    print(f"F1:       {f1_score(y_test, predicted):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, probability):.4f}")

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)


if __name__ == "__main__":
    main()
