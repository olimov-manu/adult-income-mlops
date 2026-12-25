"""Загрузка, очистка и разбиение данных."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from adult_income.config import SplitParams

TARGET = "class"
POSITIVE_CLASS = ">50K"
# fnlwgt - вес наблюдения в переписи, education_num дублирует education
DROP_COLUMNS = ["fnlwgt", "education_num"]
MARITAL_STATUS_GROUPS = {
    "Divorced": "divorced",
    "Married-AF-spouse": "married",
    "Married-civ-spouse": "married",
    "Married-spouse-absent": "married",
    "Never-married": "not married",
    "Separated": "not married",
    "Widowed": "not married",
}


def load_raw(path: Path) -> pd.DataFrame:
    """Читает CSV; значения в файле начинаются с пробела, а пропуски записаны как «?»."""
    return pd.read_csv(path, skipinitialspace=True, na_values="?")


def clean(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Удаляет лишние признаки, укрупняет семейное положение, переводит цель в 0/1."""
    df = df_raw.drop(columns=DROP_COLUMNS)
    df["marital_status"] = df["marital_status"].map(MARITAL_STATUS_GROUPS)
    if TARGET in df.columns:
        df[TARGET] = (df[TARGET] == POSITIVE_CLASS).astype(int)
    return df


def split(df: pd.DataFrame, params: SplitParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит данные на обучающую и тестовую части с сохранением доли классов."""
    train_df, test_df = train_test_split(
        df, test_size=params.test_size, random_state=params.random_state, stratify=df[TARGET]
    )
    return train_df, test_df
