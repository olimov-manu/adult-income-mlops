"""Проверки очистки данных, модели и командной строки."""

import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from adult_income import data
from adult_income.cli import cli
from adult_income.config import load_params

ROOT = Path(__file__).parents[1]
HEADER = (
    "age,workclass,fnlwgt,education,education_num,marital_status,occupation,relationship,"
    "race,sex,capital_gain,capital_loss,hours_per_week,native_country,class"
)
POOR = "25, ?,1, HS-grad,9, Never-married, Sales, Own-child, White, Male,0,0,20, ?, <=50K"
RICH = (
    "50, Private,1, Masters,14, Married-civ-spouse, Exec-managerial, Husband, White, Male,"
    "9000,0,50, United-States, >50K"
)


@pytest.fixture(name="raw_path")
def fixture_raw_path(tmp_path: Path) -> Path:
    """Небольшой CSV в формате исходного датасета."""
    path = tmp_path / "raw.csv"
    path.write_text("\n".join([HEADER, *[POOR, RICH] * 20]) + "\n", encoding="utf-8")
    return path


def test_load_raw_recognises_missing_values(raw_path: Path) -> None:
    """« ?» с ведущим пробелом читается как пропуск."""
    df = data.load_raw(raw_path)
    assert df["workclass"].isna().sum() == 20
    assert set(df["class"]) == {"<=50K", ">50K"}


def test_clean_groups_marital_status_and_encodes_target(raw_path: Path) -> None:
    """Семейное положение укрупнено, цель переведена в 0/1, лишние признаки удалены."""
    df = data.clean(data.load_raw(raw_path))
    assert set(df["marital_status"]) == {"not married", "married"}
    assert df["class"].tolist()[:2] == [0, 1]
    assert not set(data.DROP_COLUMNS) & set(df.columns)


def test_marital_groups_cover_dataset() -> None:
    """В датасете нет семейного положения, которого нет в словаре."""
    df = data.clean(data.load_raw(ROOT / "data/raw/adults.csv"))
    assert df["marital_status"].notna().all()


def test_unknown_param_is_rejected(tmp_path: Path) -> None:
    """Опечатка в params.yaml не проходит незамеченной."""
    text = (ROOT / "params.yaml").read_text(encoding="utf-8").replace("max_depth", "max_dept")
    path = tmp_path / "params.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(TypeError):
        load_params(path)


def test_cli_run_and_predict(
    raw_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Полный запуск создаёт метрики, а модель применяется к данным без целевой колонки."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    args = ["run", "--raw", str(raw_path), "--params", str(ROOT / "params.yaml")]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))["accuracy"] == 1.0

    pd.read_csv(raw_path).drop(columns="class").to_csv("new.csv", index=False)
    result = runner.invoke(cli, ["predict", "models/model.joblib", "new.csv", "out.csv"])
    assert result.exit_code == 0, result.output
    assert pd.read_csv("out.csv")["probability"].between(0, 1).all()
