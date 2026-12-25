"""Командная строка пакета: отдельные шаги пайплайна и запуск целиком."""

import json
from pathlib import Path

import click
import joblib
import pandas as pd

from adult_income import data, model
from adult_income.config import load_params

INPUT_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)
OUTPUT_FILE = click.Path(dir_okay=False, path_type=Path)
params_option = click.option(
    "--params",
    "params_path",
    type=INPUT_FILE,
    default="params.yaml",
    show_default=True,
    help="YAML с параметрами эксперимента.",
)


def _prepare_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@click.group()
def cli() -> None:
    """Прогноз уровня дохода по датасету Adult."""


@cli.command()
@click.argument("raw_path", type=INPUT_FILE)
@click.argument("train_path", type=OUTPUT_FILE)
@click.argument("test_path", type=OUTPUT_FILE)
@params_option
def prepare(raw_path: Path, train_path: Path, test_path: Path, params_path: Path) -> None:
    """Очистить RAW_PATH и разделить на TRAIN_PATH и TEST_PATH."""
    df = data.clean(data.load_raw(raw_path))
    train_df, test_df = data.split(df, load_params(params_path).split)
    train_df.to_csv(_prepare_parent(train_path), index=False)
    test_df.to_csv(_prepare_parent(test_path), index=False)
    click.echo(f"Обучающая выборка: {len(train_df)} строк, тестовая: {len(test_df)}")


@cli.command()
@click.argument("train_path", type=INPUT_FILE)
@click.argument("model_path", type=OUTPUT_FILE)
@params_option
def train(train_path: Path, model_path: Path, params_path: Path) -> None:
    """Обучить модель на TRAIN_PATH и сохранить в MODEL_PATH."""
    fitted = model.train(pd.read_csv(train_path), load_params(params_path).model)
    joblib.dump(fitted, _prepare_parent(model_path))
    click.echo(f"Модель сохранена: {model_path}")


@cli.command()
@click.argument("model_path", type=INPUT_FILE)
@click.argument("test_path", type=INPUT_FILE)
@click.argument("metrics_path", type=OUTPUT_FILE)
def evaluate(model_path: Path, test_path: Path, metrics_path: Path) -> None:
    """Оценить MODEL_PATH на TEST_PATH и записать метрики в METRICS_PATH."""
    metrics = model.evaluate(joblib.load(model_path), pd.read_csv(test_path))
    text = json.dumps(metrics, indent=2)
    _prepare_parent(metrics_path).write_text(text + "\n", encoding="utf-8")
    click.echo(text)


@cli.command()
@click.argument("model_path", type=INPUT_FILE)
@click.argument("input_path", type=INPUT_FILE)
@click.argument("output_path", type=OUTPUT_FILE)
def predict(model_path: Path, input_path: Path, output_path: Path) -> None:
    """Предсказать доход для сырых данных INPUT_PATH и записать в OUTPUT_PATH."""
    df = data.load_raw(input_path)
    df["probability"] = model.predict_proba(joblib.load(model_path), data.clean(df))
    df.to_csv(_prepare_parent(output_path), index=False)
    click.echo(f"Предсказания сохранены: {output_path}")


@cli.command()
@click.option("--raw", "raw_path", type=INPUT_FILE, default="data/raw/adults.csv")
@params_option
@click.pass_context
def run(ctx: click.Context, raw_path: Path, params_path: Path) -> None:
    """Выполнить весь пайплайн без Snakemake."""
    train_path = Path("data/processed/train.csv")
    test_path = Path("data/processed/test.csv")
    model_path = Path("models/model.joblib")
    ctx.invoke(
        prepare,
        raw_path=raw_path,
        train_path=train_path,
        test_path=test_path,
        params_path=params_path,
    )
    ctx.invoke(train, train_path=train_path, model_path=model_path, params_path=params_path)
    ctx.invoke(
        evaluate,
        model_path=model_path,
        test_path=test_path,
        metrics_path=Path("reports/metrics.json"),
    )
