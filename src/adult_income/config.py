"""Параметры эксперимента и их чтение из YAML."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SplitParams:
    """Параметры разбиения на обучающую и тестовую выборки."""

    test_size: float
    random_state: int


@dataclass(frozen=True)
class ModelParams:
    """Гиперпараметры дерева решений."""

    criterion: str
    max_depth: int
    min_samples_leaf: int
    random_state: int


@dataclass(frozen=True)
class Params:
    """Все параметры пайплайна."""

    split: SplitParams
    model: ModelParams


def load_params(path: Path) -> Params:
    """Читает параметры; лишний или пропущенный ключ вызывает TypeError."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Params(split=SplitParams(**raw["split"]), model=ModelParams(**raw["model"]))
