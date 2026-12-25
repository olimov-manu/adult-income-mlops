# Adult Income: прогноз уровня дохода

[![CI](https://github.com/olimov-manu/adult-income-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/olimov-manu/adult-income-mlops/actions/workflows/ci.yml)

Учебный проект по дисциплине «Управление конфигурацией ПО». Модель по данным переписи
предсказывает, превышает ли годовой доход человека 50 тысяч долларов. За основу взят кейс из
репозитория преподавателя [develop_ml_course](https://github.com/amalrik1/develop_ml_course/tree/main/sprint2/flask).

## Установка

Нужен Python 3.11 или новее.

```bash
git clone git@github.com:olimov-manu/adult-income-mlops.git
cd adult-income-mlops
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux, macOS
pip install -e ".[dev,pipeline]"
```

## Запуск

Весь пайплайн одной командой:

```bash
snakemake --cores 1
```

Snakemake пересчитывает только то, что устарело после изменения данных или `params.yaml`. Без Snakemake то же
самое делает `adult-income run`.

Отдельные шаги:

| Команда | Что делает |
|---|---|
| `adult-income prepare` | очищает данные, делит на обучающую и тестовую выборки |
| `adult-income train` | обучает модель |
| `adult-income evaluate` | считает метрики |
| `adult-income predict` | предсказывает доход для нового CSV |

Аргументы показывает `adult-income <команда> --help`.

## Структура

Каталоги следуют шаблону [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).

```text
data/raw/            исходный датасет, не меняется
data/processed/      выборки, создаёт пайплайн (не в Git)
models/              обученная модель (не в Git)
reports/             metrics.json (не в Git)
notebooks/           исходный ноутбук кейса
docs/                аудит кода
src/adult_income/    пакет: config, data, model, cli
tests/               тесты
params.yaml          параметры эксперимента
Snakefile            пайплайн
```

## Результат

Дерево решений (entropy, глубина 10), тестовая выборка 30%:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.8542 | 0.7819 | 0.5419 | 0.6402 | 0.9000 |

## Работа с репозиторием

Ветка `main` защищена: изменения попадают в неё только через pull request, все обсуждения должны быть
закрыты, CI - пройден. CI проверяет стиль (black, isort, flake8), практики (pylint, bandit) и типы
(mypy), запускает тесты и полный пайплайн.
