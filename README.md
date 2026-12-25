# Adult Income: прогноз уровня дохода

Учебный проект по дисциплине «Управление конфигурацией ПО». Модель по данным переписи
предсказывает, превышает ли годовой доход человека 50 тысяч долларов.

За основу взят учебный кейс из репозитория преподавателя
[develop_ml_course](https://github.com/amalrik1/develop_ml_course/tree/main/sprint2/flask).

## Данные

`data/raw/adults.csv` - датасет [Adult](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset):
48 842 строки, 14 признаков и целевая колонка `class`.

## Состав

- `notebooks/adult_model.ipynb` - исходный ноутбук кейса (вывод ячеек очищен);
- `adult_model.py` - тот же расчёт в виде скрипта.

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux, macOS
pip install -r requirements.txt
python adult_model.py
```
