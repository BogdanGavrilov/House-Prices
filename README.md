# House Prices

Предсказание стоимости недвижимости по характеристикам дома.  
Датасет: [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

**Метрика:** RMSE на логарифмированном таргете (эквивалентно RMSLE).

---

## Структура проекта

```
project/
├── data/                        # train.csv, test.csv
├── notebooks/
│   └── eda.ipynb                # разведочный анализ данных
├── outputs/
│   ├── metrics/                 # cv_results.csv, summary.json, tuning_results.csv
│   ├── models/                  # финальная модель (.joblib)
│   └── submissions/             # submission_<model>.csv
├── src/
│   ├── config.py                # все параметры проекта
│   ├── data.py                  # загрузка данных
│   ├── preprocessing.py         # очистка и кодирование признаков
│   ├── features.py              # трансформация таргета, feature engineering
│   ├── models.py                # определение моделей
│   ├── evaluation.py            # кросс-валидация
│   ├── tuning.py                # подбор гиперпараметров
│   ├── training.py              # основной цикл обучения
│   ├── nn_model.py              # MLP нейросеть (PyTorch)
│   └── utils.py                 # вспомогательные утилиты
├── main.py
├── requirements.txt
└── Makefile
```

---

## Модули

| Модуль | Что делает |
|---|---|
| `config.py` | Все параметры в одном месте: пути, метрика, гиперпараметры. |
| `data.py` | Читает `train.csv` / `test.csv`, возвращает X, y, ids. |
| `preprocessing.py` | Приводит типы, заполняет пропуски, применяет one-hot encoding. Train и test обрабатываются совместно, чтобы итоговые столбцы совпали. |
| `features.py` | Удаление выбросов, log/exp трансформация таргета, добавление новых признаков. |
| `models.py` | Фабричные функции для всех моделей и их реестр. |
| `evaluation.py` | Кросс-валидация всех моделей, возвращает таблицу с RMSE. |
| `tuning.py` | RandomizedSearchCV с настраиваемыми сетками параметров. |
| `training.py` | Склеивает все шаги: загрузка → обработка → CV → тюнинг → обучение → сохранение. |
| `nn_model.py` | MLP на PyTorch с BatchNorm, Dropout, early stopping и LR scheduling. Обёрнут в sklearn-интерфейс. |
| `utils.py` | Создание директорий, сохранение CSV и JSON. |

---

## Установка и запуск

```bash
pip install -r requirements.txt

python main.py
# или
make run
```

После запуска в `outputs/` появятся:
- `metrics/cv_results.csv` — RMSE всех моделей
- `metrics/summary.json` — параметры запуска и выбранная модель
- `metrics/tuning_results_<model>.csv` — результаты тюнинга (если включён)
- `models/<model>_model.joblib` — финальная модель
- `submissions/submission_<model>.csv` — файл для загрузки на Kaggle

---

## Конфигурация

Все параметры задаются в `src/config.py`. Основные:

```python
target_col = "SalePrice"         # целевая переменная
use_log_target = True            # применять log1p к таргету
main_model_name = "lightgbm"     # модель для финального обучения
enable_tuning = True             # включить подбор гиперпараметров
tuning_model_name = "lightgbm"
tuning_n_iter = 20
```

Доступные модели: `dummy_median`, `ridge`, `lasso`, `elasticnet`, `lightgbm`, `stacking`, `neural_net`.

Чтобы использовать лучшую по CV модель вместо фиксированной:
```python
use_best_cv_model_for_final_fit = True
```
