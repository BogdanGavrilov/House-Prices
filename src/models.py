from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.nn_model import build_neural_net


# ---------------------------------------------------------------------------
# Линейные модели
# RobustScaler используется вместо StandardScaler — он устойчив к выбросам,
# так как масштабирует по медиане и IQR, а не по среднему и std.
# ---------------------------------------------------------------------------

def build_ridge():
    return Pipeline(steps=[
        ("scaler", RobustScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])


def build_lasso(random_state: int):
    return Pipeline(steps=[
        ("scaler", RobustScaler()),
        ("lasso", Lasso(alpha=0.0005, random_state=random_state, max_iter=10000)),
    ])


def build_elasticnet(random_state: int):
    # l1_ratio=0.9 — смесь Lasso/Ridge с акцентом на L1-регуляризацию (отбор признаков)
    return Pipeline(steps=[
        ("scaler", RobustScaler()),
        ("elasticnet", ElasticNet(
            alpha=0.0005, l1_ratio=0.9,
            random_state=random_state, max_iter=10000,
        )),
    ])


# ---------------------------------------------------------------------------
# Градиентный бустинг
# ---------------------------------------------------------------------------

def build_lightgbm(random_state: int):
    return LGBMRegressor(
        objective="regression",
        n_estimators=3000,
        learning_rate=0.01,     # низкий lr + много деревьев → лучше обобщение
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


# ---------------------------------------------------------------------------
# Стекинг-ансамбль
# Базовые модели предсказывают, мета-модель (Ridge) учится на их предсказаниях.
# passthrough=False: мета-модель видит только out-of-fold предсказания базовых моделей.
# ---------------------------------------------------------------------------

def build_stacking(random_state: int):
    return StackingRegressor(
        estimators=[
            ("ridge", build_ridge()),
            ("lasso", build_lasso(random_state)),
            ("elasticnet", build_elasticnet(random_state)),
            ("lgbm", build_lightgbm(random_state)),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


# ---------------------------------------------------------------------------
# Реестр моделей
# Добавь новую модель здесь, чтобы она автоматически попала в CV и selection.
# ---------------------------------------------------------------------------

def get_models(random_state: int = 42, config=None) -> dict:
    models = {
        "dummy_median": DummyRegressor(strategy="median"),  # baseline
        "ridge": build_ridge(),
        "lasso": build_lasso(random_state),
        "elasticnet": build_elasticnet(random_state),
        "lightgbm": build_lightgbm(random_state),
        "stacking": build_stacking(random_state),
    }
    if config is not None:
        models["neural_net"] = build_neural_net(config, random_state)
    return models


def get_model_by_name(model_name: str, random_state: int = 42, config=None):
    models = get_models(random_state=random_state, config=config)
    if model_name not in models:
        available = ", ".join(models.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")
    return models[model_name]
