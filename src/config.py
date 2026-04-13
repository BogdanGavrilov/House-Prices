from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """
    Single source of truth for all pipeline parameters.
    To adapt the pipeline to a new project, start here.
    """

    # --- Пути ---
    project_dir: Path = Path(".")
    data_dir: Path = project_dir / "data"
    output_dir: Path = project_dir / "outputs"

    train_path: Path = data_dir / "train.csv"
    test_path: Path = data_dir / "test.csv"

    metrics_dir: Path = output_dir / "metrics"
    models_dir: Path = output_dir / "models"
    submissions_dir: Path = output_dir / "submissions"

    # --- Данные ---
    target_col: str = "SalePrice"
    id_col: str = "Id"

    # --- Эксперимент ---
    n_folds: int = 5
    random_state: int = 42
    use_log_target: bool = True          # log1p(target) → улучшает метрику RMSLE
    remove_outliers_flag: bool = True

    # --- Выбор финальной модели ---
    # Если use_best_cv_model_for_final_fit=False, используется main_model_name.
    main_model_name: str = "lightgbm"
    use_best_cv_model_for_final_fit: bool = False

    # --- Тюнинг гиперпараметров ---
    enable_tuning: bool = True
    tuning_model_name: str = "lightgbm"
    tuning_n_iter: int = 20
    tuning_verbose: int = 1

    # --- Сохранение артефактов ---
    save_metrics: bool = True
    save_model: bool = True
    save_submission: bool = True

    # --- Нейронная сеть (MLPNet) ---
    nn_hidden_dims: tuple = (256, 128, 64)  # размеры скрытых слоёв
    nn_dropout: float = 0.3                 # вероятность Dropout
    nn_lr: float = 1e-3                     # начальный learning rate (Adam)
    nn_epochs: int = 500                    # максимум эпох (early stopping остановит раньше)
    nn_batch_size: int = 128
    nn_patience: int = 30                   # эпох без улучшения val RMSE до остановки
    nn_val_fraction: float = 0.2            # доля train для внутренней валидации
    nn_device: str = "cpu"                  # "cpu" или "cuda"
