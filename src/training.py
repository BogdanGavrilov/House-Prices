import joblib
import pandas as pd

from src.data import load_data
from src.evaluation import evaluate_models
from src.features import inverse_transform_target, remove_outliers, transform_target
from src.models import get_model_by_name, get_models
from src.preprocessing import preprocess_features
from src.tuning import search_results_to_dataframe, tune_model
from src.utils import ensure_dir, save_dataframe, save_json


def run_training_pipeline(config):
    """
    Orchestrates the full ML pipeline end-to-end:
    load → clean → preprocess → CV → (tune) → fit → predict → save.
    """
    # --- Подготовка директорий ---
    for d in [config.output_dir, config.metrics_dir, config.models_dir, config.submissions_dir]:
        ensure_dir(d)

    # --- Загрузка данных ---
    X_train, y_train, X_test, train_ids, test_ids = load_data(
        train_path=config.train_path,
        test_path=config.test_path,
        target_col=config.target_col,
        id_col=config.id_col,
    )

    # --- Очистка и трансформация таргета ---
    if config.remove_outliers_flag:
        X_train, y_train = remove_outliers(X_train, y_train)

    y_train = transform_target(y_train, use_log=config.use_log_target)

    # --- Препроцессинг признаков ---
    X_train_processed, X_test_processed = preprocess_features(
        X_train=X_train,
        X_test=X_test,
        id_col=config.id_col,
    )

    # --- Кросс-валидация всех моделей ---
    models = get_models(random_state=config.random_state, config=config)
    results_df = evaluate_models(
        models=models,
        X=X_train_processed,
        y=y_train,
        n_folds=config.n_folds,
        random_state=config.random_state,
    )

    best_model_name = results_df.iloc[0]["model_name"]
    best_cv_rmse = float(results_df.iloc[0]["cv_rmse_mean"])

    selected_model_name = (
        best_model_name if config.use_best_cv_model_for_final_fit else config.main_model_name
    )

    # --- Опциональный подбор гиперпараметров ---
    tuned_results_df = None
    best_params = None

    if config.enable_tuning:
        search = tune_model(
            model_name=config.tuning_model_name,
            X=X_train_processed,
            y=y_train,
            n_folds=config.n_folds,
            random_state=config.random_state,
            n_iter=config.tuning_n_iter,
            verbose=config.tuning_verbose,
        )
        # best_estimator_ из RandomizedSearchCV уже переобучен на полном train
        final_model = search.best_estimator_
        best_params = search.best_params_
        tuned_results_df = search_results_to_dataframe(search)
        selected_model_name = f"{config.tuning_model_name}_tuned"
    else:
        final_model = get_model_by_name(
            model_name=selected_model_name,
            random_state=config.random_state,
            config=config,
        )
        final_model.fit(X_train_processed, y_train)

    # --- Генерация предсказаний ---
    test_predictions = inverse_transform_target(
        final_model.predict(X_test_processed),
        use_log=config.use_log_target,
    )

    submission_df = pd.DataFrame({
        config.id_col: test_ids,
        config.target_col: test_predictions,
    })

    # --- Сохранение артефактов ---
    if config.save_metrics:
        save_dataframe(results_df, config.metrics_dir / "cv_results.csv")

        if tuned_results_df is not None:
            save_dataframe(
                tuned_results_df,
                config.metrics_dir / f"tuning_results_{config.tuning_model_name}.csv",
            )

        summary = {
            "best_cv_model": best_model_name,
            "best_cv_rmse": best_cv_rmse,
            "selected_final_model": selected_model_name,
            "use_best_cv_model_for_final_fit": config.use_best_cv_model_for_final_fit,
            "use_log_target": config.use_log_target,
            "remove_outliers_flag": config.remove_outliers_flag,
            "n_folds": config.n_folds,
            "random_state": config.random_state,
            "enable_tuning": config.enable_tuning,
            "tuning_model_name": config.tuning_model_name,
            "tuning_n_iter": config.tuning_n_iter,
        }
        if best_params is not None:
            summary["best_tuned_params"] = best_params

        save_json(summary, config.metrics_dir / "summary.json")

    if config.save_submission:
        save_dataframe(
            submission_df,
            config.submissions_dir / f"submission_{selected_model_name}.csv",
        )

    if config.save_model:
        joblib.dump(
            final_model,
            config.models_dir / f"{selected_model_name}_model.joblib",
        )

    print("Training pipeline finished.")
    print()
    print("Cross-validation results:")
    print(results_df)

    if best_params is not None:
        print()
        print("Best tuned params:")
        print(best_params)

    print()
    print(f"Best CV model: {best_model_name}")
    print(f"Selected final model: {selected_model_name}")
