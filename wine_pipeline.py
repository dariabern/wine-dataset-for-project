"""
Wine Quality Prediction Pipeline
Модуль с функциями загрузки, валидации, предобработки, обучения и оценки модели.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_absolute_error
from typing import Tuple, Dict, Any, List, Optional


# Обязательные столбцы датасета
REQUIRED_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "quality",
]

FEATURE_COLUMNS = [c for c in REQUIRED_COLUMNS if c != "quality"]
TARGET_COLUMN = "quality"
ALLOWED_QUALITY_VALUES = {3, 4, 5, 6, 7, 8, 9}


class DataValidationError(Exception):
    """Ошибка валидации данных."""
    pass


class FileNotFoundErrorCustom(Exception):
    """Ошибка отсутствия файла."""
    pass


def load_data(filepath: str) -> pd.DataFrame:
    """
    Загружает данные из CSV-файла (разделитель ';').
    
    Parameters
    ----------
    filepath : str
        Путь к CSV-файлу.
    
    Returns
    -------
    pd.DataFrame
        Загруженный датафрейм.
    
    Raises
    ------
    FileNotFoundErrorCustom
        Если файл не найден.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundErrorCustom(f"Файл не найден: {filepath}")
    
    try:
        df = pd.read_csv(filepath, sep=";")
    except Exception as e:
        raise ValueError(f"Ошибка чтения файла {filepath}: {e}")
    
    return df


def validate_data(df: pd.DataFrame) -> None:
    """
    Проверяет состав столбцов и допустимость значений.
    
    Parameters
    ----------
    df : pd.DataFrame
        Датафрейм для проверки.
    
    Raises
    ------
    DataValidationError
        Если обнаружена проблема в столбцах или значениях.
    """
    # Проверка наличия обязательных столбцов
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise DataValidationError(
            f"Отсутствуют обязательные столбцы: {sorted(missing_cols)}. "
            f"Проблема обнаружена в столбцах: {sorted(missing_cols)}"
        )
    
    # Проверка лишних столбцов (не критично, но можно предупредить)
    extra_cols = set(df.columns) - set(REQUIRED_COLUMNS)
    if extra_cols:
        # Не останавливаем, просто игнорируем
        pass
    
    # Проверка типов и значений в числовых столбцах признаков
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            continue
        # Проверка, что столбец числовой
        if not pd.api.types.is_numeric_dtype(df[col]):
            # Попытка преобразовать
            try:
                pd.to_numeric(df[col], errors="raise")
            except (ValueError, TypeError):
                raise DataValidationError(
                    f"Недопустимое (нечисловое) значение в столбце '{col}'. "
                    f"Проблема обнаружена в столбце: {col}"
                )
        
        # Проверка на NaN после возможного преобразования
        if df[col].isna().any():
            # Разрешаем пропуски — они будут обработаны в предобработке
            pass
    
    # Проверка целевого столбца
    if TARGET_COLUMN in df.columns:
        # Проверка, что quality — числовой или может быть приведён
        try:
            quality_series = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
        except (ValueError, TypeError):
            raise DataValidationError(
                f"Недопустимое (нечисловое) значение в столбце '{TARGET_COLUMN}'. "
                f"Проблема обнаружена в столбце: {TARGET_COLUMN}"
            )
        
        # Проверка допустимых меток качества
        unique_qualities = set(quality_series.dropna().astype(int).unique())
        invalid = unique_qualities - ALLOWED_QUALITY_VALUES
        if invalid:
            raise DataValidationError(
                f"Неизвестная метка целевого класса в столбце '{TARGET_COLUMN}': {sorted(invalid)}. "
                f"Допустимые значения: {sorted(ALLOWED_QUALITY_VALUES)}. "
                f"Проблема обнаружена в столбце: {TARGET_COLUMN}"
            )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Очистка данных по шагам из WINE_audit-2.ipynb:
    1. Заполнение пропусков медианой (если есть).
    2. Удаление полных дубликатов.

    Parameters
    ----------
    df : pd.DataFrame
        Исходный датафрейм.

    Returns
    -------
    pd.DataFrame
        Очищенный датафрейм.
    """
    df = df.copy()

    # 1. Пропуски → медиана (как в audit cell 4)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                med = df[col].median()
                if pd.isna(med):
                    med = 0.0
                df[col] = df[col].fillna(med)

    # 2. Дубликаты (как в audit cell 5)
    df = df.drop_duplicates().reset_index(drop=True)

    return df


def preprocess(
    df: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = True,
) -> Tuple[pd.DataFrame, Optional[StandardScaler]]:
    """
    Предобработка данных:
    1. Заполнение пропусков медианой (по обучающей выборке, если scaler уже обучен — используем сохранённые медианы).
    2. Масштабирование признаков (StandardScaler).
    
    Parameters
    ----------
    df : pd.DataFrame
        Исходный датафрейм.
    scaler : StandardScaler or None
        Уже обученный скейлер (для тестовой выборки).
    fit_scaler : bool
        Обучать ли скейлер на текущих данных.
    
    Returns
    -------
    Tuple[pd.DataFrame, Optional[StandardScaler]]
        Предобработанный датафрейм и (возможно обновлённый) скейлер.
    """
    df = df.copy()
    
    # 1. Заполнение пропусков медианой
    # Если fit_scaler=True — считаем медианы по текущим данным (train)
    # Иначе используем медианы, сохранённые в scaler (хак: храним в scaler.medians_)
    if fit_scaler:
        medians = {}
        for col in FEATURE_COLUMNS:
            if col in df.columns:
                med = df[col].median()
                if pd.isna(med):
                    med = 0.0
                medians[col] = med
                df[col] = df[col].fillna(med)
        # Сохраним медианы в атрибуте скейлера позже
    else:
        # Используем сохранённые медианы
        if scaler is not None and hasattr(scaler, "medians_"):
            for col, med in scaler.medians_.items():
                if col in df.columns:
                    df[col] = df[col].fillna(med)
        else:
            # Fallback — заполняем 0
            for col in FEATURE_COLUMNS:
                if col in df.columns:
                    df[col] = df[col].fillna(0.0)
    
    # 2. Масштабирование
    feature_data = df[FEATURE_COLUMNS].values.astype(float)
    
    if fit_scaler:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(feature_data)
        # Сохраняем медианы в скейлере для последующего использования
        scaler.medians_ = medians
    else:
        if scaler is None:
            raise ValueError("Для transform необходим обученный scaler")
        scaled = scaler.transform(feature_data)
    
    df_scaled = df.copy()
    df_scaled[FEATURE_COLUMNS] = scaled
    
    return df_scaled, scaler


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Разбивает данные на обучающую и тестовую выборки.
    Сохраняет соответствие индексов и целевых значений.
    
    Parameters
    ----------
    df : pd.DataFrame
        Полный датафрейм (уже с целевым столбцом).
    test_size : float
        Доля тестовой выборки.
    random_state : int
        Seed для воспроизводимости.
    
    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)
    
    # stratify только если каждый класс встречается ≥ 2 раз
    stratify_arg = None
    if y.nunique() > 1:
        min_count = y.value_counts().min()
        if min_count >= 2:
            stratify_arg = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    
    return X_train, X_test, y_train, y_test


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    Обучает модель RandomForestClassifier.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Признаки обучающей выборки.
    y_train : pd.Series
        Целевые значения.
    random_state : int
        Seed.
    
    Returns
    -------
    RandomForestClassifier
        Обученная модель.
    """
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def predict(model: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """
    Делает прогнозы модели.
    
    Parameters
    ----------
    model : RandomForestClassifier
        Обученная модель.
    X : pd.DataFrame
        Признаки.
    
    Returns
    -------
    np.ndarray
        Предсказанные метки.
    """
    return model.predict(X)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Вычисляет метрики качества.
    
    Parameters
    ----------
    y_true : array-like
        Истинные значения.
    y_pred : array-like
        Прогнозы.
    
    Returns
    -------
    dict
        Словарь с метриками: accuracy, mae.
    """
    acc = accuracy_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "mae": float(mae),
    }


def run_pipeline(
    filepath: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Полный пайплайн: загрузка → валидация → предобработка → разбиение →
    обучение → прогноз → метрики.
    
    Parameters
    ----------
    filepath : str
        Путь к CSV-файлу.
    test_size : float
        Доля теста.
    random_state : int
        Seed.
    
    Returns
    -------
    dict
        Результаты: predictions, metrics, n_test_samples и др.
    """
    # 1. Загрузка (как в WINE_audit-2)
    df = load_data(filepath)
    
    # 2. Валидация столбцов и значений
    validate_data(df)
    
    # 3. Очистка: пропуски → медиана, удаление дубликатов (WINE_audit-2)
    df = clean_data(df)
    
    # 4. Разбиение (до масштабирования, чтобы не было утечки)
    X_train_raw, X_test_raw, y_train, y_test = split_data(
        df, test_size=test_size, random_state=random_state
    )
    
    # Собираем обратно для удобства предобработки
    train_df = X_train_raw.copy()
    train_df[TARGET_COLUMN] = y_train
    test_df = X_test_raw.copy()
    test_df[TARGET_COLUMN] = y_test
    
    # 5. Предобработка (масштабирование)
    train_processed, scaler = preprocess(train_df, fit_scaler=True)
    test_processed, _ = preprocess(test_df, scaler=scaler, fit_scaler=False)
    
    X_train = train_processed[FEATURE_COLUMNS]
    X_test = test_processed[FEATURE_COLUMNS]
    
    # 6. Обучение
    model = train_model(X_train, y_train, random_state=random_state)
    
    # 7. Прогноз
    y_pred = predict(model, X_test)
    
    # 8. Метрики
    metrics = compute_metrics(y_test.values, y_pred)
    
    return {
        "predictions": y_pred,
        "y_test": y_test.values,
        "metrics": metrics,
        "n_test_samples": len(y_test),
        "model": model,
        "scaler": scaler,
    }


if __name__ == "__main__":
    # Быстрый запуск на реальных данных
    result = run_pipeline("winequality-white.csv")
    print("Метрики на полном датасете:")
    print(result["metrics"])
    print(f"Число объектов в тесте: {result['n_test_samples']}")
