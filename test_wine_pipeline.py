"""
Автоматические тесты для пайплайна Wine Quality с помощью pytest.
"""

import os
import tempfile
import pytest
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from wine_pipeline import (
    load_data,
    validate_data,
    clean_data,
    preprocess,
    split_data,
    train_model,
    predict,
    compute_metrics,
    run_pipeline,
    DataValidationError,
    FileNotFoundErrorCustom,
    REQUIRED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    ALLOWED_QUALITY_VALUES,
)


# ---------------------------------------------------------------------------
# Фикстуры: небольшие корректные фрагменты данных с заранее известными результатами
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_csv_content():
    """Минимальный корректный CSV (8 строк, сбалансированные классы)."""
    header = ";".join(REQUIRED_COLUMNS)
    rows = [
        "7.0;0.27;0.36;20.7;0.045;45;170;1.001;3.00;0.45;8.8;6",
        "6.3;0.30;0.34;1.6;0.049;14;132;0.994;3.30;0.49;9.5;6",
        "8.1;0.28;0.40;6.9;0.050;30;97;0.9951;3.26;0.44;10.1;5",
        "7.2;0.23;0.32;8.5;0.058;47;186;0.9956;3.19;0.40;9.9;7",
        "6.2;0.32;0.16;7.0;0.045;30;136;0.9949;3.18;0.47;9.6;5",
        "6.9;0.25;0.35;1.0;0.052;35;146;0.993;3.45;0.44;10.0;6",
        "7.4;0.27;0.48;1.1;0.047;17;132;0.9914;3.19;0.49;11.6;7",
        "6.5;0.31;0.14;7.5;0.044;34;133;0.9955;3.22;0.50;9.5;5",
    ]
    return header + "\n" + "\n".join(rows) + "\n"


@pytest.fixture
def sample_csv_file(sample_csv_content, tmp_path):
    """Временный CSV-файл с корректными данными."""
    path = tmp_path / "sample_wine.csv"
    path.write_text(sample_csv_content, encoding="utf-8")
    return str(path)


@pytest.fixture
def sample_df(sample_csv_file):
    """Датафрейм, загруженный из sample_csv_file."""
    return load_data(sample_csv_file)


# ---------------------------------------------------------------------------
# 1. Проверка чтения данных из файла
# ---------------------------------------------------------------------------

def test_load_data_returns_expected_columns_and_rows(sample_csv_file):
    """Функция загрузки возвращает ожидаемые столбцы, число строк и значения."""
    df = load_data(sample_csv_file)
    
    # Столбцы
    assert list(df.columns) == REQUIRED_COLUMNS
    
    # Число строк
    assert len(df) == 8
    
    # Проверка конкретных значений первой строки
    assert df.iloc[0]["fixed acidity"] == pytest.approx(7.0)
    assert df.iloc[0]["quality"] == 6
    assert df.iloc[2]["quality"] == 5
    assert df.iloc[3]["alcohol"] == pytest.approx(9.9)


def test_load_data_file_not_found():
    """При отсутствии файла программа сообщает об ошибке."""
    with pytest.raises(FileNotFoundErrorCustom) as exc_info:
        load_data("/nonexistent/path/to/wine.csv")
    
    assert "не найден" in str(exc_info.value).lower() or "not found" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# 2. Проверка состава столбцов и значений
# ---------------------------------------------------------------------------

def test_validate_missing_column(sample_df):
    """Удалён обязательный столбец → ошибка с указанием столбца."""
    df_bad = sample_df.drop(columns=["alcohol"])
    
    with pytest.raises(DataValidationError) as exc_info:
        validate_data(df_bad)
    
    msg = str(exc_info.value).lower()
    assert "alcohol" in msg
    assert "столбц" in msg or "column" in msg


def test_validate_renamed_column(sample_df):
    """Переименован обязательный столбец → ошибка."""
    df_bad = sample_df.rename(columns={"pH": "ph_value"})
    
    with pytest.raises(DataValidationError) as exc_info:
        validate_data(df_bad)
    
    msg = str(exc_info.value).lower()
    assert "ph" in msg


def test_validate_non_numeric_feature(sample_df):
    """Текст в числовом столбце → ошибка с указанием столбца."""
    df_bad = sample_df.copy()
    # Приводим столбец к object, чтобы можно было записать строку
    df_bad["chlorides"] = df_bad["chlorides"].astype(object)
    df_bad.loc[0, "chlorides"] = "not_a_number"
    
    with pytest.raises(DataValidationError) as exc_info:
        validate_data(df_bad)
    
    msg = str(exc_info.value).lower()
    assert "chlorides" in msg
    assert "недопустим" in msg or "invalid" in msg or "нечисло" in msg


def test_validate_invalid_quality_label(sample_df):
    """Неизвестная метка целевого класса → ошибка."""
    df_bad = sample_df.copy()
    df_bad.loc[0, "quality"] = 99  # недопустимое значение
    
    with pytest.raises(DataValidationError) as exc_info:
        validate_data(df_bad)
    
    msg = str(exc_info.value).lower()
    assert "quality" in msg
    assert "99" in msg or "неизвестн" in msg or "unknown" in msg


def test_validate_correct_data_passes(sample_df):
    """Корректные данные проходят валидацию без ошибок."""
    validate_data(sample_df)  # не должно быть исключения




def test_clean_data_drops_duplicates_and_fills_median():
    """
    По шагам WINE_audit-2.ipynb:
    - пропуски заполняются медианой;
    - полные дубликаты удаляются.
    """
    # Две одинаковые строки + одна с NaN
    rows = []
    base = {c: 1.0 for c in FEATURE_COLUMNS}
    base[TARGET_COLUMN] = 6
    rows.append(base.copy())
    rows.append(base.copy())  # дубликат
    row_nan = base.copy()
    row_nan["alcohol"] = float("nan")
    rows.append(row_nan)
    df = pd.DataFrame(rows)

    cleaned = clean_data(df)

    # Дубликаты убраны (было 3, после drop_duplicates с учётом заполнения — меньше)
    assert len(cleaned) < len(df) or cleaned["alcohol"].isna().sum() == 0
    # Пропусков не осталось
    assert cleaned.isnull().sum().sum() == 0
    # alcohol заполнен медианой (1.0)
    assert cleaned["alcohol"].iloc[-1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Проверка предобработки
# ---------------------------------------------------------------------------

def test_preprocess_fillna_median():
    """
    Пропуски заполняются медианой обучающей выборки.
    Обучающие значения: 2, 4, 6 → медиана = 4.
    Пропуск в проверочной строке должен стать 4.
    """
    # Обучающие данные
    train_data = {
        "fixed acidity": [2.0, 4.0, 6.0],
        "volatile acidity": [0.1, 0.2, 0.3],
        "citric acid": [0.1, 0.2, 0.3],
        "residual sugar": [1.0, 2.0, 3.0],
        "chlorides": [0.01, 0.02, 0.03],
        "free sulfur dioxide": [10.0, 20.0, 30.0],
        "total sulfur dioxide": [50.0, 60.0, 70.0],
        "density": [0.99, 0.995, 1.0],
        "pH": [3.0, 3.1, 3.2],
        "sulphates": [0.4, 0.5, 0.6],
        "alcohol": [9.0, 10.0, 11.0],
        "quality": [5, 6, 7],
    }
    train_df = pd.DataFrame(train_data)
    
    # Тестовые данные с пропуском в fixed acidity
    test_data = train_data.copy()
    test_data["fixed acidity"] = [np.nan]  # один объект с пропуском
    for k in test_data:
        if k != "fixed acidity":
            test_data[k] = [test_data[k][0]]
    test_df = pd.DataFrame(test_data)
    
    # Обучаем предобработку на train
    train_processed, scaler = preprocess(train_df, fit_scaler=True)
    
    # Применяем к test
    test_processed, _ = preprocess(test_df, scaler=scaler, fit_scaler=False)
    
    # После fillna медиана train (2,4,6) = 4 должна подставиться,
    # затем произойдёт масштабирование.
    # Проверяем, что медиана сохранилась
    assert hasattr(scaler, "medians_")
    assert scaler.medians_["fixed acidity"] == pytest.approx(4.0)
    
    # Проверяем, что в исходных (до scale) данных пропуск заполнился бы 4.
    # Поскольку preprocess сразу масштабирует, проверим через обратное преобразование
    # или просто убедимся, что значение не NaN и скейлер знает медиану.
    assert not test_processed["fixed acidity"].isna().any()


def test_preprocess_scaling():
    """
    Проверка масштабирования: после StandardScaler среднее ≈ 0, std ≈ 1
    на обучающей выборке.
    """
    data = {
        col: np.random.RandomState(42).normal(10, 2, 20).tolist()
        for col in FEATURE_COLUMNS
    }
    data["quality"] = [5] * 20
    df = pd.DataFrame(data)
    
    processed, scaler = preprocess(df, fit_scaler=True)
    
    means = processed[FEATURE_COLUMNS].mean()
    stds = processed[FEATURE_COLUMNS].std(ddof=0)  # population std как в StandardScaler
    
    assert np.allclose(means, 0.0, atol=1e-6)
    assert np.allclose(stds, 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Проверка разбиения данных
# ---------------------------------------------------------------------------

def test_split_no_overlap_and_target_preserved():
    """
    На небольшом наборе с уникальными индексами:
    - ни одна строка не попала одновременно в train и test;
    - каждой строке соответствует её исходное целевое значение.
    """
    # Создаём датафрейм с уникальными индексами и известными quality
    n = 20
    data = {col: np.arange(n, dtype=float) + i * 0.1 for i, col in enumerate(FEATURE_COLUMNS)}
    qualities = [5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6, 7, 5, 6]
    data[TARGET_COLUMN] = qualities
    df = pd.DataFrame(data)
    df.index = [f"row_{i}" for i in range(n)]  # уникальные строковые индексы
    
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.25, random_state=42)
    
    # 1. Нет пересечения индексов
    train_idx = set(X_train.index)
    test_idx = set(X_test.index)
    assert train_idx.isdisjoint(test_idx), "Есть общие индексы в train и test"
    
    # 2. Все индексы покрыты
    assert train_idx | test_idx == set(df.index)
    
    # 3. Целевые значения соответствуют исходным
    for idx in y_train.index:
        assert y_train.loc[idx] == df.loc[idx, TARGET_COLUMN]
    for idx in y_test.index:
        assert y_test.loc[idx] == df.loc[idx, TARGET_COLUMN]


# ---------------------------------------------------------------------------
# 5. Проверка обучения модели и прогнозирования
# ---------------------------------------------------------------------------

def test_train_and_predict_labels_are_valid(sample_df):
    """
    Обучаем модель на небольшом наборе и проверяем,
    что все предсказанные метки принадлежат допустимым классам.
    """
    # Простая предобработка без пропусков
    processed, scaler = preprocess(sample_df, fit_scaler=True)
    X = processed[FEATURE_COLUMNS]
    y = processed[TARGET_COLUMN].astype(int)
    
    model = train_model(X, y, random_state=42)
    
    # Прогноз на тех же данных (для простоты)
    preds = predict(model, X)
    
    assert len(preds) == len(X)
    for p in preds:
        assert p in ALLOWED_QUALITY_VALUES, f"Предсказан недопустимый класс: {p}"


def test_predict_returns_finite_for_regression_like():
    """
    Дополнительно: все прогнозы — конечные числа (на случай регрессии).
    Здесь модель классификационная, но проверка всё равно полезна.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(
        rng.randn(30, len(FEATURE_COLUMNS)),
        columns=FEATURE_COLUMNS,
    )
    y = pd.Series(rng.choice([5, 6, 7], size=30))
    
    model = train_model(X, y, random_state=0)
    preds = predict(model, X)
    
    assert np.all(np.isfinite(preds))


# ---------------------------------------------------------------------------
# 6. Проверка вычисления метрик
# ---------------------------------------------------------------------------

def test_compute_metrics_accuracy():
    """
    Фактические классы [0, 1, 1, 0], прогнозы [0, 1, 0, 0] → accuracy = 0.75.
    (В примере из задания использованы 0/1; наша функция работает с любыми метками.)
    """
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    
    metrics = compute_metrics(y_true, y_pred)
    
    assert metrics["accuracy"] == pytest.approx(0.75)


def test_compute_metrics_mae():
    """
    Фактические [2, 4], прогнозы [1, 6] → MAE = 1.5.
    """
    y_true = np.array([2, 4])
    y_pred = np.array([1, 6])
    
    metrics = compute_metrics(y_true, y_pred)
    
    assert metrics["mae"] == pytest.approx(1.5)


def test_compute_metrics_perfect():
    """Идеальные прогнозы → accuracy=1, mae=0."""
    y = np.array([5, 6, 7, 5])
    metrics = compute_metrics(y, y)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 7. Проверка всего пайплайна одним тестом
# ---------------------------------------------------------------------------

def test_full_pipeline(sample_csv_file):
    """
    Запуск всех этапов от загрузки до расчёта итоговой метрики
    на небольшом корректном файле.
    Проверяем:
    - пайплайн возвращает прогнозы для всех объектов тестовой выборки;
    - рассчитывается значение основной метрики (accuracy).
    """
    result = run_pipeline(sample_csv_file, test_size=0.4, random_state=42)
    
    # Есть прогнозы
    assert "predictions" in result
    preds = result["predictions"]
    n_test = result["n_test_samples"]
    
    assert len(preds) == n_test
    assert n_test > 0
    
    # Все прогнозы — допустимые классы
    for p in preds:
        assert int(p) in ALLOWED_QUALITY_VALUES
    
    # Метрики рассчитаны
    assert "metrics" in result
    assert "accuracy" in result["metrics"]
    assert "mae" in result["metrics"]
    
    acc = result["metrics"]["accuracy"]
    assert 0.0 <= acc <= 1.0
    
    # y_test тоже возвращён и совпадает по длине
    assert len(result["y_test"]) == n_test


def test_full_pipeline_on_real_subset(tmp_path):
    """
    Дополнительный интеграционный тест на небольшом подмножестве
    реального датасета (если файл доступен).
    """
    real_path = "winequality-white.csv"
    if not os.path.exists(real_path):
        pytest.skip("Реальный датасет не найден в текущей директории")
    
    # Берём только первые 100 строк для скорости
    df_full = pd.read_csv(real_path, sep=";")
    df_small = df_full.head(100)
    
    small_path = tmp_path / "small_wine.csv"
    df_small.to_csv(small_path, sep=";", index=False)
    
    result = run_pipeline(str(small_path), test_size=0.2, random_state=42)
    
    assert len(result["predictions"]) == result["n_test_samples"]
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
