from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from src.data_loader import LPmodelData, MLData, load_LP_data, load_ml_data


def test_lp_model_data_to_lp_kwargs():
    data = LPmodelData(T=3, S=10.0, R=2.5, s0=5.0, pi=[1.0, 2.0, 3.0])

    assert data.to_lp_kwargs() == {
        "T": 3,
        "S": 10.0,
        "R": 2.5,
        "s0": 5.0,
        "pi": [1.0, 2.0, 3.0],
    }


def test_lp_model_data_is_frozen():
    data = LPmodelData(T=2, S=10.0, R=2.0, s0=0.0, pi=[1.0, 2.0])

    with pytest.raises(FrozenInstanceError):
        data.T = 5


def test_load_lp_data_without_date(tmp_path):
    csv_file = tmp_path / "prices.csv"
    csv_file.write_text("pi\n10\n20.5\n30\n", encoding="utf-8")
    param_file = tmp_path / "parameters.txt"
    param_file.write_text(
        "S = 100.0 # Battery capacity (MWh)\nR = 25.0 # Max charge/discharge\n",
        encoding="utf-8",
    )

    result = load_LP_data(csv_path=csv_file, param_path=param_file, s0=50.0)

    assert result == LPmodelData(
        T=3,
        S=100.0,
        R=25.0,
        s0=50.0,
        pi=[10.0, 20.5, 30.0],
    )
    assert all(isinstance(p, float) for p in result.pi)


def test_load_lp_data_accepts_str_path(tmp_path):
    csv_file = tmp_path / "prices.csv"
    csv_file.write_text("pi\n5.5\n6.5\n", encoding="utf-8")
    param_file = tmp_path / "parameters.txt"
    param_file.write_text("10.0\n2.0\n", encoding="utf-8")

    result = load_LP_data(csv_path=str(csv_file), param_path=str(param_file), s0=1.0)

    assert result.T == 2
    assert result.pi == [5.5, 6.5]


def test_load_lp_data_with_date_filter(tmp_path):
    csv_file = tmp_path / "prices_by_date.csv"
    csv_file.write_text(
        "date,pi\n20240101,10.0\n20240102,20.0\n20240101,15.5\n",
        encoding="utf-8",
    )
    param_file = tmp_path / "parameters.txt"
    param_file.write_text("S = 50.0\nR = 10.0\n", encoding="utf-8")

    result = load_LP_data(
        csv_path=csv_file, param_path=param_file, s0=0.0, date=20240101
    )

    assert result.T == 2
    assert result.pi == [10.0, 15.5]


def test_load_lp_data_missing_date_column_raises(tmp_path):
    csv_file = tmp_path / "no_date.csv"
    csv_file.write_text("pi\n10.0\n20.0\n", encoding="utf-8")
    param_file = tmp_path / "parameters.txt"
    param_file.write_text("S = 50.0\nR = 10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="date"):
        load_LP_data(csv_path=csv_file, param_path=param_file, s0=0.0, date=20240101)


def test_load_lp_data_empty_csv_raises(tmp_path):
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("pi\n", encoding="utf-8")
    param_file = tmp_path / "parameters.txt"
    param_file.write_text("S = 50.0\nR = 10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No rows available"):
        load_LP_data(csv_path=csv_file, param_path=param_file, s0=0.0)


def test_load_lp_data_no_matching_date_raises(tmp_path):
    csv_file = tmp_path / "prices_by_date.csv"
    csv_file.write_text("date,pi\n20240101,10.0\n", encoding="utf-8")
    param_file = tmp_path / "parameters.txt"
    param_file.write_text("S = 50.0\nR = 10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No rows available"):
        load_LP_data(csv_path=csv_file, param_path=param_file, s0=0.0, date=20240102)


def test_ml_data_is_frozen():
    data = MLData(
        X=pd.DataFrame({"f1": [1.0, 2.0]}),
        y=pd.Series([10.0, 20.0]),
        feature_names=["f1"],
    )

    with pytest.raises(FrozenInstanceError):
        data.feature_names = ["f2"]


def test_load_ml_data_default_features(tmp_path):
    csv_file = tmp_path / "ml.csv"
    csv_file.write_text(
        "hour,temp,pi\n1,12.5,30\n2,13.0,35.5\n",
        encoding="utf-8",
    )

    result = load_ml_data(csv_path=csv_file)

    assert isinstance(result, MLData)
    assert result.feature_names == ["hour", "temp"]
    assert list(result.X.columns) == ["hour", "temp"]
    assert len(result.X) == 2
    assert result.y.tolist() == [30.0, 35.5]
    assert result.y.dtype == float


def test_load_ml_data_custom_target_and_features(tmp_path):
    csv_file = tmp_path / "ml.csv"
    csv_file.write_text(
        "date,hour,temp,demand,price\n20240101,1,10.0,100,25.0\n20240102,2,12.0,110,30.0\n",
        encoding="utf-8",
    )

    result = load_ml_data(
        csv_path=str(csv_file),
        target_col="price",
        feature_cols=["hour", "demand"],
        date=20240101,
    )

    assert result.feature_names == ["hour", "demand"]
    assert list(result.X.columns) == ["hour", "demand"]
    assert len(result.X) == 1
    assert result.X.iloc[0].to_dict() == {"hour": 1, "demand": 100}
    assert result.y.tolist() == [25.0]


def test_load_ml_data_missing_date_column_raises(tmp_path):
    csv_file = tmp_path / "no_date.csv"
    csv_file.write_text("hour,pi\n1,10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="date"):
        load_ml_data(csv_path=csv_file, date=20240101)


def test_load_ml_data_empty_or_no_matching_date_raises(tmp_path):
    csv_file = tmp_path / "ml_by_date.csv"
    csv_file.write_text("date,hour,pi\n20240101,1,10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No rows available"):
        load_ml_data(csv_path=csv_file, date=20240102)


def test_load_ml_data_missing_target_col_raises(tmp_path):
    csv_file = tmp_path / "ml.csv"
    csv_file.write_text("hour,temp\n1,10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Target column 'pi' not found"):
        load_ml_data(csv_path=csv_file)


def test_load_ml_data_missing_feature_cols_raises(tmp_path):
    csv_file = tmp_path / "ml.csv"
    csv_file.write_text("hour,pi\n1,10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Feature columns not found"):
        load_ml_data(csv_path=csv_file, feature_cols=["hour", "nonexistent"])
