from dataclasses import FrozenInstanceError

import pytest

from src.data_loader import BatteryData_LPmodel, load_battery_data


def test_battery_data_to_lp_kwargs():
    data = BatteryData_LPmodel(T=3, S=10.0, R=2.5, s0=5.0, pi=[1.0, 2.0, 3.0])

    assert data.to_lp_kwargs() == {
        "T": 3,
        "S": 10.0,
        "R": 2.5,
        "s0": 5.0,
        "pi": [1.0, 2.0, 3.0],
    }


def test_battery_data_is_frozen():
    data = BatteryData_LPmodel(T=2, S=10.0, R=2.0, s0=0.0, pi=[1.0, 2.0])

    with pytest.raises(FrozenInstanceError):
        data.T = 5


def test_load_battery_data_without_date(tmp_path):
    csv_file = tmp_path / "prices.csv"
    csv_file.write_text("pi\n10\n20.5\n30\n", encoding="utf-8")

    result = load_battery_data(csv_path=csv_file, S=100.0, R=25.0, s0=50.0)

    assert result == BatteryData_LPmodel(
        T=3,
        S=100.0,
        R=25.0,
        s0=50.0,
        pi=[10.0, 20.5, 30.0],
    )
    assert all(isinstance(p, float) for p in result.pi)


def test_load_battery_data_accepts_str_path(tmp_path):
    csv_file = tmp_path / "prices.csv"
    csv_file.write_text("pi\n5.5\n6.5\n", encoding="utf-8")

    result = load_battery_data(csv_path=str(csv_file), S=10.0, R=2.0, s0=1.0)

    assert result.T == 2
    assert result.pi == [5.5, 6.5]


def test_load_battery_data_with_date_filter(tmp_path):
    csv_file = tmp_path / "prices_by_date.csv"
    csv_file.write_text(
        "date,pi\n20240101,10.0\n20240102,20.0\n20240101,15.5\n",
        encoding="utf-8",
    )

    result = load_battery_data(
        csv_path=csv_file, S=50.0, R=10.0, s0=0.0, date=20240101
    )

    assert result.T == 2
    assert result.pi == [10.0, 15.5]


def test_load_battery_data_missing_date_column_raises(tmp_path):
    csv_file = tmp_path / "no_date.csv"
    csv_file.write_text("pi\n10.0\n20.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="date"):
        load_battery_data(csv_path=csv_file, S=50.0, R=10.0, s0=0.0, date=20240101)


def test_load_battery_data_empty_csv_raises(tmp_path):
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("pi\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No rows available"):
        load_battery_data(csv_path=csv_file, S=50.0, R=10.0, s0=0.0)


def test_load_battery_data_no_matching_date_raises(tmp_path):
    csv_file = tmp_path / "prices_by_date.csv"
    csv_file.write_text("date,pi\n20240101,10.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No rows available"):
        load_battery_data(csv_path=csv_file, S=50.0, R=10.0, s0=0.0, date=20240102)
