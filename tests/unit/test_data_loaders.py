"""Canonical log format, CSV / JSONL loaders, tolerant column mapping, unit conversion."""

import json

import numpy as np
import pytest

from bodyned.core.data import loaders as L
from bodyned.core.data.schema import REQUIRED, ImuLog, label_segments
from bodyned.core.sim.trajectory import generate


@pytest.fixture(scope="module")
def syn():
    return generate(seed=3).log.select(slice(0, 300))


def test_csv_round_trip_with_sidecar(tmp_path, syn):
    p = L.save_csv(tmp_path / "log.csv", syn)
    side = json.loads((tmp_path / "log.csv.units.json").read_text())
    assert side["units"]["gx"] == "deg/s" and side["source"] == "SYNTHETIC"
    back = L.load_csv(p)
    assert back.source == "SYNTHETIC"                 # from the sidecar
    assert not back.missing_required()
    assert np.allclose(back.quat, syn.quat, atol=1e-5)
    assert np.allclose(back.grav, syn.grav, atol=1e-5)
    assert list(back.segment[:3]) == list(syn.segment[:3])
    assert len(back.meta["sha256"]) == 64


def test_jsonl_round_trip(tmp_path, syn):
    p = L.save_jsonl(tmp_path / "log.jsonl", syn)
    back = L.load_any(p)
    assert np.allclose(back.accel, syn.accel)


def test_jsonl_nested_vectors_flattened(tmp_path):
    p = tmp_path / "nested.jsonl"
    rec = {"time": 0.0, "accel": [0, 0, 9.81], "gyro": [0, 0, 0], "mag": [1, 2, 3], "quat": [1, 0, 0, 0],
           "gravity": [0, 0, 9.81]}
    p.write_text(json.dumps(rec) + "\n" + json.dumps({**rec, "time": 0.01}) + "\n")
    log = L.load_jsonl(p, mapping={"columns": {"ax": "accel_x", "ay": "accel_y", "az": "accel_z", "gx": "gyro_x",
                                               "gy": "gyro_y", "gz": "gyro_z"}})
    assert not log.missing_required(), log.missing_required()
    assert log.source == "REAL"                       # unknown origin is treated as a real log
    assert np.allclose(log.grav[0], [0, 0, 9.81])


def test_aliases_and_units(tmp_path):
    p = tmp_path / "theirs.csv"
    p.write_text("Time_ms,Accel_X,Accel_Y,Accel_Z,Gyro X,Gyro Y,Gyro Z,Mag_X,Mag_Y,Mag_Z,Quat_W,Quat_X,Quat_Y,"
                 "Quat_Z,Gravity_X,Gravity_Y,Gravity_Z\n"
                 "10,0,0,1,0.1,0,0,1,1,1,16384,0,0,0,0,0,9.8\n")
    m = {"columns": {"t": "Time_ms"}, "units": {"t": "ms", "az": "g", "gx": "rad/s", "qw": "lsb_bno055"}}
    log = L.load_csv(p, mapping=m, source="REAL")
    assert not log.missing_required()
    assert np.isclose(log.t[0], 0.01) and np.isclose(log.columns["az"][0], 9.80665)
    assert np.isclose(log.columns["gx"][0], np.degrees(0.1)) and np.isclose(log.columns["qw"][0], 1.0)
    assert len(log.meta["unit_conversions"]) == 4


def test_satsim_dataset_csv_names_are_recognised(tmp_path):
    """satsim `dataset record` imu.csv column names map without a mapping file (gravity is absent there)."""
    p = tmp_path / "imu.csv"
    p.write_text("t,seq,source,quality,ax,ay,az,gx_dps,gy_dps,gz_dps,mx_ut,my_ut,mz_ut,qw,qx,qy,qz,heading_deg,"
                 "roll_deg,pitch_deg,temp_c,cal_sys,cal_gyr,cal_acc,cal_mag,flags\n"
                 "0.66,1,twin,ok,0,0,9.8,0,0,0,1,2,3,1,0,0,0,0,0,0,25,0,3,1,0,\n")
    log = L.load_csv(p, source="TWIN")
    assert log.missing_required() == ["gravx", "gravy", "gravz"]
    assert log.has("gx", "mx", "eh", "ep", "cal_gyr")


def test_example_mapping_file_documented_and_empty():
    from pathlib import Path

    f = Path(__file__).resolve().parents[2] / "config" / "column_map.example.yaml"
    m = L.load_mapping(f, "organiser_v1")
    assert m["columns"] == {} and m["units"] == {}
    with pytest.raises(ValueError):
        L.load_mapping(f)                              # two profiles: must choose


def test_bad_mapping_column_raises(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("t,ax\n0,1\n")
    with pytest.raises(KeyError):
        L.load_csv(p, mapping={"columns": {"ay": "nope"}})


def test_unknown_unit_raises(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("t,ax\n0,1\n")
    with pytest.raises(ValueError):
        L.load_csv(p, mapping={"units": {"ax": "furlong/fortnight^2"}})


def test_imulog_validation():
    with pytest.raises(ValueError):
        ImuLog({"t": np.zeros(2), "ax": np.zeros(3)})
    with pytest.raises(ValueError):
        ImuLog({"t": np.zeros(2)}, {"source": "MADE_UP"})
    log = ImuLog({"t": np.zeros(2)}, {"source": "twin"})
    assert log.source == "TWIN" and "digital twin" in log.provenance_line()


def test_label_segments():
    lab = label_segments([0, 5, 10, 25], [{"kind": "hover", "t_start": 0, "t_end": 10},
                                          {"kind": "forward", "t_start": 10, "t_end": 20}])
    assert list(lab) == ["hover", "hover", "forward", ""]


def test_required_order_stable():
    assert REQUIRED[:4] == ["t", "ax", "ay", "az"] and REQUIRED[-3:] == ["gravx", "gravy", "gravz"]
