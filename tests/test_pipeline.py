"""File kecil hanya untuk menguji program di folder sementara."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from audit import PLAN, pairs, scan, save_report
from deteksi import summary, run


def test_plan():
    assert len(set(PLAN)) == 36 and pairs(PLAN) == 18


def test_pair():
    assert pairs(["K01_P_90", "K02_K_90"]) == 0
    assert pairs(["K01_P_90", "K01_K_90"]) == 1


def test_empty(tmp_path):
    assert scan(tmp_path) == ({}, [])
    save_report({}, tmp_path)
    assert len((tmp_path / "audit.csv").read_text(encoding="utf-8-sig").splitlines()) == 37


@pytest.mark.parametrize("name", ["K03_P_90.jpg", "K01_P_45.PNG", "K06_K_30.jpeg"])
def test_readable(tmp_path, name):
    Image.new("RGB", (20, 10)).save(tmp_path / name)
    files, errors = scan(tmp_path)
    assert not errors and len(files) == 1


def test_invalid(tmp_path):
    for name in ("K01_P_90.jpg", "K08_P_30.jpg", "M01.jpg"):
        (tmp_path / name).write_bytes(b"broken")
    files, errors = scan(tmp_path)
    assert not files and len(errors) == 3


def test_duplicate(tmp_path):
    for name in ("K01_P_90.jpg", "K01_K_90.jpg"):
        Image.new("RGB", (10, 10)).save(tmp_path / name)
    files, errors = scan(tmp_path)
    assert len(files) == len(errors) == 1


def test_summary():
    assert summary([("cake", .5), ("cake", 1), ("bowl", .4)]) == [
        ("cake", 2, .75), ("donut", 0, None), ("bowl", 1, .4)]


def test_no_detection(tmp_path):
    def fake_model(*args, **kwargs):
        return [SimpleNamespace(boxes=[], save=lambda filename: Path(filename).touch())]
    lines = []
    run(fake_model, [Path("K01_P_90.jpg")], tmp_path, .25, lines.append)
    assert (tmp_path / "hasil/K01_P_90.jpg").exists()
    assert "cake=0 | donut=0" in lines[0]
    assert "S1 K01_P_90.jpg sendiri" in (tmp_path / "sumber_foto.txt").read_text()
