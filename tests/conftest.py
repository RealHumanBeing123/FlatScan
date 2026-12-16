import os
import sys

import cv2
import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import synth  # noqa: E402


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("FLATSCAN_HOME", str(tmp_path / "home"))


@pytest.fixture(scope="session")
def page():
    return synth.make_page()


@pytest.fixture(scope="session")
def photos(tmp_path_factory, page):
    """Three fake photos on disk: (path, true corners)."""
    d = tmp_path_factory.mktemp("photos")
    out = []
    for i, (bg, sh) in enumerate((("wood", True), ("white", False), ("dark", True))):
        ph, q = synth.photograph(page[0], seed=i + 1, bg=bg, shadow=sh, out=(2400, 1800))
        f = str(d / f"p{i}.jpg")
        cv2.imwrite(f, ph)
        out.append((f, q))
    return out
