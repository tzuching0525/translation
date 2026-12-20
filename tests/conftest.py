import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "samples"


def load_sample(name: str) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(SAMPLES / name), np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


@pytest.fixture(scope="session")
def ocr():
    pytest.importorskip("rapidocr")
    from screen_translator.ocr import OcrEngine

    return OcrEngine()
