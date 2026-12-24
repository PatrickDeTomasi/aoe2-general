"""Our sheep on snow are found by their colours, and nothing else is taken for one."""

from pathlib import Path

import numpy as np
from core import DetectedEntity
from detection.inference import snow_sheep
from detection.inference.detector import EntityDetector
from detection.inference.snow_sheep import SheepOnSnow, sheep_boxes
from PIL import Image

START = Path(__file__).parent / "fixtures" / "snow" / "start.jpg"
SHEEP = [(1237, 599), (1229, 648), (1053, 689), (1140, 735)]


def _picture() -> np.ndarray:
    return np.asarray(Image.open(START).convert("RGB"))


def _hits(boxes: list[tuple[int, int, int, int]]) -> int:
    return sum(any(a <= x <= c and b <= y <= d for a, b, c, d in boxes) for x, y in SHEEP)


def test_the_four_sheep_beside_the_town_center_are_found() -> None:
    boxes = sheep_boxes(_picture())
    assert (len(boxes), _hits(boxes)) == (4, 4)


def test_the_same_sheep_on_grass_are_left_to_the_model() -> None:
    grass = (_picture() * np.array([0.5, 0.6, 0.3])).astype(np.uint8)
    assert sheep_boxes(grass) == []


def test_the_search_is_rare_once_the_sheep_are_gone(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(snow_sheep, "sheep_boxes", lambda rgb: calls.append(1) or [])
    finder = SheepOnSnow()
    for _ in range(snow_sheep._GIVE_UP_AFTER + 100):
        finder.look(np.zeros((4, 4, 3), np.uint8))
    assert len(calls) == snow_sheep._GIVE_UP_AFTER + 10


def test_what_the_model_took_for_a_boar_is_the_sheep() -> None:
    def entity(name: str, x: int, y: int) -> DetectedEntity:
        return DetectedEntity(
            id=name, class_name=name, bbox=(x - 15, y - 15, x + 15, y + 15), center=(x, y),
            confidence=0.3, area=900,
        )

    detector = EntityDetector(use_mock=True)
    found = detector._with_sheep_on_snow(
        [entity("boar", *SHEEP[0]), entity("boar", 300, 300), entity("town_center", 960, 480)],
        Image.open(START),
    )
    assert sorted(e.class_name for e in found) == ["boar", "sheep", "sheep", "sheep", "sheep", "town_center"]
    assert min(e.confidence for e in found if e.class_name == "sheep") >= 0.45
