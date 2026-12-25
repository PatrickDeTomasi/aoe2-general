"""Goats the detector calls villagers."""

import numpy as np
import pytest
from detection.inference.goats import is_goat

_SAND, _TAN, _BLUE, _WHITE = (222, 160, 100), (170, 125, 85), (30, 30, 210), (205, 200, 190)


def _figure(blue_rows, body):
    rgb = np.full((60, 50, 3), _SAND, dtype=np.uint8)
    rgb[12:52, 14:36] = body
    rgb[blue_rows[0] : blue_rows[1], 18:26] = _BLUE
    return rgb


@pytest.mark.parametrize(
    ("blue_rows", "body", "goat"),
    [((18, 22), _TAN, True), ((28, 45), _TAN, False), ((18, 24), _WHITE, False), ((0, 0), _TAN, False)],
    ids=["collar", "trousers", "dress", "wild"],
)
def test_a_goat_wears_only_a_collar(blue_rows, body, goat):
    assert is_goat(_figure(blue_rows, body), (10, 10, 40, 54)) is goat


@pytest.mark.parametrize(("leaves", "fruits", "bush"), [((45, 60, 20), 60, True), ((45, 60, 20), 4, False), ((150, 160, 70), 60, False)],
                         ids=["fruit trees", "a tree", "palms"])
def test_dark_trees_full_of_yellow_fruit_are_food(leaves, fruits, bush):
    from detection.inference.berries import has_fruit

    trees = np.full((180, 190, 3), leaves, dtype=np.uint8)
    for i in range(fruits):
        y, x = 8 + 16 * (i // 11), 8 + 16 * (i % 11)
        trees[y : y + 3, x : x + 3] = (210, 180, 30)
    ground = np.full((270, 280, 3), (190, 130, 75), dtype=np.uint8)  # Sand.
    ground[45:225, 45:235] = trees
    assert has_fruit(ground, (45, 45, 235, 225)) is bush
    ground[ground[..., 0] == 190] = (70, 110, 30)
    assert not has_fruit(ground, (45, 45, 235, 225))  # The palms of a jungle in the grass.


def test_light_leaves_on_sand_are_palms():
    from detection.inference.berries import is_palms

    sand = np.full((100, 100, 3), _SAND, dtype=np.uint8)
    sand[20:50] = (150, 160, 70)
    bush = np.full((100, 100, 3), (45, 60, 20), dtype=np.uint8)
    assert is_palms(sand, (0, 0, 100, 100)) and not is_palms(bush, (0, 0, 100, 100))
