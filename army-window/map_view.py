"""The army's own map of the match, drawn: what it has seen and what it means to build.

The agent publishes it in its status ("map"): rows of tiles for the ground and resources,
buildings with their middle tile, and the places planned, numbered in their order. It is
drawn as the minimap is, x to the lower right and y to the lower left, in a window of its
own that can be dragged off the game.

`shapes` turns that into polygons without touching the screen; `MapWindow` draws them.
"""
from __future__ import annotations

import ctypes
import tkinter as tk
from dataclasses import dataclass

UNKNOWN, GROUND, WATER = "#14110e", "#6e5a3d", "#31528c"
RESOURCE_COLORS = {"tree": "#2e7d32", "gold_mine": "#ffd21f", "stone_mine": "#c4c4c4",
                   "berry_bush": "#d9448a"}
WALL, RING, PLANNED, ENEMY = "#efe6cc", "#a79c84", "#ffffff", "#ff4040"
BUILDING_COLORS = {
    "town_center": "#4d7dff", "house": "#c98b4a", "farm": "#b7c94a", "mill": "#ff9d2e",
    "lumber_camp": "#8b5a2b", "mining_camp": "#8f8f9e", "barracks": "#c0392b",
    "archery_range": "#c0392b", "stable": "#c0392b", "siege_workshop": "#c0392b",
    "castle": "#607d8b", "tower": "#607d8b",
}
OTHER_BUILDING = "#9b59b6"  # Market, blacksmith, monastery, university.
LEGEND = (
    ("Town Center", BUILDING_COLORS["town_center"]), ("House", BUILDING_COLORS["house"]),
    ("Farm", BUILDING_COLORS["farm"]), ("Mill", BUILDING_COLORS["mill"]),
    ("Lumber camp", BUILDING_COLORS["lumber_camp"]), ("Mining camp", BUILDING_COLORS["mining_camp"]),
    ("Military", BUILDING_COLORS["barracks"]), ("Other", OTHER_BUILDING),
    ("Wall", WALL), ("Trees", RESOURCE_COLORS["tree"]), ("Gold", RESOURCE_COLORS["gold_mine"]),
    ("Stone", RESOURCE_COLORS["stone_mine"]), ("Berries", RESOURCE_COLORS["berry_bush"]),
    ("Planned (in order)", PLANNED),
)
_SHORT = {"town_center": "TC", "house": "H", "mill": "M", "lumber_camp": "L", "mining_camp": "Mi",
          "barracks": "B", "archery_range": "A", "stable": "S", "blacksmith": "Bs", "market": "Mk",
          "monastery": "Mo", "university": "U", "siege_workshop": "SW", "castle": "C", "farm": ""}
_AROUND_BASE = 8  # Tiles beyond the outermost building, in the view of the base.


@dataclass(frozen=True)
class Shape:
    points: tuple[float, ...]  # x, y, x, y, ...
    fill: str = ""
    outline: str = ""
    width: int = 1
    dashed: bool = False


@dataclass(frozen=True)
class Label:
    x: float
    y: float
    text: str
    color: str = "#000000"


def area_shown(data: dict, *, whole: bool) -> tuple[float, float, float, float]:
    """The tiles to draw, as (x0, y0, x1, y1): the base and its plan, or the whole map."""
    if whole and data.get("bounds"):
        x0, y0, x1, y1 = data["bounds"]
        return x0, y0, x1, y1
    spots = [(b[1], b[2]) for b in data.get("buildings", ())]
    spots += [(p[2], p[3]) for p in data.get("planned", ())]
    if not spots:
        return -30, -30, 30, 30
    xs, ys = [s[0] for s in spots], [s[1] for s in spots]
    half = max(max(xs) - min(xs), max(ys) - min(ys), 20) / 2 + _AROUND_BASE
    middle_x, middle_y = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return middle_x - half, middle_y - half, middle_x + half, middle_y + half


def projection(area: tuple[float, float, float, float], width: int, height: int):
    """Tile (x, y) to a point on a canvas of this size, the whole area in it."""
    x0, y0, x1, y1 = area
    across, down = (x1 - x0) + (y1 - y0), ((x1 - x0) + (y1 - y0)) / 2
    scale = max(min(width / max(across, 1), height / max(down, 1)), 0.1)
    middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2

    def point(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - middle_x, y - middle_y
        return width / 2 + (dx - dy) * scale, height / 2 + (dx + dy) * scale / 2

    return point, scale


def shapes(data: dict, width: int, height: int, *, whole: bool = False) -> list[Shape | Label]:
    """Everything to draw, the ground first."""
    area = area_shown(data, whole=whole)
    point, scale = projection(area, width, height)
    x0, y0, x1, y1 = area

    def diamond(left: float, top: float, right: float, bottom: float) -> tuple[float, ...]:
        return (*point(left, top), *point(right, top), *point(right, bottom), *point(left, bottom))

    def rows(runs: list, color: str, **more: object) -> None:
        for y, first, last in runs:
            if y + 1 >= y0 and y <= y1 and last + 1 >= x0 and first <= x1:
                out.append(Shape(diamond(first, y, last + 1, y + 1), fill=color, **more))

    out: list[Shape | Label] = []
    rows(data.get("explored", []), GROUND)
    rows(data.get("water", []), WATER)
    for name, runs in data.get("resources", {}).items():
        rows(runs, RESOURCE_COLORS.get(name, GROUND))
    rows(data.get("ring", []), "", outline=RING)
    rows(data.get("walls", []), WALL)
    for name, x, y, edge, status, enemy in data.get("buildings", []):
        half = edge / 2
        built = status == "standing"
        out.append(Shape(
            diamond(x - half, y - half, x + half, y + half),
            fill=BUILDING_COLORS.get(name, OTHER_BUILDING),
            outline=ENEMY if enemy else "#000000" if built else PLANNED,
            width=2 if enemy or not built else 1, dashed=not built,
        ))
        if scale >= 5 and _SHORT.get(name, "?"):  # Smaller, the letters run together.
            out.append(Label(*point(x, y), _SHORT.get(name, "?")))
    for number, name, x, y, edge in data.get("planned", []):
        half = edge / 2 - 0.1
        out.append(Shape(
            diamond(x - half, y - half, x + half, y + half),
            outline=BUILDING_COLORS.get(name, OTHER_BUILDING), width=2, dashed=True,
        ))
        if scale >= 3:
            out.append(Label(*point(x, y), str(number), PLANNED))
    return out


class MapWindow:
    """A resizable window with the army's map; hidden until asked for."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.window: tk.Toplevel | None = None
        self.data: dict | None = None
        self.drawn: tuple | None = None

    @property
    def shown(self) -> bool:
        return self.window is not None

    def toggle(self) -> None:
        if self.window is not None:
            self.close()
        else:
            self._open()

    def _open(self) -> None:
        self.window = window = tk.Toplevel(self.root)
        window.title("The Army's map")
        window.configure(bg=UNKNOWN)
        window.attributes("-topmost", True)
        window.protocol("WM_DELETE_WINDOW", self.close)
        # Left of the game's middle, where the Town Center and the ground around it lie.
        side = max(int(window.winfo_screenwidth() * 0.24), 300)
        window.geometry(f"{side}x{int(side * 0.8)}+0+200")
        top = tk.Frame(window, bg=UNKNOWN)
        top.pack(fill="x")
        self.whole = tk.BooleanVar(window, value=False)
        tk.Checkbutton(top, text="Whole map", variable=self.whole, bg=UNKNOWN, fg="#f4ecdc",
                       selectcolor=UNKNOWN, activebackground=UNKNOWN, takefocus=0).pack(side="left")
        legend = tk.Frame(window, bg=UNKNOWN)
        legend.pack(side="bottom", fill="x")
        for index, (text, color) in enumerate(LEGEND):
            tk.Label(legend, text="\u25c6 " + text, fg=color, bg=UNKNOWN, font=("Segoe UI", 8),
                     anchor="w").grid(row=index // 4, column=index % 4, sticky="w", padx=4)
        self.canvas = tk.Canvas(window, bg=UNKNOWN, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.drawn = None
        self._keep_out_of_sight()

    def _keep_out_of_sight(self) -> None:
        """As the army window: never takes the focus, and the army's screenshots see through."""
        window = self.window
        if window is None or not hasattr(ctypes, "windll"):
            return
        window.update()
        user = ctypes.windll.user32
        handle = user.GetAncestor(window.winfo_id(), 2)
        user.SetWindowLongPtrW.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t)
        user.GetWindowLongPtrW.argtypes = (ctypes.c_void_p, ctypes.c_int)
        user.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        user.SetWindowDisplayAffinity.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        style = user.GetWindowLongPtrW(handle, -20)
        user.SetWindowLongPtrW(handle, -20, style | 0x08000000)
        user.SetWindowDisplayAffinity(handle, 0x11)

    def close(self) -> None:
        if self.window is not None:
            self.window.destroy()
            self.window = None

    def hide(self, hidden: bool) -> None:
        """Out of the game's view for a moment, as the army window steps aside."""
        if self.window is None:
            return
        if hidden:
            self.window.withdraw()
        else:
            self.window.deiconify()

    def area(self) -> list[int] | None:
        """Where it lies on the screen, so that the army doesn't click through it."""
        if self.window is None or not self.window.winfo_viewable():
            return None
        x, y = self.window.winfo_rootx(), self.window.winfo_rooty()
        return [x - 12, y - 44, x + self.window.winfo_width() + 12, y + self.window.winfo_height() + 12]

    def show(self, data: dict | None) -> None:
        """Draw the newest map, only when it or the window changed."""
        if data is not None:
            self.data = data
        if self.window is None or self.data is None:
            return
        size = self.canvas.winfo_width(), self.canvas.winfo_height()
        key = (self.data.get("version"), len(self.data.get("planned", ())), size, self.whole.get())
        if key == self.drawn or size[0] < 10:
            return
        self.drawn = key
        self.canvas.delete("all")
        for item in shapes(self.data, *size, whole=self.whole.get()):
            if isinstance(item, Label):
                self.canvas.create_text(item.x, item.y, text=item.text, fill=item.color,
                                        font=("Segoe UI", 8, "bold"))
            else:
                self.canvas.create_polygon(*item.points, fill=item.fill, outline=item.outline,
                                           width=item.width, dash=(3, 2) if item.dashed else ())
