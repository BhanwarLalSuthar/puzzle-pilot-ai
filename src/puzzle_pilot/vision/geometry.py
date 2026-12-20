"""Continuous screenshot geometry. Bounds are half-open, with origin at top left."""

from dataclasses import dataclass
from math import isfinite

type Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Rect:
    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.left, self.top, self.right, self.bottom))) or not (
            0 <= self.left < self.right and 0 <= self.top < self.bottom
        ):
            raise ValueError("Expected finite nonnegative bounds with positive area")

    @property
    def center(self) -> Point:
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)

    @property
    def corners(self) -> tuple[Point, ...]:
        return (
            (self.left, self.top),
            (self.right, self.top),
            (self.right, self.bottom),
            (self.left, self.bottom),
        )


@dataclass(frozen=True, slots=True)
class Scale:
    """Pixels per viewport CSS unit for an uncropped screenshot."""

    x: float
    y: float

    def __post_init__(self) -> None:
        if not all(isfinite(v) and v > 0 for v in (self.x, self.y)):
            raise ValueError("Scale must be finite and positive")

    @classmethod
    def from_dimensions(cls, image: Point, viewport: Point) -> Scale:
        if not all(isfinite(v) and v > 0 for v in (*image, *viewport)):
            raise ValueError("Expected positive dimensions")
        return cls(image[0] / viewport[0], image[1] / viewport[1])

    def pixels(self, css: Point) -> Point:
        return css[0] * self.x, css[1] * self.y

    def css(self, pixels: Point) -> Point:
        return pixels[0] / self.x, pixels[1] / self.y


@dataclass(frozen=True, slots=True)
class Cell:
    row: int
    col: int
    rect: Rect
    center: Point


def subdivide(inner: Rect, size: int) -> tuple[Cell, ...]:
    """Divide the inside of the frame without rounding shared boundaries."""
    if size not in range(4, 9):
        raise ValueError("Expected grid size 4 through 8")
    xs = [inner.left + (inner.right - inner.left) * i / size for i in range(size + 1)]
    ys = [inner.top + (inner.bottom - inner.top) * i / size for i in range(size + 1)]
    cells = []
    for row in range(size):
        for col in range(size):
            rect = Rect(xs[col], ys[row], xs[col + 1], ys[row + 1])
            cells.append(Cell(row, col, rect, rect.center))
    return tuple(cells)
