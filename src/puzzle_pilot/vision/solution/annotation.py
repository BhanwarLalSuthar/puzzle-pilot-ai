"""Render screenshot overlays without changing the source pixels or dimensions."""

from enum import StrEnum

import cv2
import numpy as np

from ..geometry import Cell
from ..localization import Image
from ..recognition import Observation


class Overlay(StrEnum):
    NONE = "none"
    SOLUTION = "solution"
    GEOMETRY = "geometry"
    RECOGNITION = "recognition"


def point(center: tuple[float, float]) -> tuple[int, int]:
    return round(center[0]), round(center[1])


def outline(image, rect, color, thickness=2):
    corners = np.array([point(p) for p in rect.corners], dtype=np.int32)
    cv2.polylines(image, [corners], True, (22, 22, 22), thickness + 2, cv2.LINE_AA)
    cv2.polylines(image, [corners], True, color, thickness, cv2.LINE_AA)


def marker(image: Image, cell: Cell, order: int | None, numbered: bool) -> None:
    x, y = point(cell.center)
    pitch = cell.rect.right - cell.rect.left
    radius = max(6, round(pitch * 0.31))
    color = (241, 221, 44) if order is None else (82, 177, 247)
    cv2.circle(image, (x, y), radius + 1, (24, 24, 24), 3, cv2.LINE_AA)
    cv2.circle(image, (x, y), radius, color, 2, cv2.LINE_AA)
    if order is None:
        return
    cv2.circle(image, (x, y), radius - 2, (43, 29, 22), -1, cv2.LINE_AA)
    shape = [
        (-0.69, -0.40),
        (-0.33, -0.14),
        (0, -0.58),
        (0.33, -0.14),
        (0.69, -0.40),
        (0.47, 0.35),
        (-0.47, 0.35),
    ]
    crown = np.array([(x + round(u * radius), y + round(v * radius)) for u, v in shape], np.int32)
    cv2.fillPoly(image, [crown], color, cv2.LINE_AA)
    cv2.line(
        image,
        (x - radius // 2, y + radius // 2),
        (x + radius // 2, y + radius // 2),
        color,
        1,
        cv2.LINE_AA,
    )
    if numbered:
        cv2.putText(
            image,
            str(order),
            (x + radius // 2, y - radius // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.35, pitch * 0.009),
            (22, 22, 22),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            str(order),
            (x + radius // 2, y - radius // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.35, pitch * 0.009),
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def annotate(
    source: Image,
    obs: Observation,
    actions: tuple[int, ...],
    verified: bool,
    variant: Overlay,
    numbered: bool,
) -> bytes | None:
    if variant == Overlay.NONE or (variant == Overlay.SOLUTION and not verified):
        return None
    image = source.copy()
    geometry = obs.geometry
    if geometry.outer is not None:
        outline(image, geometry.outer, (238, 220, 76))
    if variant == Overlay.GEOMETRY:
        for cell in geometry.cells:
            outline(image, cell.rect, (235, 214, 105), 1)
            cv2.circle(image, point(cell.center), 3, (32, 233, 249), -1, cv2.LINE_AA)
    if variant == Overlay.RECOGNITION:
        for row, col in obs.uncertain_cells:
            outline(image, geometry.cells[row * geometry.size + col].rect, (190, 75, 255))
        for a, b in obs.uncertain_boundaries:
            cv2.line(
                image,
                point(geometry.cells[a].center),
                point(geometry.cells[b].center),
                (190, 75, 255),
                3,
                cv2.LINE_AA,
            )
        for evidence in obs.symbols:
            if evidence.symbol.value in {"QUEEN", "NOTE"}:
                cell = geometry.cells[evidence.row * geometry.size + evidence.col]
                outline(image, cell.rect, (241, 221, 44), 1)
    if variant == Overlay.SOLUTION:
        for cell in geometry.cells:
            if obs.queens[cell.row][cell.col]:
                marker(image, cell, None, numbered)
        for order, action in enumerate(actions, 1):
            marker(image, geometry.cells[action], order, numbered)
    if variant != Overlay.SOLUTION:
        caption = f"{geometry.status} / {obs.status}"
        cv2.putText(
            image, caption, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 4, cv2.LINE_AA
        )
        cv2.putText(
            image,
            caption,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode screenshot overlay")
    return encoded.tobytes()
