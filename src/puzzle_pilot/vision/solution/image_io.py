"""Bounded PNG/JPEG decoding for screenshot ingress."""

import cv2
import numpy as np

from ..localization import Image

MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 4096
MAX_PIXELS = 8_000_000
PNG = b"\x89PNG\r\n\x1a\n"
JPEG = b"\xff\xd8\xff"
PNG_END = b"\0\0\0\0IEND\xaeB`\x82"
FORMATS = ("image/png", "image/jpeg")
JPEG_FRAMES = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


class ImageInputError(ValueError):
    """Request error with a stable code and HTTP mapping."""

    def __init__(self, code: str, message: str, http_status: int = 422):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


def malformed() -> ImageInputError:
    return ImageInputError("MALFORMED_IMAGE", "Image is damaged or could not be decoded.")


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    offset = 2
    while offset + 4 <= len(data) and data[offset] == 0xFF:
        offset += 1
        while offset + 1 < len(data) and data[offset] == 0xFF:
            offset += 1
        marker = data[offset]
        if marker in (0, 0xD8, 0xD9, 0xDA) or offset + 2 >= len(data):
            break
        start = offset + 1
        length = int.from_bytes(data[start : start + 2], "big")
        end = start + length
        if length < 2 or end > len(data):
            break
        if marker in JPEG_FRAMES and length >= 8:
            height = int.from_bytes(data[start + 3 : start + 5], "big")
            width = int.from_bytes(data[start + 5 : start + 7], "big")
            return width, height
        offset = end
    raise malformed()


def decode_image(data: bytes, media_type: str | None = None) -> Image:
    """Check encoded size, signature and advertised dimensions before OpenCV."""
    if not data:
        raise ImageInputError("MISSING_IMAGE", "Provide a PNG or JPEG image.")
    if len(data) > MAX_BYTES:
        raise ImageInputError("UPLOAD_TOO_LARGE", "Image exceeds the byte limit.", 413)
    if data.startswith(PNG):
        actual = "image/png"
        if len(data) < 33 or data[8:16] != b"\0\0\0\rIHDR":
            raise malformed()
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
    elif data.startswith(JPEG):
        actual = "image/jpeg"
        width, height = jpeg_dimensions(data)
    else:
        raise ImageInputError("UNSUPPORTED_FORMAT", "Use a PNG or JPEG image.", 415)
    if media_type is not None and media_type != actual:
        raise ImageInputError(
            "FORMAT_MISMATCH", "Content-Type differs from the image signature.", 415
        )
    if not width or not height:
        raise malformed()
    if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
        raise ImageInputError("DIMENSIONS_TOO_LARGE", "Image exceeds the decoded size limit.", 413)
    if not data.endswith(PNG_END if actual == "image/png" else b"\xff\xd9"):
        raise malformed()
    try:
        pixels = cv2.imdecode(
            np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
    except cv2.error as exc:
        raise malformed() from exc
    if pixels is None or pixels.shape != (height, width, 3):
        raise malformed()
    return pixels
