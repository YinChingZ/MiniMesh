"""Validate OpenAI image parts and split the model's native thinking stream."""

import base64
import binascii
import re

IMAGE_BYTES = 4 * 1024 * 1024
IMAGE_COUNT = 4
CHAT_BYTES = 2 * 4 * ((IMAGE_BYTES + 2) // 3) + 262144
IMAGE_PIXELS = 1024 * 1024
EFFORTS = ("off", "low", "high", "xhigh")
DATA_IMAGE = re.compile(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})\Z")


def image_payload(part):
    image = part.get("image_url")
    match = DATA_IMAGE.fullmatch(image.get("url", "")) if isinstance(image, dict) and isinstance(image.get("url"), str) else None
    if not match:
        raise ValueError("image_url requires an inline PNG, JPEG, or WebP data URL")
    kind, encoded = match.groups()
    if len(encoded) > 4 * ((IMAGE_BYTES + 2) // 3):
        raise ValueError("image exceeds 4 MiB")
    try:
        data = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError("invalid image base64") from exc
    if len(data) > IMAGE_BYTES:
        raise ValueError("image exceeds 4 MiB")
    if not {
        "png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        "jpeg": data.startswith(b"\xff\xd8\xff"),
        "webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP",
    }[kind]:
        raise ValueError("image bytes do not match the declared format")
    return kind, data


def images_in(messages):
    return [part for message in messages if isinstance(message["content"], list)
            for part in message["content"] if part["type"] == "image_url"]


class ThinkingStream:
    """The enabled generation prompt already contains the opening think tag."""

    def __init__(self, effort):
        self.thinking = effort != "off"
        self.pending = ""

    def feed(self, piece):
        if not self.thinking:
            if piece:
                yield "content", piece
            return
        tag = "</think>"
        text = self.pending + piece
        before, closed, after = text.partition(tag)
        self.pending = ""
        if closed:
            self.thinking = False
        else:
            suffix = next((n for n in range(min(len(before), len(tag) - 1), 0, -1)
                           if before.endswith(tag[:n])), 0)
            if suffix:
                self.pending, before = before[-suffix:], before[:-suffix]
        if before:
            yield "reasoning_content", before
        if after:
            yield "content", after

    def finish(self):
        tail, self.pending = self.pending, ""
        return tail
