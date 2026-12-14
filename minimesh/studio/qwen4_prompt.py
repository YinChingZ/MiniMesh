"""Native Repo B chat formatting and the installed MLX-VLM image processor."""

from hashlib import sha256
from io import BytesIO
import json
from types import ModuleType

from .modalities import IMAGE_PIXELS, image_payload
from .presets import QWEN4_TOKENIZER_EXTRA

# Repo B b2ba2a33 has no tokenizer.json or standalone chat template. Execute
# only these two reviewed, content-pinned tokenizer files. Image processing
# uses the installed MLX-VLM implementation and never imports checkpoint code.
TOKENIZER_SOURCES = {
    "encoding_qwen4": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}


def load_tokenizer(directory):
    from importlib.util import find_spec
    import sys

    if find_spec("tiktoken") is None and QWEN4_TOKENIZER_EXTRA.is_dir():
        sys.path.append(str(QWEN4_TOKENIZER_EXTRA))
    sources = {}
    for name, digest in TOKENIZER_SOURCES.items():
        path = directory / (name + ".py")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"unexpected Repo B tokenizer source: {path.name}")
        sources[name] = compile(data, str(path), "exec")
    if find_spec("tiktoken") is None:
        raise RuntimeError("Qwen4 requires tiktoken in its environment or isolated tokenizer runtime")

    package = "_minimesh_qwen4_repo_b"
    for name, source in sources.items():
        module = ModuleType(f"{package}.{name}")
        module.__file__, module.__package__ = source.co_filename, package
        sys.modules[module.__name__] = module
        exec(source, vars(module))
    return module.Qwen4Tokenizer.from_pretrained(directory, local_files_only=True)


def open_image(part):
    from PIL import Image, ImageOps

    kind, data = image_payload(part)
    try:
        with Image.open(BytesIO(data), formats=[kind.upper()]) as image:
            width, height = image.size
            if (not 0 < width * height <= IMAGE_PIXELS or max(width, height) > 2048
                    or max(width, height) > 32 * min(width, height)):
                raise ValueError("image dimensions exceed the supported pixel or aspect ratio limits")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("animated images are unsupported")
            image.verify()
        with Image.open(BytesIO(data), formats=[kind.upper()]) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("invalid image bytes") from exc


class Qwen4Prompt:
    def __init__(self, directory):
        from mlx_vlm.models.qwen4.processing_qwen4 import Qwen4Processor
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor

        self.tokenizer = load_tokenizer(directory)
        pixels = json.loads((directory / "preprocessor_config.json").read_bytes())
        self.processor = Qwen4Processor(Qwen3VLImageProcessor(**pixels), self.tokenizer)
        self.eos = json.loads((directory / "generation_config.json").read_bytes())["eos_token_id"]
        self.tool_end, = self.tokenizer.encode("</tool_call>")
        self.think_end, = self.tokenizer.encode("</think>")

    def prepare(self, messages, effort, tools=None):
        from .modalities import images_in

        ids = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True,
                                                  add_generation_prompt=True, reasoning_effort=effort)
        images = [open_image(p) for p in images_in(messages)]
        placeholder = self.processor.image_token_id
        if ids.count(placeholder) != len(images):
            raise ValueError("image placeholders must correspond one-to-one with supplied images")
        if not images:
            return ids, None, None
        encoded = self.processor.image_processor(images=images, max_pixels=IMAGE_PIXELS)
        grids = encoded["image_grid_thw"]
        counts = iter(int(t) * int(h) * int(w) // self.processor.image_processor.merge_size ** 2
                      for t, h, w in grids.tolist())
        expanded = []
        for token in ids:
            if token == placeholder:
                expanded.extend([token] * next(counts))
            else:
                expanded.append(token)
        return expanded, encoded["pixel_values"], grids
