"""How the image servers encode a generated picture (user principle 2026-11-29).

The models' decoders end in 8-bit RGB (Qwen-Image 2.1: RGBA) bitmaps; that bitmap is the output, so:
  png (default)  lossless, the bitmap exactly (alpha kept where the model produced one)
  webp           output_compression 100 (the default) = lossless WebP (exact, alpha kept); below 100 lossy WebP
                 at that quality
  jpeg           lossy; output_compression = quality, default 100 with full-resolution chroma (4:4:4); below 100
                 Pillow's standard 4:2:0. No alpha (the picture is flattened by dropping it).
output_compression is OpenAI's field (0-100, default 100); it is ignored for png, which is always lossless.
bit_depth (png only): 8 (default; what the official pipelines output) or 16, quantized straight from the decoder's
float output (never via the 8-bit image): round(x * 65535) per channel, RGB or RGBA (user decision 2026-11-29).
Before 2026-11-29 jpeg / webp used Pillow's defaults (quality 75 with 4:2:0 / 80), and Qwen-Image dropped the alpha
channel unless background=transparent.
"""
import io

import numpy as np

FORMATS = ("png", "jpeg", "webp")


class OutputError(ValueError):
    pass


def parse(req):
    """(format, quality, bits) from a request dict (or multipart fields): output_format, output_compression and
    bit_depth."""
    name = str(req.get("output_format") or "png").lower()
    if name == "jpg":
        name = "jpeg"
    if name not in FORMATS:
        raise OutputError(f"output_format must be one of {', '.join(FORMATS)}")
    bits = req.get("bit_depth")
    if bits in (None, ""):
        bits = 8
    elif str(bits) not in ("8", "16"):
        raise OutputError("bit_depth must be 8 or 16")
    bits = int(bits)
    if bits == 16 and name != "png":
        raise OutputError("bit_depth 16 needs output_format png (jpeg and webp hold 8 bits per channel)")
    raw = req.get("output_compression")
    if raw in (None, ""):
        return name, 100, bits
    try:
        quality = int(raw)
    except (TypeError, ValueError):
        raise OutputError("output_compression must be an integer 0-100")
    if not 0 <= quality <= 100:
        raise OutputError("output_compression must be an integer 0-100")
    return name, quality, bits


def opaque(image):
    """RGBA whose alpha is 255 everywhere -> RGB (the same information); anything else unchanged."""
    if image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
        return image.convert("RGB")
    return image


def crop(pixels, box):
    """The float pixels cropped like PIL's image.crop(box) (left, top, right, bottom); None stays None."""
    if pixels is None:
        return None
    left, top, right, bottom = box
    return pixels[top:bottom, left:right]


def resize(pixels, size):
    """The float pixels resized like image.resize(size, LANCZOS), per channel in 32-bit float (no 8-bit step)."""
    from PIL import Image
    if pixels is None:
        return None
    planes = [np.asarray(Image.fromarray(np.ascontiguousarray(pixels[..., c], dtype=np.float32), "F")
                         .resize(size, Image.LANCZOS)) for c in range(pixels.shape[-1])]
    return np.clip(np.stack(planes, axis=-1), 0.0, 1.0)


def png16(image, pixels, exact=True):
    """16-bit PNG of the decoder's float pixels (H, W, C) in [0, 1], with the channels of `image` (RGB or RGBA).
    exact: check that the pixels round to `image` at 8 bits (they are the same picture)."""
    import cv2
    bands = len(image.getbands())
    if pixels is None or pixels.ndim != 3 or pixels.shape[:2] != (image.height, image.width) or pixels.shape[2] < bands:
        raise OutputError("bit_depth 16 is not available for this picture")
    x = np.clip(pixels[..., :bands], 0.0, 1.0)
    if exact and not np.array_equal((x * 255).round().astype(np.uint8), np.asarray(image)):
        raise OutputError("bit_depth 16: the float output does not match the picture")
    u16 = (x * 65535.0).round().astype(np.uint16)
    order = [2, 1, 0, 3][:bands] if bands in (3, 4) else list(range(bands))   # OpenCV writes BGR(A)
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(u16[..., order]), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise OutputError("16-bit PNG encoding failed")
    return buf.tobytes()


def encode(image, name, quality=100, bits=8, pixels=None, exact=True):
    """Bytes of the picture in the requested format. bits=16 (png) needs the decoder's float pixels."""
    if bits == 16:
        return png16(image, pixels, exact)
    buf = io.BytesIO()
    if name == "png":
        image.save(buf, format="PNG")
    elif name == "webp":
        if quality >= 100:
            image.save(buf, format="WEBP", lossless=True, exact=True, quality=100, method=4)
        else:
            image.save(buf, format="WEBP", quality=quality)
    elif name == "jpeg":
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        if quality >= 100:
            rgb.save(buf, format="JPEG", quality=100, subsampling=0)
        else:
            rgb.save(buf, format="JPEG", quality=quality)
    else:
        raise OutputError(f"output_format must be one of {', '.join(FORMATS)}")
    return buf.getvalue()
