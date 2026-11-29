"""How the image servers encode a generated picture (user principle 2026-11-29).

The models' decoders end in 8-bit RGB (Qwen-Image 2.1: RGBA) bitmaps; that bitmap is the output, so:
  png (default)  lossless, the bitmap exactly (alpha kept where the model produced one)
  webp           output_compression 100 (the default) = lossless WebP (exact, alpha kept); below 100 lossy WebP
                 at that quality
  jpeg           lossy; output_compression = quality, default 100 with full-resolution chroma (4:4:4); below 100
                 Pillow's standard 4:2:0. No alpha (the picture is flattened by dropping it).
output_compression is OpenAI's field (0-100, default 100); it is ignored for png, which is always lossless.
Before 2026-11-29 jpeg / webp used Pillow's defaults (quality 75 with 4:2:0 / 80), and Qwen-Image dropped the alpha
channel unless background=transparent.
"""
import io

FORMATS = ("png", "jpeg", "webp")


class OutputError(ValueError):
    pass


def parse(req):
    """(format, quality) from a request dict (or multipart fields): output_format and output_compression."""
    name = str(req.get("output_format") or "png").lower()
    if name == "jpg":
        name = "jpeg"
    if name not in FORMATS:
        raise OutputError(f"output_format must be one of {', '.join(FORMATS)}")
    raw = req.get("output_compression")
    if raw in (None, ""):
        return name, 100
    try:
        quality = int(raw)
    except (TypeError, ValueError):
        raise OutputError("output_compression must be an integer 0-100")
    if not 0 <= quality <= 100:
        raise OutputError("output_compression must be an integer 0-100")
    return name, quality


def opaque(image):
    """RGBA whose alpha is 255 everywhere -> RGB (the same information); anything else unchanged."""
    if image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
        return image.convert("RGB")
    return image


def encode(image, name, quality=100):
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
