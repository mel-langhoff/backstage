from PIL import Image, ImageOps, ImageFilter
import numpy as np


def load(path):
    with Image.open(path) as src:
        frame = ImageOps.exif_transpose(src).convert("RGBA")
        paper = Image.new("RGB", frame.size, "white")
        paper.paste(frame, mask=frame.getchannel("A"))
        return paper.convert("L")


def render(ink):
    return Image.fromarray(np.where(ink, 0, 255).astype('uint8'))


def expand(mask, radius):
    return np.asarray(render(~mask).filter(ImageFilter.MaxFilter(radius*2+1))) > 0


def linework(im):
    g = np.asarray(im.filter(ImageFilter.GaussianBlur(.65)))
    raw = np.asarray(im)
    r = max(1, round(min(im.size)/520))
    yield "baseline", raw < 128
    yield "deep_ink", raw < 27
    # Gray and black merge at 128. Cut a thin white channel into the gray side.
    dark = g < 28
    gray = (g >= 28) & (g < 128)
    seam = expand(dark, 2*r) & gray
    yield "separation", (raw < 128) & ~seam
    yield "wide_separation", (raw < 128) & ~(expand(dark, 4*r) & gray)
    # Draw major tonal boundaries on the lighter side of each shadow.
    lines = raw < 28
    for t in (115, 222):
        shade = g < t
        lines |= expand(shade, r) & ~shade
    yield "contours", lines
    solid = expand(~expand(~dark, 3*r), 3*r)
    shadow = expand(~expand(~gray, 2*r), 2*r)
    contact = expand(solid, 3*r) & expand(shadow, r) & gray
    region = np.zeros_like(dark)
    h, w = region.shape
    region[round(.55*h):round(.93*h), round(.21*w):round(.79*w)] = True
    yield "jaw", (raw < 128) & ~(contact & region)
    yield "clean_rim", (raw < 128) & ~contact
    # Leave the outer edge of the face dark, with a white gap just outside.
    outer = dark & expand(shadow, 5*r) & ~expand(shadow, r) & solid
    yield "outer_rim", (raw < 128) & ~outer
    yield "jaw_outer", (raw < 128) & ~(outer & region)
    yield "soft_features", (raw < 192) & ~contact
