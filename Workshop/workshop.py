"""Offline stencil refinement. Only Pillow and the standard library are required."""
from pathlib import Path
import html
import json
import sys
import webbrowser
from datetime import datetime
from PIL import Image, ImageOps, ImageFilter

HOME = Path.home() / "Documents/coding_projects"
COMFY = HOME / "ComfyUI_windows_portable/ComfyUI"
BATCH = COMFY / "output/night_school/batch"
OUTPUT = HOME / "night_school/outputs/workshop"
EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def gray(path):
    with Image.open(path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        paper = Image.new("RGB", rgba.size, "white")
        paper.paste(rgba, mask=rgba.getchannel("A"))
        return paper.convert("L")


def fixed(im, threshold):
    return im.point([0 if x < threshold else 255 for x in range(256)])


def otsu(im):
    counts = im.histogram()
    total = sum(counts)
    brightness = sum(i * n for i, n in enumerate(counts))
    left = subtotal = 0
    best, threshold = -1, 128
    for i, n in enumerate(counts[:-1]):
        left += n
        subtotal += i * n
        if not left or left == total:
            continue
        score = (subtotal * total - brightness * left) ** 2 / (left * (total - left))
        if score > best:
            best, threshold = score, i + 1
    return threshold


def adaptive(im, radius, offset):
    mean = im.filter(ImageFilter.BoxBlur(radius))
    data = bytes(0 if x == 0 or x + offset < m else 255
                 for x, m in zip(im.tobytes(), mean.tobytes()))
    return Image.frombytes("L", im.size, data)


def center(im):
    box = ImageOps.invert(im).getbbox()
    if not box or im.getextrema() == (0, 0):
        return im.copy()
    target = tuple(max(1, round(n * .92)) for n in im.size)
    crop = im.crop(box)
    factor = min(a/b for a,b in zip(target, crop.size))
    crop = crop.resize(tuple(max(1, round(n * factor)) for n in crop.size),
                       Image.Resampling.NEAREST)
    result = Image.new("L", im.size, 255)
    result.paste(crop, ((im.width-crop.width)//2, (im.height-crop.height)//2))
    return result


def variants(im):
    yield "00_original", im
    for t in (96, 128, 160):
        yield f"0{(t-64)//32}_fixed_{t}", fixed(im, t)
    base = fixed(im, otsu(im))
    yield "04_otsu", base
    for label, radius, offset in [("05_adaptive_fine",3,5),
                                  ("06_adaptive_balanced",7,10),
                                  ("07_adaptive_broad",15,15)]:
        yield label, adaptive(im, radius, offset)
    yield "08_centered", center(base)
    yield "09_smooth", base.filter(ImageFilter.MedianFilter(3))
    yield "10_bolder", base.filter(ImageFilter.MinFilter(3))
    yield "11_thinner", base.filter(ImageFilter.MaxFilter(3))


def metrics(im, baseline):
    mask = fixed(im, 128)
    pixels = im.width * im.height
    box = ImageOps.invert(mask).getbbox()
    area = (box[2]-box[0])*(box[3]-box[1]) if box else 0
    hist = im.histogram()
    raw, ref = mask.tobytes(), baseline.tobytes()
    ink = raw.count(0)
    lost = sum(a == 0 and b != 0 for a,b in zip(ref, raw))
    original = ref.count(0)
    added = ink - original + lost
    return dict(ink_percent=round(100*ink/pixels,2),
                bounds_percent=round(100*area/pixels,2),
                intermediate_pixels=pixels-hist[0]-hist[255],
                lost_pixels=lost, added_pixels=added,
                solid=ink in (0,pixels))


def discover(root):
    if not root.is_dir():
        raise FileNotFoundError(f"Cannot find {root}. Drag a stencil onto Start Workshop.cmd.")
    found = []
    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            choices = list(folder.glob("stencil_*.png"))
            if choices:
                found.append(max(choices, key=lambda p: (p.stat().st_mtime_ns,p.name)))
    return found


def process(path, out):
    im = gray(path)
    out.mkdir(parents=True, exist_ok=False)
    base = fixed(im, 128)
    report = {"source": str(path), "otsu_threshold": otsu(im), "variants": {}}
    for label, image in variants(im):
        image.save(out / (label+".png"))
        report["variants"][label] = metrics(image, base)
    (out/"comparison.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def gallery(run, items, errors):
    sections = []
    for folder, title, report in items:
        cards = []
        for label, m in report["variants"].items():
            url = f"{folder}/{label}.png"
            warning = " · SOLID IMAGE" if m["solid"] else ""
            cards.append(f"""<article><a href="{url}" target="_blank"><img loading="lazy"
            src="{url}" alt="{label}"></a><h3>{label[3:].replace('_',' ').title()}{warning}</h3>
            Ink {m['ink_percent']}% · Bounds {m['bounds_percent']}%<br>
            −{m['lost_pixels']:,} / +{m['added_pixels']:,} pixels
            <a download="{folder}_{label}.png" href="{url}">Save PNG</a></article>""")
        sections.append(f'<details {"open" if not sections else ""}><summary>{html.escape(title)}</summary>'
                        f'<section>{"".join(cards)}</section></details>')
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf8")
    body = "".join(sections) + "".join(f"<p>{html.escape(e)}</p>" for e in errors)
    page = run/"index.html"
    page.write_text(template.replace("<!--cards-->", body), encoding="utf8")
    return page


def main(args):
    if args == ["--biggie"]:
        paths = [p for p in discover(BATCH) if p.parent.name.lower() == "00_biggie"]
    elif args:
        paths = [Path(s) for s in args]
    else:
        paths = discover(BATCH)
    if not paths:
        raise SystemExit("No stencils found. Drag a PNG, JPG or WebP onto Start Workshop.cmd.")
    run = OUTPUT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run.mkdir(parents=True)
    items, errors = [], []
    for i, path in enumerate(paths, 1):
        print(f"[{i}/{len(paths)}] {path.parent.name} / {path.name}", flush=True)
        folder = f"{i:03}"
        try:
            if path.suffix.lower() not in EXT:
                raise ValueError("Choose image files only")
            report = process(path, run/folder)
            items.append((folder, f"{folder}  {path.parent.name} / {path.name}", report))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            errors.append(f"{path.name} - {exc}")
            print(errors[-1])
    page = gallery(run, items, errors)
    print(f"Completed {len(items)}. Failed {len(errors)}.\n{page}")
    if not webbrowser.open(page.as_uri()) or errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
