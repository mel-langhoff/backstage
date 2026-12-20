"""Run from the Night School project. Never writes into ComfyUI."""
from pathlib import Path
from datetime import datetime
import json
import sys
import webbrowser
import html
import base64
from portrait import load, render, linework, np

ROOT = Path(__file__).resolve().parent.parent
BATCH = ROOT.parent / "ComfyUI_windows_portable/ComfyUI/output/night_school/batch"
OUTPUT = ROOT / "outputs/portraits"
OPTIONS = ["jaw_outer", "jaw", "clean_rim", "outer_rim", "separation",
           "wide_separation", "soft_features", "contours", "deep_ink", "baseline"]


def sources(arg, batch):
    if Path(arg).is_file():
        return [Path(arg).resolve()]
    subjects = sorted(batch.iterdir()) if arg == "--all" else [batch / arg]
    found = []
    for folder in subjects:
        candidates = list(folder.glob("stencil_*.png"))
        if candidates:
            found.append(max(candidates, key=lambda p:(p.stat().st_mtime_ns, p.name)))
    if not found:
        raise FileNotFoundError(f"No stencil_*.png for {arg} under {batch}")
    return found


def process(src, dest):
    im = load(src)
    dest.mkdir(parents=True)
    im.save(dest / "source.png")
    ref = np.asarray(im) < 128
    report = {"input": str(src), "size": im.size, "changes": {}}
    for name, ink in linework(im):
        render(ink).save(dest / (name + ".png"))
        report["changes"][name] = {
            "removed_black_pixels": int((ref & ~ink).sum()),
            "added_black_pixels": int((ink & ~ref).sum()),
            "solid": bool(ink.all() or not ink.any())}
    (dest / "changes.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    # Embed pixels locally so browser canvas export also works from file URLs.
    data = {key:base64.b64encode((dest/(key+".png")).read_bytes()).decode()
            for key in ["source", *OPTIONS]}
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    page = template.replace("@@DATA@@",json.dumps(data)).replace("@@TITLE@@",html.escape(src.parent.name+" / "+src.name))
    (dest/"index.html").write_text(page,encoding="utf8")
    return report


def main(args):
    files = sources(args[0] if args else "00_biggie", BATCH)
    root = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    links, failures = [], []
    for n, path in enumerate(files,1):
        print(f"[{n}/{len(files)}] {path.parent.name} / {path.name}",flush=True)
        folder = root / f"{n:03}"
        try:
            report = process(path,folder)
        except (OSError, ValueError) as error:
            failures.append(str(error))
            print(error)
            continue
        count = report["changes"]["jaw_outer"]["removed_black_pixels"]
        print(f"Jaw outer preset cleared {count} dark pixels." if count else
              "Jaw outer preset unchanged. Try contours or use a grayscale source.")
        links.append(f'<p><a href="{folder.name}/index.html">{html.escape(path.parent.name)}</a></p>')
    if not links:
        raise SystemExit("No readable images.")
    page = root/"index.html"
    if len(files)==1:
        page = root/"001/index.html"
    else:
        page.write_text('<meta charset="utf-8"><title>Portrait Lab</title><body style="font:20px system-ui;margin:5%"><h1>Portrait Lab</h1>'+"".join(links),encoding="utf8")
    print(page)
    webbrowser.open(page.as_uri())
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
