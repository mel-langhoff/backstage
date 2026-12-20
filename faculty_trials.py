"""Controlled FLUX generation experiments for Night School."""
import argparse
import ast
import copy
import html
import json
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageOps

from flux_audition import BASE_URL, build_workflow
from night_school.clients.outputs import extract_output_paths

ROOT = Path(__file__).resolve().parent
PORTABLE = ROOT.parent / "ComfyUI_windows_portable"
COMFY = PORTABLE / "ComfyUI"
INPUT = COMFY / "input/night_school"
OUT = COMFY / "output"
PROFILES = {
    "portrait": "Keep every person's exact face shape, expression, gaze, age, pose and visible accessories. Preserve the full cheek and chin silhouette. Where the jaw meets a dark neck or collar, leave a narrow continuous white channel following the real jaw. Use one clean mark for each eyelid. Leave the cheeks open white. Preserve the shape of the lips and nostrils. Remove background scenery.",
    "animal": "Preserve the species, pose, ear angles, markings, eyes and muzzle. Group fur or feathers into broad tapered shapes. Keep the silhouette clear against white. Remove background scenery.",
    "landscape": "Preserve the horizon, major foreground forms and distant ridgelines. Separate depth planes with open white gaps. Group foliage and texture into a few large masses. Keep the defining scenery.",
    "object": "Keep the exact silhouette, angles, proportions and openings. Follow the real mechanical joins and curves. Simplify repeated tiny details. Remove background scenery.",
    "general": "Preserve the number, position, proportions and distinctive features of the main subjects. Separate touching shapes using white gaps. Remove distracting background detail."
}
BRIEF = ("Redraw this photograph as a two-tone stencil for hand engraving on 4 by 6 inch glass. "
         "Use pure black ink on white paper. Keep the original framing. ")
FINISH = (" Use crisp connected outlines, broad white spaces and a few flat black shapes. "
          "Omit gray shading, gradients, hatching, grain, text and decorative borders.")


def baseline():
    # Read the project's original prompt without importing PyTorch.
    tree = ast.parse((ROOT/"batch_audition.py").read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t,"id",None)=="PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Cannot locate PROMPT in batch_audition.py")


def trials(profile):
    text = BRIEF + PROFILES[profile] + FINISH
    def make(name, prompt=text, seed=42, steps=20, mp=.4):
        return dict(name=name,prompt=prompt,seed=seed,steps=steps,mp=mp)
    return [
        make("A · Current batch",baseline()),
        make("B · Subject prompt"),
        make("C · Fine ink",text+" Favor tapered pen lines. Keep black areas small and isolated."),
        make("D · Bold cut",text+" Use thick exterior contours, simplified interior cuts and bold connected ink shapes."),
        make("E · Alternate seed",seed=731),
        make("F · More steps",steps=30),
        make("G · Higher resolution",mp=.6)
    ]


def validate(graph):
    for node, key in [("54","image"),("4","text"),("7","seed"),("7","steps"),
                      ("17","resolution.megapixels"),("9","filename_prefix")]:
        if key not in graph.get(node,{}).get("inputs",{}):
            raise ValueError(f"Expected input {node}.{key} in your FLUX workflow")
    active = set()
    def visit(key):
        if key in active:
            return
        active.add(key)
        if key not in graph:
            raise ValueError(f"Missing linked node {key}. Check flux_workflow.json")
        for v in graph[key]["inputs"].values():
            if isinstance(v,list) and len(v)==2 and isinstance(v[0],str) and isinstance(v[1],int):
                visit(v[0])
    visit("9")
    if not {"54","4","7","17"} <= active:
        raise ValueError("The photo, prompt, sampler or resize node is disconnected from SaveImage.")


def configure(template, photo, plan, prefix):
    graph = copy.deepcopy(template)
    graph["54"]["inputs"]["image"] = "night_school/"+photo.name
    graph["4"]["inputs"]["text"] = plan["prompt"]
    graph["7"]["inputs"].update(steps=plan["steps"],seed=plan["seed"])
    graph["17"]["inputs"]["resolution.megapixels"] = plan["mp"]
    graph["9"]["inputs"]["filename_prefix"] = prefix
    return graph


def photos(subject):
    files = sorted(p for p in INPUT.iterdir() if p.is_file() and
                   p.suffix.lower() in {".jpeg",".jpg",".png",".webp"})
    if subject:
        files = [p for p in files if subject.casefold() in (p.name.casefold(),p.stem.casefold())]
        if len(files)>1:
            raise ValueError("Multiple files match. Include the file extension.")
    if not files:
        raise ValueError(f"No matching photos in {INPUT}. Requested {subject or 'all'}")
    return files


def ready():
    try:
        return "system" in requests.get(BASE_URL+"/system_stats",timeout=3).json()
    except (requests.RequestException,ValueError):
        return False


def ensure_server(start):
    if ready():
        return
    if not start or sys.platform!="win32":
        raise RuntimeError("Start ComfyUI on port 8188 and retry.")
    print("Starting portable ComfyUI. Leave its window open.")
    proc = subprocess.Popen([str(PORTABLE/"python_embeded/python.exe"),"-s",
                             "ComfyUI/main.py","--windows-standalone-build"],
                            cwd=PORTABLE,creationflags=subprocess.CREATE_NEW_CONSOLE)
    for _ in range(90):
        time.sleep(2)
        if ready():
            return
        if proc.poll() is not None:
            break
    raise RuntimeError("ComfyUI did not start. Check the portable server window.")


def generate(graph, row, persist, timeout=900):
    reply = requests.post(BASE_URL+"/prompt",json={"prompt":graph},timeout=30)
    if not reply.ok:
        raise RuntimeError(f"ComfyUI rejected the workflow ({reply.status_code}) {reply.text[:1600]}")
    job = row["job"] = reply.json()["prompt_id"]
    print("  Job",job,flush=True)
    persist()
    start = time.monotonic()
    next_log = 10
    while True:
        response = requests.get(BASE_URL+"/history/"+job,timeout=30)
        response.raise_for_status()
        result = response.json().get(job)
        elapsed = time.monotonic()-start
        if result is not None:
            status = result.get("status",{})
            if status.get("status_str")!="success":
                for tag, info in status.get("messages",[]):
                    if tag=="execution_error":
                        raise RuntimeError(f"Node {info.get('node_id')} {info.get('exception_message')}")
                raise RuntimeError(str(status)[:800])
            paths = extract_output_paths({"9":result.get("outputs",{}).get("9",{})},OUT)
            if not paths or not paths[0].is_file():
                raise RuntimeError("SaveImage returned no accessible file.")
            path = paths[0].resolve()
            if not path.is_relative_to(OUT.resolve()):
                raise ValueError("Unexpected output location")
            with Image.open(path) as image:
                row["size"] = list(image.size)
            return path
        if elapsed>=timeout:
            raise TimeoutError(f"Job {job} may still be running. No more jobs submitted.")
        if elapsed>=next_log:
            print(f"  Waiting for ComfyUI · {elapsed:.0f}s",flush=True)
            next_log += 10
        time.sleep(2)


def gallery(folder, rows):
    (folder/"trials.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    esc = html.escape
    blocks = []
    for src in dict.fromkeys(row["photo"] for row in rows):
        blocks.append(f'<h2>{esc(Path(src).name)}</h2><section>')
        for row in [r for r in rows if r["photo"]==src]:
            blocks.append(f'<article><h3>{esc(row["name"])}</h3>')
            if "output" in row:
                url = esc(Path(row["output"]).as_uri())
                blocks.append(f'<a href="{url}" target="_blank"><img loading="lazy" src="{url}" alt="Stencil"></a>')
            blocks.append(f'<p>{row["steps"]} steps · {row["mp"]} MP · seed {row["seed"]}</p>')
            if "size" in row:
                w,h = row["size"]
                blocks.append(f'<p>{w} × {h} px · {row["seconds"]}s</p>')
            blocks.append(f'<p>{esc(row.get("error",row.get("review","Waiting for result")))}</p>')
            blocks.append(f'<details><summary>Prompt</summary>{esc(row["prompt"])}</details>')
            if "output" in row:
                blocks.append(f'<button data-url="{esc(Path(src).as_uri())}">Show photo</button>')
                blocks.append(f'<a download href="{url}">Save PNG</a>')
            blocks.append('</article>')
        blocks.append('</section>')
    page = folder/"index.html"
    template = (ROOT/"faculty_gallery.html").read_text(encoding="utf8")
    page.write_text(template.replace("<!--results-->","".join(blocks)),encoding="utf8")
    return page


def contact_sheet(folder, rows):
    # One sheet per subject, with space for the source plus seven trials.
    for n,photo in enumerate(dict.fromkeys(r["photo"] for r in rows),1):
        items = [("Source",photo)] + [(r["name"].replace("·","-"),r.get("output"))
                                      for r in rows if r["photo"]==photo]
        sheet = Image.new("RGB",(1600,480*((len(items)+3)//4)),"#201b2b")
        draw = ImageDraw.Draw(sheet)
        for i,(label,path) in enumerate(items):
            x,y = i%4*400,i//4*480
            draw.text((x+10,y+6),label,fill="white",font_size=19)
            if path:
                with Image.open(path) as im:
                    small = ImageOps.exif_transpose(im).convert("RGB")
                    small.thumbnail((384,432))
                    sheet.paste(small,(x+200-small.width//2,y+255-small.height//2))
        sheet.save(folder/f"compare_{n:03}.png")


def review(rows):
    try:
        from batch_audition import create_inspector
        inspector = create_inspector()
    except Exception as exc:
        print("Dean unavailable. Images retained.",exc)
        return
    for row in rows:
        if "output" not in row:
            continue
        try:
            image = Path(row["output"])
            warnings = inspector.inspect(image,Path(row["photo"]))
            metrics = json.loads(image.with_suffix(".json").read_text())["metrics"]
            row["metrics"] = metrics
            row["review"] = (" · ".join(warnings) or "No warnings") + f' · Purity {metrics["purity"]:.1f}%'
            if metrics.get("likeness") is not None:
                row["review"] += f' · Similarity {metrics["likeness"]:.3f}'
        except Exception as exc:
            row["review"] = f"Inspection skipped. {exc}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("subject",nargs="?")
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--profile",choices=PROFILES)
    parser.add_argument("--only",default="ABCDEFG",help="Trial letters, e.g. BD")
    parser.add_argument("--start",action="store_true")
    parser.add_argument("--no-dean",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if args.subject and args.all:
        parser.error("Choose a subject or --all")
    if not args.only or set(args.only.upper())-set("ABCDEFG"):
        parser.error("Use trial letters A through G")
    subject = None if args.all else args.subject or "00_biggie"
    files = photos(subject)
    profile = args.profile or ("portrait" if subject and files[0].stem.lower()=="00_biggie" else "general")
    plans = [p for p in trials(profile) if p["name"][0] in args.only.upper()]
    template = build_workflow()
    validate(template)
    count = len(files)*len(plans)
    print(f"{len(files)} photo(s) · {profile} · {count} FLUX jobs")
    if args.dry_run:
        print("Workflow links checked. No jobs submitted.")
        return 0
    ensure_server(args.start)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/"night_school/faculty_trials"/stamp
    folder.mkdir(parents=True)
    print("Results",folder)
    rows = []
    try:
        for i,photo in enumerate(files,1):
            for plan in plans:
                row = dict(plan,photo=str(photo),profile=profile)
                rows.append(row)
                print(f'[{len(rows)}/{count}] {photo.name} · {plan["name"]}',flush=True)
                prefix = f'night_school/faculty_trials/{stamp}/{i:03}/{plan["name"][0]}'
                graph = configure(template,photo,plan,prefix)
                begin = time.monotonic()
                try:
                    path = generate(graph,row,lambda:gallery(folder,rows))
                    row.update(output=str(path),seconds=round(time.monotonic()-begin,1),
                               review="Not inspected")
                    print("  Saved",path.name,row["size"])
                except Exception as exc:
                    row["error"] = str(exc)
                    print("  Failed",exc)
                    if isinstance(exc,(requests.RequestException,TimeoutError)) or "job" not in row:
                        raise
                finally:
                    gallery(folder,rows)
        if not args.no_dean and any("output" in r for r in rows):
            print("The Dean is inspecting the new outputs...")
            review(rows)
    finally:
        if rows:
            page = gallery(folder,rows)
            try:
                contact_sheet(folder, rows)
            except Exception as error:
                print("Contact sheet unavailable",error)
            print("Gallery",page)
            webbrowser.open(page.as_uri())
    succeeded = sum("output" in r for r in rows)
    print(f"Generated {succeeded}/{count}")
    return int(succeeded!=count)


if __name__=="__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("Stopped. An already submitted job may finish in ComfyUI.")
    except Exception as exc:
        sys.exit(f"Stopped. {exc}")
