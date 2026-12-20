import argparse
import copy
import shutil
import time
import json
import uuid
import websocket
from pathlib import Path
import requests
from PIL import Image, ImageOps
from flux_audition import build_workflow, BASE_URL

ROOT = Path(__file__).resolve().parent
COMFY = ROOT.parent / 'ComfyUI_windows_portable' / 'ComfyUI'
STAGE = COMFY / 'input' / 'art_batch' / uuid.uuid4().hex
STAGE.mkdir(parents=True, exist_ok=True)
EXT = {'.jpg', '.jpeg', '.png', '.webp'}

def stage(path, name, reference=False):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        if reference:
            im = ImageOps.grayscale(im).point(lambda p: 0 if p < 180 else 255).convert('RGB')
        im.save(STAGE / name)
    return STAGE.relative_to(COMFY / 'input').as_posix() + '/' + name

def progress(job, ws, started):
    sampling_started = None
    last_step = 0
    last_print = 0
    while True:
        try:
            raw = ws.recv()
            if isinstance(raw, str):
                event = json.loads(raw)
                data = event.get('data', {})
                if data.get('prompt_id') == job:
                    if event.get('type') == 'executing':
                        print(f"\nStage: node {data.get('node') or 'finished'}", flush=True)
                    if event.get('type') == 'progress' and str(data.get('node', '7')) == '7':
                        step, total = data['value'], data['max']
                        now = time.monotonic()
                        if sampling_started is None:
                            sampling_started = now
                        eta = (now - sampling_started) / (step - 1) * (total - step) if step > 1 else None
                        filled = int(30 * step / max(total, 1))
                        remaining = f'{eta:.0f}s' if eta is not None else 'estimating'
                        print(f"\rSampling [{'#'*filled}{'-'*(30-filled)}] {step}/{total} | ETA {remaining} | elapsed {now-started:.0f}s   ", end='', flush=True)
                        last_step = step
        except websocket.WebSocketTimeoutException:
            pass
        except (websocket.WebSocketException, OSError) as error:
            print(f"\nLive progress unavailable: {error}. Checking history instead.")
            ws = None
            break
        now = time.monotonic()
        if now - last_print >= 2:
            last_print = now
            r = requests.get(BASE_URL + '/history/' + job, timeout=30)
            r.raise_for_status()
            result = r.json().get(job)
            if result:
                print()
                return result
            if not last_step:
                print(f"\rPreparing / loading model | elapsed {now-started:.0f}s   ", end='', flush=True)
    while True:
        r = requests.get(BASE_URL + '/history/' + job, timeout=30)
        r.raise_for_status()
        result = r.json().get(job)
        if result:
            return result
        print(f"\rWaiting | elapsed {time.monotonic()-started:.0f}s   ", end='', flush=True)
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=int, choices=range(1, 21), default=6, metavar="1-20")
    args = parser.parse_args()
    input_dir = ROOT / 'input'
    output_dir = ROOT / 'output'
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    (ROOT / 'datasets/references').mkdir(parents=True, exist_ok=True)
    photos = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not photos:
        print(f'Put photographs in {input_dir} and run again.')
        return
    refs = sorted(p for p in (ROOT / 'datasets/references').iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not refs:
        raise SystemExit('No stencils found in datasets/references.')
    refs = refs[:args.references]
    print(f'Using {len(refs)} artistic references.')
    staged_refs = []
    for index, ref in enumerate(refs, 1):
        print(f'Artistic reference {index}: {ref.name}')
        staged_refs.append(stage(ref, f'reference_{index}.png', True))
    for batch_index, source in enumerate(photos, 1):
        subject = source.stem
        photo = stage(source, f'photo_{batch_index}.png')
        w = copy.deepcopy(build_workflow())
        w['54']['inputs']['image'] = photo
        for index, ref in enumerate(staged_refs, 1):
            node = str(max(map(int, w)) + 1)
            w[node] = {'class_type': 'LoadImage', 'inputs': {'image': ref}}
            w['17']['inputs'][f'images.image{index}'] = [node, 0]
        w['4']['inputs']['text'] = 'Transform the first image into a professional black and white hand engraving stencil. Preserve the first image subject identity, facial features, expression, pose and anatomy. Use all subsequent images only as artistic style inspiration. Never copy their subjects, poses or accessories. Produce one portrait of the first image, not a collage. Clean variable thickness contours, selective solid black shadows, white negative space. Remove background scenery. No gradients or crosshatching.'
        w['9']['inputs']['filename_prefix'] = 'night_school/art_batch_progress/' + STAGE.name + '/' + subject
        print(f"\nBatch [{batch_index}/{len(photos)}] Generating {subject}", flush=True)
        client_id = str(uuid.uuid4())
        ws_url = BASE_URL.replace('http://', 'ws://').replace('https://', 'wss://')
        ws = websocket.create_connection(ws_url + '/ws?clientId=' + client_id, timeout=5)
        ws.settimeout(1)
        started = time.monotonic()
        try:
            r = requests.post(BASE_URL + '/prompt', json={'prompt': w, 'client_id': client_id}, timeout=30)
            if not r.ok:
                raise RuntimeError(r.text)
            result = progress(r.json()['prompt_id'], ws, started)
        finally:
            ws.close()
        if result.get('status', {}).get('status_str') != 'success':
            raise RuntimeError(result.get('status'))
        print(f"\nCompleted {subject} in {time.monotonic()-started:.1f}s")
        for output in result.get('outputs', {}).values():
            for im in output.get('images', []):
                if im.get('type') != 'output':
                    continue
                saved = COMFY / 'output' / im.get('subfolder', '') / im['filename']
                dest = output_dir / f'{subject}_{STAGE.name[:8]}_{batch_index}_{saved.name}'
                shutil.copy2(saved, dest)
                print(dest)

if __name__ == '__main__':
    main()
