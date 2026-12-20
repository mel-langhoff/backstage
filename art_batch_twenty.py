import argparse
import copy
import time
from pathlib import Path
import requests
from PIL import Image, ImageOps
from flux_audition import build_workflow, BASE_URL

ROOT = Path(__file__).resolve().parent
COMFY = ROOT.parent / 'ComfyUI_windows_portable' / 'ComfyUI'
STAGE = COMFY / 'input' / 'art_batch'
STAGE.mkdir(parents=True, exist_ok=True)
EXT = {'.jpg', '.jpeg', '.png', '.webp'}

def stage(path, name, reference=False):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        if reference:
            im = ImageOps.grayscale(im).point(lambda p: 0 if p < 180 else 255).convert('RGB')
        im.save(STAGE / name)
    return 'art_batch/' + name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=int, choices=range(1, 21), default=20, metavar="1-20")
    args = parser.parse_args()
    refs = sorted(p for p in (ROOT / 'datasets/references').iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if not refs:
        raise SystemExit('No stencils found in datasets/references.')
    refs = refs[:args.references]
    print(f'Using {len(refs)} artistic references.')
    staged_refs = []
    for index, ref in enumerate(refs, 1):
        print(f'Artistic reference {index}: {ref.name}')
        staged_refs.append(stage(ref, f'reference_{index}.png', True))
    for subject in ('sarel', 'biggie'):
        candidates = [p for folder in (ROOT / 'datasets/benchmarks', COMFY / 'input/night_school', COMFY / 'input') if folder.exists() for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT and p.stem.lower() in (subject, '00_' + subject)]
        if not candidates:
            print('Missing photograph:', subject)
            continue
        photo = stage(candidates[0], subject + '.png')
        w = copy.deepcopy(build_workflow())
        w['54']['inputs']['image'] = photo
        for index, ref in enumerate(staged_refs, 1):
            node = str(max(map(int, w)) + 1)
            w[node] = {'class_type': 'LoadImage', 'inputs': {'image': ref}}
            w['17']['inputs'][f'images.image{index}'] = [node, 0]
        w['4']['inputs']['text'] = 'Transform the first image into a professional black and white hand engraving stencil. Preserve the first image subject identity, facial features, expression, pose and anatomy. Use all subsequent images only as artistic style inspiration. Never copy their subjects, poses or accessories. Produce one portrait of the first image, not a collage. Clean variable thickness contours, selective solid black shadows, white negative space. Remove background scenery. No gradients or crosshatching.'
        w['9']['inputs']['filename_prefix'] = 'night_school/art_batch_twenty/' + subject
        print('Generating', subject, flush=True)
        r = requests.post(BASE_URL + '/prompt', json={'prompt': w}, timeout=30)
        if not r.ok:
            raise RuntimeError(r.text)
        job = r.json()['prompt_id']
        while True:
            r = requests.get(BASE_URL + '/history/' + job, timeout=30)
            r.raise_for_status()
            result = r.json().get(job)
            if result:
                if result.get('status', {}).get('status_str') != 'success':
                    raise RuntimeError(result.get('status'))
                for output in result.get('outputs', {}).values():
                    for im in output.get('images', []):
                        print(COMFY / 'output' / im.get('subfolder', '') / im['filename'])
                break
            time.sleep(5)

if __name__ == '__main__':
    main()
