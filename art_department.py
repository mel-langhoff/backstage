import argparse
import copy
import json
import time
from pathlib import Path
from uuid import uuid4
import requests
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:8188'
COMFY = ROOT.parent / 'ComfyUI_windows_portable' / 'ComfyUI'
PROMPT = ('Redraw only the subject of the first image as a professional hand-engraving stencil. '
          'The second image is an example of artistic technique only. Do not copy its subject, pose, '
          'objects or facial features. Preserve the first image identity, anatomy, expression and objects. '
          'Use the second image style: confident tapered contours, sculpted solid black shadows, '
          'clean white negative space, clearly separated features. Black ink on pure white. '
          'Remove background scenery. No gradients, gray shading or crosshatching.')

def build(base, subject, reference, prefix):
    w = copy.deepcopy(base)
    w['54']['inputs']['image'] = subject
    w['60'] = {'class_type':'LoadImage','inputs':{'image':reference}}
    w['17']['inputs']['images.image0'] = ['54',0]
    w['17']['inputs']['images.image1'] = ['60',0]
    w['17']['inputs']['resolution.megapixels'] = .4
    w['4']['inputs']['text'] = PROMPT
    w['7']['inputs'].update(steps=20,seed=42)
    w['9']['inputs']['filename_prefix'] = prefix
    return w

def prepare(path, destination, reference=False):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white'); bg.alpha_composite(im)
        im = bg.convert('RGB')
        if reference: im = ImageOps.grayscale(im).point(lambda p: 0 if p < 180 else 255).convert('RGB')
        im.save(destination)

def gallery(paths, destination):
    canvas = Image.new('RGB',(1200,440),'white'); draw=ImageDraw.Draw(canvas)
    for i,(label,path) in enumerate(zip(('Original','Style reference','Generated'),paths)):
        with Image.open(path) as im:
            im=ImageOps.contain(im.convert('RGB'),(390,400))
            canvas.paste(im,(i*400+(400-im.width)//2,30+(400-im.height)//2))
        draw.text((i*400+10,8),label,fill='black')
    canvas.save(destination)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--photo',type=Path,default=ROOT/'datasets/paired/1/banjo-original.jpg'); p.add_argument('--reference',type=Path,default=ROOT/'datasets/references/cat_stencil_4x6.webp'); a=p.parse_args()
    for path in (a.photo,a.reference):
        if not path.is_file(): p.error(f'Missing image: {path}')
    if a.photo.resolve()==a.reference.resolve(): p.error('Use different images.')
    from flux_audition import build_workflow
    requests.get(BASE+'/system_stats',timeout=10).raise_for_status()
    run=uuid4().hex[:12]; folder=COMFY/'input'/'art_department'/run; folder.mkdir(parents=True)
    prepare(a.photo,folder/'subject.png'); prepare(a.reference,folder/'reference.png',True)
    prefix=f'night_school/art_department/{run}/stencil'
    w=build(build_workflow(),f'art_department/{run}/subject.png',f'art_department/{run}/reference.png',prefix)
    out=COMFY/'output'/'night_school'/'art_department'/run; out.mkdir(parents=True,exist_ok=True)
    (out/'workflow.json').write_text(json.dumps(w,indent=2),encoding='utf-8')
    print('Results:',out,flush=True)
    r=requests.post(BASE+'/prompt',json={'prompt':w},timeout=30)
    if not r.ok: print(r.text)
    r.raise_for_status(); job=r.json()['prompt_id']; print('Job:',job)
    start=time.monotonic()
    while time.monotonic()-start<600:
        r=requests.get(BASE+'/history/'+job,timeout=30); r.raise_for_status(); result=r.json().get(job)
        if result:
            if result.get('status',{}).get('status_str')!='success': raise RuntimeError(result.get('status'))
            images=result.get('outputs',{}).get('9',{}).get('images',[])
            if not images: raise RuntimeError('No saved image')
            item=images[0]; generated=COMFY/'output'/item.get('subfolder','')/item['filename']
            gallery([folder/'subject.png',folder/'reference.png',generated],out/'compare.png'); print('Comparison:',out/'compare.png'); return
        print(f'Waiting: {int(time.monotonic()-start)}s'); time.sleep(5)
    raise TimeoutError('Job may still be running in ComfyUI; check before resubmitting.')
if __name__=='__main__': main()
