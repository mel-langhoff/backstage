"""Local ComfyUI LoRA experiment. Leaves datasets and production workflows unchanged."""
from pathlib import Path
from datetime import datetime
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import requests
import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parent
PORTABLE = ROOT.parent / 'ComfyUI_windows_portable'
COMFY = PORTABLE / 'ComfyUI'
BASE = 'http://127.0.0.1:8188'
EXT = {'.jpg','.jpeg','.png','.webp','.bmp','.heic','.heif','.tiff','.tif'}
KNOWN = {
    '1': 'banjo-original.jpg', '2': 'brus.jpg', '3': 'bobo.png',
    '4': 'quil.jpg', '5': 'PXL_20250602_195158871.jpg', '6': 'asdfcaa.jpg',
    '7': 'presh irl.heif', '8': 'cookies irl.jpg', '9': 'PXL_20250602_195158871.jpg'
}
CAPTION = 'understudy engraving style, deliberate tapered black ink contours, selective solid black shadows, open white spaces, pure white background, two-tone hand engraving illustration'
EDIT = 'Redraw this photograph as an understudy engraving style stencil for hand engraving. Preserve the subject, pose, face and expression. Keep the jaw and neck distinct, use deliberate tapered contours and small solid black shadow shapes, open white spaces and a pure white background. No grayscale shading, gradients, hatching or invented objects.'
NEG = 'photo, gray gradients, color, airbrush, crosshatching, distorted face, invented accessories'

class JobFailed(RuntimeError): pass
class Unsupported(RuntimeError): pass

def open_rgb(path):
    with Image.open(path) as im:
        rgba = ImageOps.exif_transpose(im).convert('RGBA')
        bg = Image.new('RGBA',rgba.size,'white')
        bg.alpha_composite(rgba)
        return bg.convert('RGB')

def enable_heif():
    if not any(p.suffix.lower() in {'.heic','.heif'} for p in (ROOT/'datasets/paired').rglob('*')):
        return
    try:
        import pillow_heif
    except ImportError:
        print('Adding HEIF decoder (one-time small package download)...',flush=True)
        try:
            subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:','pillow-heif'],check=True,timeout=180)
            import pillow_heif
        except Exception as exc:
            print('HEIF decoder unavailable. Any unreadable HEIF pair will be listed as skipped.',exc,flush=True)
            return
    pillow_heif.register_heif_opener()

def photo_hash(im):
    # Exact decoded identity, independent of file metadata or format.
    return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def stencil_score(im):
    a = np.asarray(im.resize((160,160)),dtype=np.int16)
    # White space and a dominant dark ink color are strong stencil cues.
    white = (a.min(axis=2)>=238).mean()
    q = (a//24).reshape(-1,3)
    _, counts = np.unique(q,axis=0,return_counts=True)
    concentration = sorted(counts,reverse=True)[:3]
    return float(white + sum(concentration)/len(q))

def discover(root):
    pairs, issues = [], []
    if not root.is_dir():
        raise ValueError(f'Missing dataset directory {root}')
    for folder in sorted(root.iterdir(),key=lambda p:(not p.name.isdigit(),int(p.name) if p.name.isdigit() else p.name)):
        if not folder.is_dir(): continue
        paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)
        if len(paths)!=2:
            issues.append(f'{folder.name}: expected two images, found {len(paths)}')
            continue
        try:
            ims = [open_rgb(p) for p in paths]
            matches = [i for i,p in enumerate(paths) if p.name.casefold()==KNOWN.get(folder.name,'').casefold()]
            if len(matches)==1:
                i = matches[0]
                rule = 'known photo filename'
            else:
                scores = [stencil_score(im) for im in ims]
                if abs(scores[0]-scores[1]) < .25:
                    issues.append(f'{folder.name}: ambiguous photograph/stencil roles, skipped')
                    continue
                i = int(scores[1]<scores[0])
                rule = 'image appearance heuristic'
            pairs.append(dict(pair=folder.name,photo=str(paths[i]),target=str(paths[1-i]),
                              photo_hash=photo_hash(ims[i]),target_hash=photo_hash(ims[1-i]),role_rule=rule))
        except (OSError,ValueError) as exc:
            issues.append(f'{folder.name}: {exc}')
    # Split connected components of duplicate photos OR artworks to prevent leakage.
    groups = []
    for row in pairs:
        connected = [g for g in groups if any(
            r['photo_hash']==row['photo_hash'] or r['target_hash']==row['target_hash'] for r in g)]
        merged = [row]
        for g in connected:
            merged += g
            groups.remove(g)
        groups.append(merged)
    if len(groups)<3:
        raise ValueError('Need at least three distinct readable groups. '+str(issues))
    # Prefer Banjo and the highest numbered independently matching subject.
    first = next((g for g in groups if any(r['pair']=='1' for r in g)),groups[0])
    second = next(g for g in reversed(groups) if g is not first)
    held = {r['pair'] for g in (first,second) for r in g}
    unique = set()
    for row in pairs:
        key = row['photo_hash'],row['target_hash']
        row['split'] = 'test' if row['pair'] in held else 'train'
        if key in unique: row['split'] = 'duplicate'
        unique.add(key)
    return pairs, issues

def prepare(im, size, target=False):
    if target:
        im = ImageOps.autocontrast(im.convert('L'),cutoff=1).convert('RGB')
    return ImageOps.pad(im,(size,size),method=Image.Resampling.LANCZOS,color='white')

def stage(pairs, folder, rel):
    for i,row in enumerate(pairs):
        if row['split']=='duplicate': continue
        photo = open_rgb(row['photo'])
        target = open_rgb(row['target'])
        for key, im, size, is_target in (('photo_small',photo,256,False),('target_small',target,256,True),
                                           ('photo_eval',photo,640,False),('target_eval',target,640,True)):
            name = f'{i:02}_{key}.png'
            prepare(im,size,is_target).save(folder/name)
            row[key] = f'{rel}/{name}'

def node(kind,**inputs): return {'class_type':kind,'inputs':inputs}

def link(value): return isinstance(value,list) and len(value)==2 and isinstance(value[0],str) and isinstance(value[1],int)

def prune(graph,end):
    needed={}
    def visit(key):
        if key in needed: return
        if key not in graph: raise Unsupported(f'Missing workflow node {key}')
        needed[key]=graph[key]
        for v in graph[key]['inputs'].values():
            if link(v): visit(v[0])
    visit(end)
    return needed

def input_specs(info,name):
    schema=info.get(name)
    if not schema: raise Unsupported(f'ComfyUI does not expose {name}')
    return schema['input'].get('required',{}),schema['input'].get('optional',{})

def train_inputs(info, model, latents, cond, steps, flux):
    req,opt = input_specs(info,'TrainLoraNode')
    settings=dict(model=model,latents=latents,positive=cond,batch_size=1,
                  grad_accumulation_steps=1,steps=steps,learning_rate=.0002,rank=4,
                  optimizer='AdamW',loss_function='MSE',seed=42,training_dtype='none' if flux else 'bf16',
                  lora_dtype='bf16',gradient_checkpointing=True,checkpoint_depth=1,
                  offloading=True,existing_lora='[None]',bucket_mode=False,bypass_mode=flux,
                  algorithm='LoRA',quantized_backward=False)
    if flux and not {'bypass_mode','offloading','training_dtype'} <= set(req)|set(opt):
        raise Unsupported('Installed trainer lacks required quantized-model memory settings.')
    result={}
    for key,spec in {**req,**opt}.items():
        if key in settings:
            value=settings[key]
            choices=spec[0]
            if isinstance(choices,list) and value not in choices:
                matching=[v for v in choices if str(v).casefold()==str(value).casefold()]
                if matching: value=matching[0]
                elif key=='existing_lora' and '[None]' in choices: value='[None]'
                else: raise Unsupported(f'Trainer does not accept {key}={value!r}')
            result[key]=value
        elif key in req:
            if len(spec)>1 and isinstance(spec[1],dict) and 'default' in spec[1]:
                result[key]=spec[1]['default']
            else: raise Unsupported(f'New required trainer input {key}')
    return result

def train_graph(info, template, rows, prefix, steps, flux):
    if not rows: raise ValueError('Empty training split')
    if flux:
        graph=copy.deepcopy(template)
        ref=graph['17']
        if ref['class_type']!='ReferenceMultiLatent':
            raise Unsupported('Expected ReferenceMultiLatent in existing workflow')
        model=graph['7']['inputs']['model']
        vae=ref['inputs']['vae']
        clip=graph['4']['inputs']['clip']
        graph['4']['inputs']['text']=EDIT
        base_cond=['4',0]
    else:
        graph={'1':node('CheckpointLoaderSimple',ckpt_name='v1-5-pruned-emaonly.safetensors'),
               '4':node('CLIPTextEncode',clip=['1',1],text=CAPTION)}
        model,vae,clip,base_cond=['1',0],['1',2],['1',1],['4',0]
    counter=1000
    def add(kind,**kw):
        nonlocal counter
        counter+=1
        key=str(counter)
        graph[key]=node(kind,**kw)
        return [key,0]
    latents=cond=None
    for row in rows:
        target=add('LoadImage',image=row['target_small'])
        latent=add('VAEEncode',pixels=target,vae=vae)
        if flux:
            source=add('LoadImage',image=row['photo_small'])
            # Keep reference VAE and model-specific conditioning from the existing graph.
            params=copy.deepcopy(ref['inputs'])
            params={k:v for k,v in params.items() if not k.startswith('images.') and k!='images' and k!='negative'}
            params.update(positive=base_cond,vae=vae,resolution='keep resolution')
            params.pop('resolution.megapixels',None)
            params['images.image0']=source
            condition=add('ReferenceMultiLatent',**params)
        else:
            condition=base_cond
        latents=latent if latents is None else add('LatentBatch',samples1=latents,samples2=latent)
        cond=condition if cond is None else (add('ConditioningCombine',conditioning_1=cond,conditioning_2=condition) if flux else base_cond)
    trained=add('TrainLoraNode',**train_inputs(info,model,latents,cond,steps,flux))
    outputs=info['TrainLoraNode']['output']
    try: weight=[trained[0],outputs.index('LORA_MODEL')]
    except ValueError: raise Unsupported('Trainer has no LoRA output')
    req,opt=input_specs(info,'SaveLoRA')
    kw=dict(lora=weight,prefix=prefix)
    if 'steps' in req or 'steps' in opt: kw['steps']=steps
    end=add('SaveLoRA',**kw)[0]
    return prune(graph,end)

def inference_graph(template,row,prefix,lora,flux):
    if flux:
        graph=copy.deepcopy(template)
        graph['54']['inputs']['image']=row['photo_eval']
        graph['4']['inputs']['text']=EDIT
        graph['17']['inputs']['resolution.megapixels']=.4
        graph['7']['inputs'].update(steps=20,seed=42)
        graph['9']['inputs']['filename_prefix']=prefix
        model=graph['7']['inputs']['model']
        if lora:
            graph['900']=node('LoraLoaderModelOnly',model=model,lora_name=lora,strength_model=1.0)
            graph['7']['inputs']['model']=['900',0]
        return prune(graph,'9')
    graph={'1':node('CheckpointLoaderSimple',ckpt_name='v1-5-pruned-emaonly.safetensors'),
           '2':node('LoadImage',image=row['photo_eval']),
           '3':node('ImageScale',image=['2',0],upscale_method='bicubic',width=512,height=512,crop='disabled'),
           '4':node('CLIPTextEncode',text=CAPTION,clip=['1',1]),
           '5':node('CLIPTextEncode',text=NEG,clip=['1',1]),
           '6':node('VAEEncode',pixels=['3',0],vae=['1',2]),
           '7':node('KSampler',model=['1',0],positive=['4',0],negative=['5',0],latent_image=['6',0],
                    seed=42,steps=25,cfg=7.,sampler_name='euler',scheduler='normal',denoise=.65),
           '8':node('VAEDecode',samples=['7',0],vae=['1',2]),
           '9':node('SaveImage',images=['8',0],filename_prefix=prefix)}
    if lora:
        graph['900']=node('LoraLoaderModelOnly',model=['1',0],lora_name=lora,strength_model=1.)
        graph['7']['inputs']['model']=['900',0]
    return graph

def validate_graph(info,graph):
    for ident,n in graph.items():
        req,opt=input_specs(info,n['class_type'])
        for key in req:
            if key not in n['inputs']:
                raise Unsupported(f'Node {ident} {n["class_type"]} missing {key}')
        for key,value in n['inputs'].items():
            if key in req or key in opt or '.' in key:
                if link(value):
                    if value[0] not in graph: raise Unsupported(f'Broken link {value}')
                    source=info[graph[value[0]]['class_type']]['output']
                    if value[1]>=len(source): raise Unsupported(f'Bad output link {value}')
            else:
                raise Unsupported(f'Node {ident} {n["class_type"]} unknown field {key}')

def get(route,timeout=30):
    r=requests.get(BASE+route,timeout=timeout); r.raise_for_status(); return r.json()

def post(route,payload):
    r=requests.post(BASE+route,json=payload,timeout=30)
    if not r.ok: raise JobFailed(f'{route}: HTTP {r.status_code}: {r.text[:2500]}')
    return r

def start_server():
    try: get('/system_stats',3); return
    except (requests.RequestException,ValueError): pass
    exe=PORTABLE/'python_embeded/python.exe'
    if not exe.is_file(): raise RuntimeError(f'ComfyUI Python missing: {exe}')
    proc=subprocess.Popen([str(exe),'-s','ComfyUI/main.py','--windows-standalone-build'],cwd=PORTABLE,
                           creationflags=getattr(subprocess,'CREATE_NEW_CONSOLE',0))
    print('Starting ComfyUI for training...',flush=True)
    for _ in range(90):
        time.sleep(2)
        try: get('/system_stats',3); return
        except (requests.RequestException,ValueError):
            if proc.poll() is not None: break
    raise RuntimeError('ComfyUI did not start. Check the new ComfyUI console.')

def idle():
    q=get('/queue')
    if q.get('queue_running') or q.get('queue_pending'):
        raise RuntimeError('ComfyUI has existing queued work. Let it complete before training.')

def job(graph,info,folder,label,timeout):
    validate_graph(info,graph)
    (folder/(label+'.json')).write_text(json.dumps(graph,indent=2),encoding='utf8')
    jobid=post('/prompt',{'prompt':graph}).json()['prompt_id']
    print(f'{label}: {jobid}',flush=True)
    start=time.monotonic(); tick=0
    while time.monotonic()-start<timeout:
        result=get('/history/'+jobid).get(jobid)
        if result is not None:
            (folder/(label+'_history.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
            status=result.get('status',{})
            if status.get('status_str')=='success': return result
            raise JobFailed(f'{label}: {status}')
        elapsed=int(time.monotonic()-start)
        if elapsed>=tick:
            print(f'  {elapsed}s elapsed. Training progress is in ComfyUI console.',flush=True)
            tick=elapsed+15
        time.sleep(3)
    raise TimeoutError(f'{label} still running after {timeout}s. No additional jobs queued.')

def verify_adapter(path):
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        if not 1<n<32_000_000: raise JobFailed('Invalid adapter header')
        header=json.loads(f.read(n))
        count=0
        for key,t in header.items():
            if key=='__metadata__': continue
            start,end=t['data_offsets']
            f.seek(8+n+start)
            raw=f.read(end-start)
            if len(raw)!=end-start: raise JobFailed('Incomplete adapter')
            kind=t['dtype']
            if kind=='BF16':
                arr=(np.frombuffer(raw,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
            elif kind in {'F16','F32','F64'}:
                arr=np.frombuffer(raw,dtype={'F16':'<f2','F32':'<f4','F64':'<f8'}[kind])
            else: continue
            if not np.isfinite(arr).all(): raise JobFailed(f'Nonfinite adapter tensor {key}')
            if ('lora' in key.lower() or 'diff' in key.lower()) and not key.endswith('alpha') and np.any(arr!=0):
                count+=1
        if count==0: raise JobFailed('Adapter has no nonzero trained tensors')

def find_adapter(folder,label):
    paths=list(folder.glob(label+'*.safetensors'))
    if len(paths)!=1: raise JobFailed(f'Expected one saved adapter for {label}; found {len(paths)}')
    verify_adapter(paths[0])
    return paths[0]

def save_model(path,run,flux):
    name=f'understudy_{run}_{"flux" if flux else "sd15"}.safetensors'
    dest=COMFY/'models/loras'/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,dest)
    return name

def image_output(result):
    items=result.get('outputs',{}).get('9',{}).get('images',[])
    if not items: raise JobFailed('No generated comparison image')
    item=items[0]
    root=(COMFY/'output').resolve()
    path=(root/item.get('subfolder','')/item['filename']).resolve()
    if not path.is_relative_to(root) or not path.is_file(): raise JobFailed('Missing output image')
    return path

def compare(folder,rows,run,flux,template,lora,info):
    for n,row in enumerate(rows,1):
        paths=[Path(row['photo']),Path(row['target'])]
        for label,adapter in [('before',None),('after',lora)]:
            prefix=f'night_school/semester_one/{run}/test_{n}_{label}'
            graph=inference_graph(template,row,prefix,adapter,flux)
            paths.append(image_output(job(graph,info,folder,f'test_{n}_{label}',900)))
        canvas=Image.new('RGB',(1600,450),'#ffffff'); draw=ImageDraw.Draw(canvas)
        for i,(label,path) in enumerate(zip(['Source photograph','Approved stencil','Before training','After training'],paths)):
            draw.text((i*400+10,8),label,fill='black',font_size=20)
            thumb=ImageOps.contain(open_rgb(path),(390,410))
            canvas.paste(thumb,(i*400+(400-thumb.width)//2,33+(410-thumb.height)//2))
        canvas.save(folder/f'compare_{n:02}.png')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--model',choices=['auto','flux','sd15'],default='auto')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--train-only',action='store_true')
    args=p.parse_args()
    if not 2<=args.steps<=500: p.error('Choose 2 to 500 training steps.')
    enable_heif()
    pairs,issues=discover(ROOT/'datasets/paired')
    run=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder=COMFY/'output/night_school/semester_one'/run
    folder.mkdir(parents=True)
    rel=f'understudy_semester_one/{run}'
    staging=COMFY/'input'/rel
    staging.mkdir(parents=True)
    stage(pairs,staging,rel)
    manifest=dict(pairs=pairs,issues=issues,steps=args.steps)
    (folder/'dataset.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('Results:',folder,flush=True)
    for row in pairs: print(row['pair'],row['split'],Path(row['photo']).name,'->',Path(row['target']).name,flush=True)
    for issue in issues: print('SKIPPED',issue,flush=True)
    if args.prepare_only: return
    train=[r for r in pairs if r['split']=='train']
    # One representative from each distinct held-out photo group.
    held=[]; seen=set()
    for row in pairs:
        if row['split']=='test' and row['photo_hash'] not in seen:
            held.append(row);seen.add(row['photo_hash'])
    start_server(); idle()
    info=get('/object_info',60)
    template={}
    modes=[True,False] if args.model=='auto' else [args.model=='flux']
    errors=[]
    for flux in modes:
        name='FLUX' if flux else 'SD15'
        print(f'\n{name}: two-step training trial',flush=True)
        try:
            if flux:
                from flux_audition import build_workflow
                template=build_workflow()
            else:
                req,_=input_specs(info,'CheckpointLoaderSimple')
                if 'v1-5-pruned-emaonly.safetensors' not in req['ckpt_name'][0]:
                    raise Unsupported('SD 1.5 checkpoint not installed')
            for label,rows,steps in ((name+'_smoke',train[:1],2),(name+'_trained',train,args.steps)):
                prefix=f'night_school/semester_one/{run}/{label}'
                graph=train_graph(info,template,rows,prefix,steps,flux)
                job(graph,info,folder,label,600 if label.endswith('_smoke') else 3600)
                saved=find_adapter(folder,label)
                print('Saved verified adapter:',saved.name,flush=True)
            lora=save_model(saved,run,flux)
        except (TimeoutError,requests.RequestException):
            # Transport errors do not tell us whether the job has stopped.
            raise
        except (Unsupported,JobFailed,OSError,KeyError,ValueError) as exc:
            errors.append(f'{name}: {exc}')
            (folder/'errors.txt').write_text('\n'.join(errors),encoding='utf8')
            print(str(exc)[:2500],flush=True)
            if flux and args.model=='auto':
                print('FLUX could not train. Trying SD 1.5 style training.',flush=True)
                idle()
                try: post('/free',{'unload_models':True,'free_memory':True})
                except Exception as release_error: print('Memory release:',release_error,flush=True)
                time.sleep(3)
                continue
            raise
        manifest.update(trained_model=name,adapter=lora,training_type='paired edit' if flux else 'style-only')
        (folder/'dataset.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        print(f'Actual training complete. Saved {lora}',flush=True)
        if not args.train_only:
            try:
                compare(folder,held[:2],run,flux,template,lora,info)
            except Exception as exc:
                (folder/'evaluation_error.txt').write_text(str(exc),encoding='utf8')
                print('Adapter saved. Comparison failed:',exc,flush=True)
                raise
        print('Finished. Results:',folder,flush=True)
        if sys.platform=='win32': os.startfile(str(folder))
        return
    raise RuntimeError('Neither installed model trained successfully.')

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: sys.exit('Stopped submitting jobs. An active ComfyUI job may still be running.')
    except Exception as exc: sys.exit(f'Semester One stopped: {exc}')
