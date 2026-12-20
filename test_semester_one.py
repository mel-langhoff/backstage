from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from unittest.mock import patch
from PIL import Image, ImageDraw
import numpy as np
import semester_one as s


def fake_info():
    def info(required, outputs, optional=()):
        return {'input':{'required':{key: ['ANY',{}] for key in required},
                         'optional':{key: ['ANY',{}] for key in optional}},'output':outputs}
    schema={
        'UNETLoader':info(['unet_name','weight_dtype'],['MODEL']),
        'VAELoader':info(['vae_name'],['VAE']),
        'CLIPLoader':info(['clip_name','type'],['CLIP']),
        'CLIPTextEncode':info(['clip','text'],['CONDITIONING']),
        'LoadImage':info(['image'],['IMAGE','MASK']),
        'ReferenceMultiLatent':info(['positive','resolution'],['CONDITIONING','CONDITIONING','LATENT'],['vae','images','negative']),
        'VAEEncode':info(['pixels','vae'],['LATENT']),
        'LatentBatch':info(['samples1','samples2'],['LATENT']),
        'ConditioningCombine':info(['conditioning_1','conditioning_2'],['CONDITIONING']),
        'TrainLoraNode':info(['model','latents','positive','batch_size','grad_accumulation_steps','steps','learning_rate','rank','optimizer','loss_function','seed','training_dtype','lora_dtype','algorithm','gradient_checkpointing','checkpoint_depth','offloading','existing_lora','bucket_mode','bypass_mode','quantized_backward'],['LORA_MODEL','LOSS_MAP','INT']),
        'SaveLoRA':info(['lora','prefix'],[],['steps']),
        'KSampler':info(['model','positive','negative','latent_image','seed','steps','cfg','sampler_name','scheduler','denoise'],['LATENT']),
        'VAEDecode':info(['samples','vae'],['IMAGE']),
        'SaveImage':info(['images','filename_prefix'],[]),
        'ImageScale':info(['image','upscale_method','width','height','crop'],['IMAGE']),
        'CheckpointLoaderSimple':info(['ckpt_name'],['MODEL','CLIP','VAE']),
        'LoraLoaderModelOnly':info(['model','lora_name','strength_model'],['MODEL'])
    }
    return schema


def template():
    n=s.node
    return {'2':n('UNETLoader',unet_name='local',weight_dtype='default'),
            '3':n('CLIPLoader',clip_name='local',type='flux'),
            '4':n('CLIPTextEncode',clip=['3',0],text='old'),
            '54':n('LoadImage',image='old.png'),
            '59':n('VAELoader',vae_name='local'),
            '17':n('ReferenceMultiLatent',positive=['4',0],resolution='resize',vae=['59',0],**{'images.image0':['54',0],'resolution.megapixels':.4}),
            '7':n('KSampler',model=['2',0],positive=['17',0],negative=['17',1],latent_image=['17',2],steps=20,seed=42,cfg=1.,sampler_name='euler',scheduler='normal',denoise=1.),
            '8':n('VAEDecode',samples=['7',0],vae=['59',0]),
            '9':n('SaveImage',images=['8',0],filename_prefix='old')}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.rows=[dict(photo_small=f'p{i}.png',target_small=f't{i}.png',photo_eval=f'e{i}.png') for i in range(3)]
        self.info=fake_info()

    def test_pairs_and_duplicates(self):
        for i in [1,2,3,5,9]:
            folder=self.root/str(i);folder.mkdir()
            # Folder 5 and 9 have the exact same photo.
            color=(i if i!=9 else 5)*20
            Image.new('RGB',(20,20),(color,70,90)).save(folder/s.KNOWN[str(i)])
            im=Image.new('RGB',(20,20),'white');ImageDraw.Draw(im).rectangle((i,5,18,15),fill='purple');im.save(folder/'art.png')
        rows,issues=s.discover(self.root)
        self.assertFalse(issues)
        by={r['pair']:r for r in rows}
        self.assertEqual(by['5']['photo_hash'],by['9']['photo_hash'])
        self.assertEqual(by['5']['split'],by['9']['split'])
        self.assertEqual(by['1']['split'],'test')
        self.assertTrue(any(r['split']=='train' for r in rows))

    def test_reference_graph(self):
        t=template();old=json.dumps(t)
        graph=s.train_graph(self.info,t,self.rows,'x/train',32,True)
        s.validate_graph(self.info,graph)
        refs=[n for n in graph.values() if n['class_type']=='ReferenceMultiLatent']
        self.assertEqual(len(refs),3)
        for ref,row in zip(sorted(refs,key=lambda n:n['inputs']['images.image0'][0]),self.rows):
            self.assertEqual(graph[ref['inputs']['images.image0'][0]]['inputs']['image'],row['photo_small'])
        self.assertEqual(sum(n['class_type']=='VAEEncode' for n in graph.values()),3)
        trainer=next(n['inputs'] for n in graph.values() if n['class_type']=='TrainLoraNode')
        self.assertEqual(trainer['steps'],32)
        self.assertTrue(trainer['bypass_mode'])
        self.assertEqual(json.dumps(t),old)

    def test_style_fallback(self):
        graph=s.train_graph(self.info,{},self.rows,'x',2,False)
        s.validate_graph(self.info,graph)
        self.assertFalse(any(n['class_type']=='ReferenceMultiLatent' for n in graph.values()))
        trainer=next(n['inputs'] for n in graph.values() if n['class_type']=='TrainLoraNode')
        self.assertEqual(trainer['positive'],['4',0])
        self.assertFalse(trainer['bypass_mode'])

    def test_lora_output_index(self):
        self.info['TrainLoraNode']['output']=['MODEL','LORA_MODEL','LOSS_MAP','INT']
        graph=s.train_graph(self.info,template(),self.rows,'x',2,True)
        saved=next(n for n in graph.values() if n['class_type']=='SaveLoRA')
        self.assertEqual(saved['inputs']['lora'][1],1)

    def test_inference(self):
        for flux in (True,False):
            a=s.inference_graph(template(),self.rows[0],'before',None,flux)
            b=s.inference_graph(template(),self.rows[0],'after','trained.safetensors',flux)
            s.validate_graph(self.info,a);s.validate_graph(self.info,b)
            self.assertEqual(a['7']['inputs']['seed'],b['7']['inputs']['seed'])
            self.assertEqual(b['900']['inputs']['lora_name'],'trained.safetensors')
            self.assertNotIn('900',a)

    def test_old_trainer_guard(self):
        del self.info['TrainLoraNode']['input']['required']['bypass_mode']
        with self.assertRaises(s.Unsupported):
            s.train_graph(self.info,template(),self.rows,'x',2,True)

    def test_prepare(self):
        im=Image.new('RGB',(30,60),'white');ImageDraw.Draw(im).rectangle((0,20,30,40),fill='purple')
        result=s.prepare(im,256,True)
        self.assertEqual(result.size,(256,256))
        self.assertEqual(result.getpixel((0,0)),(255,255,255))

    def test_weight_validation(self):
        file=self.root/'lora.safetensors'
        def write(val):
            payload=np.array([val],dtype='<f4').tobytes()
            h=json.dumps({'foo.lora_up.weight':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}}).encode()
            file.write_bytes(len(h).to_bytes(8,'little')+h+payload)
        write(1.);s.verify_adapter(file)
        write(float('nan'))
        with self.assertRaises(s.JobFailed):s.verify_adapter(file)
        write(0.)
        with self.assertRaises(s.JobFailed):s.verify_adapter(file)

if __name__=='__main__': unittest.main()
