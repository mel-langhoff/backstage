import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from art_department import build,prepare,gallery
class Tests(unittest.TestCase):
    def test_workflow(self):
        base={str(i):{'inputs':{}} for i in (54,17,4,7,9)}
        w=build(base,'a','b','c')
        self.assertEqual(w['17']['inputs']['images.image1'],['60',0]); self.assertEqual(w['60']['inputs']['image'],'b'); self.assertEqual(w['7']['inputs']['steps'],20); self.assertEqual(base['17']['inputs'],{})
    def test_reference(self):
        with TemporaryDirectory() as d:
            a=Path(d)/'a.png'; b=Path(d)/'b.png'; Image.new('RGB',(2,2),(110,10,110)).save(a); prepare(a,b,True)
            with Image.open(b) as im: self.assertEqual(im.getpixel((0,0)),(0,0,0))
    def test_gallery(self):
        with TemporaryDirectory() as d:
            a=Path(d)/'a.png'; b=Path(d)/'b.png'; Image.new('RGB',(2,2),'white').save(a); gallery([a,a,a],b); self.assertTrue(b.exists())
if __name__=='__main__': unittest.main()
