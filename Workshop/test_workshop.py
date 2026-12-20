import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import workshop as w


class WorkshopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pic = Image.linear_gradient("L").resize((40,60))
        self.src = self.root/"00_biggie"/"stencil_00001_.png"
        self.src.parent.mkdir()
        self.pic.save(self.src)

    def test_boundaries(self):
        for t in (96,128,160):
            self.assertEqual(w.fixed(Image.frombytes("L",(2,1),bytes([t-1,t])),t).tobytes(),b"\x00\xff")

    def test_otsu(self):
        pic = Image.frombytes("L",(4,1),bytes([15,16,200,220]))
        self.assertEqual(w.fixed(pic,w.otsu(pic)).tobytes(),bytes([0,0,255,255]))

    def test_flat(self):
        for value in (0,255):
            im = Image.new("L",(8,8),value)
            for name, result in w.variants(im):
                self.assertEqual(result.getextrema(),(value,value),name)

    def test_transparency(self):
        Image.new("RGBA",(10,10),(0,0,0,0)).save(self.src)
        self.assertEqual(w.gray(self.src).getextrema(),(255,255))

    def test_variants(self):
        versions = dict(w.variants(self.pic))
        self.assertEqual(len(versions),12)
        for key, image in versions.items():
            self.assertEqual(image.size,self.pic.size)
            if key != "00_original":
                self.assertFalse(sum(image.histogram()[1:-1]))

    def test_center(self):
        im = Image.new("L",(100,100),255)
        im.paste(0,(0,0,10,10))
        self.assertEqual(w.ImageOps.invert(w.center(im)).getbbox(),(4,4,96,96))

    def test_metrics(self):
        ref = Image.frombytes("L",(3,1),bytes([0,255,255]))
        m = w.metrics(Image.frombytes("L",(3,1),bytes([255,0,0])),ref)
        self.assertEqual((m["lost_pixels"],m["added_pixels"]),(1,2))

    def test_latest(self):
        other = self.src.with_name("stencil_00002_.png")
        self.pic.save(other)
        self.assertEqual(w.discover(self.root),[other])

    def test_batch(self):
        original = self.src.read_bytes()
        bad = self.root/"bad.png"
        bad.write_bytes(b"broken")
        with contextlib.redirect_stdout(io.StringIO()), patch.object(w,"BATCH",self.root), patch.object(w,"OUTPUT",self.root/"outputs"), patch.object(w.webbrowser,"open",return_value=True):
            self.assertEqual(w.main(["--biggie"]),0)
            self.assertEqual(w.main([]),0)
            self.assertEqual(w.main([str(bad),str(self.src)]),1)
        pages = list(self.root.glob("outputs/*/index.html"))
        self.assertEqual(len(pages),3)
        for page in pages:
            self.assertEqual(len(list(page.parent.glob("*/*.png"))),12)
            self.assertIn("00_biggie",page.read_text(encoding="utf8"))
        self.assertEqual(self.src.read_bytes(),original)

    def test_formats(self):
        for ext in ("jpg","webp","png"):
            path = self.root/("two words."+ext)
            self.pic.save(path)
            self.assertEqual(w.gray(path).size,self.pic.size)


if __name__ == "__main__":
    unittest.main()
