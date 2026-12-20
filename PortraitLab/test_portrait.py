import unittest
import tempfile
from PIL import Image
from run import Path, process, sources, load, np, linework, OPTIONS


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root/"00_biggie"/"stencil_00001_.png"
        self.src.parent.mkdir()
        self.im = Image.new("L",(120,120),255)
        self.im.paste(2,(0,84,120,120))
        self.im.paste(66,(35,50,85,96))
        self.im.save(self.src)

    def test_channel(self):
        masks = dict(linework(self.im))
        self.assertTrue(masks["baseline"][94,60])
        self.assertFalse(masks["jaw"][94,60])
        self.assertTrue(masks["jaw"][103,60])

    def test_upper_face_unchanged(self):
        masks = dict(linework(Image.linear_gradient("L")))
        for name in ("jaw","jaw_outer"):
            np.testing.assert_array_equal(masks[name][:140],masks["baseline"][:140])

    def test_flat(self):
        for val in (0,255):
            for _,mask in linework(Image.new("L",(30,60),val)):
                self.assertTrue((mask==(val==0)).all())

    def test_transparent_paper(self):
        Image.new("RGBA",(10,10),(0,0,0,0)).save(self.src)
        self.assertEqual(load(self.src).getextrema(),(255,255))

    def test_newest(self):
        other = self.src.with_name("stencil_00002_.png")
        self.im.save(other)
        self.assertEqual(sources("00_biggie",self.root),[other])
        self.assertEqual(sources("--all",self.root),[other])

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            sources("absent",self.root)

    def test_export(self):
        before = self.src.read_bytes()
        out = self.root/"result"
        report = process(self.src,out)
        self.assertEqual(set(report["changes"]),set(OPTIONS))
        self.assertEqual(before,self.src.read_bytes())
        for name in OPTIONS:
            im = load(out/(name+".png"))
            self.assertEqual(im.size,self.im.size)
            self.assertFalse(sum(im.histogram()[1:-1]))
        self.assertNotIn("@@DATA@@",(out/"index.html").read_text(encoding="utf8"))


if __name__ == "__main__":
    unittest.main()
