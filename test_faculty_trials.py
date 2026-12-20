import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch

from PIL import Image
import faculty_trials as f
import flux_audition


def fixture():
    inputs = {"9":dict(images=["7",0],filename_prefix="old"),
              "7":dict(model=["4",0],input=["17",0],seed=0,steps=1),
              "4":dict(text="old"), "17":{"image":["54",0],"resolution.megapixels":1},
              "54":dict(image="old")}
    return {k:{"inputs":v} for k,v in inputs.items()}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.photo = self.root/"00_biggie.jpg"
        Image.new("RGB",(32,22)).save(self.photo)
        (self.root/"flux_workflow.json").write_text(json.dumps(fixture()))
        for obj,key in [(flux_audition,"ROOT"),(f,"INPUT"),(f,"OUT")]:
            p = patch.object(obj,key,self.root)
            p.start()
            self.addCleanup(p.stop)

    def test_original_builder(self):
        graph = f.build_workflow()
        f.validate(graph)
        plan = f.trials("portrait")[0]
        job = f.configure(graph,self.photo,plan,"test")
        self.assertEqual(job["7"],graph["7"])
        self.assertEqual(job["17"],graph["17"])
        self.assertEqual(job["54"]["inputs"]["image"],"night_school/00_biggie.jpg")
        self.assertEqual(graph["54"]["inputs"]["image"],"audition.jpg")
        self.assertEqual(job["4"]["inputs"]["text"],f.baseline())

    def test_controlled(self):
        plans = f.trials("portrait")
        for variant,key in zip(plans,["prompt",None,"prompt","prompt","seed","steps","mp"],strict=True):
            changed = {k for k in variant if k!="name" and variant[k]!=plans[1][k]}
            self.assertEqual(changed,{key} if key else set())

    def test_missing_link(self):
        graph = fixture()
        del graph["17"]
        with self.assertRaises(ValueError):
            f.validate(graph)

    def test_disconnected(self):
        graph = fixture()
        graph["7"]["inputs"].pop("input")
        with self.assertRaises(ValueError):
            f.validate(graph)

    def test_ambiguous_photo(self):
        (self.root/"00_biggie.webp").touch()
        with self.assertRaises(ValueError):
            f.photos("00_biggie")
        self.assertEqual(f.photos("00_biggie.jpg"),[self.photo])

    def test_gallery_and_history(self):
        image = self.root/"out.png"
        Image.new("L",(30,40)).save(image)
        row = dict(f.trials("animal")[1],photo=str(self.photo))
        reply = Mock(ok=True)
        reply.json.return_value = {"prompt_id":"abc"}
        result = {"status":{"status_str":"success"},"outputs":{"9":{"images":[{"type":"output","filename":"out.png"}]}}}
        history = Mock()
        history.json.side_effect = [{},{"abc":result}]
        with patch.object(f.requests,"post",return_value=reply),patch.object(f.requests,"get",return_value=history),patch.object(f.time,"sleep"):
            path = f.generate({},row,lambda:None)
        self.assertEqual(path,image)
        row.update(output=str(path),seconds=2)
        page = f.gallery(self.root,[row]).read_text(encoding="utf8")
        self.assertIn(image.as_uri(),page)
        self.assertIn("Subject prompt",page)
        self.assertEqual(row["size"],[30,40])

    def test_validation_error(self):
        with patch.object(f.requests,"post",return_value=Mock(ok=False,status_code=400,text="bad photo")):
            with self.assertRaisesRegex(RuntimeError,"bad photo"):
                f.generate({}, {},lambda:None)

    def test_timeout(self):
        reply = Mock(ok=True)
        reply.json.return_value={"prompt_id":"abc"}
        history = Mock()
        history.json.return_value={}
        with patch.object(f.requests,"post",return_value=reply), patch.object(f.requests,"get",return_value=history):
            with self.assertRaises(TimeoutError):
                f.generate({}, {},lambda:None,timeout=0)

    def test_execution_failure(self):
        reply = Mock(ok=True)
        reply.json.return_value={"prompt_id":"abc"}
        history = Mock()
        history.json.return_value={"abc":{"status":{"status_str":"error","messages":[["execution_error",{"node_id":"7","exception_message":"out of memory"}]]}}}
        with patch.object(f.requests,"post",return_value=reply),patch.object(f.requests,"get",return_value=history):
            with self.assertRaisesRegex(RuntimeError,"out of memory"):
                f.generate({}, {},lambda:None)

    def test_full_run(self):
        def fake(graph,row,persist):
            row["job"]="demo"
            persist()
            path = self.root/(graph["9"]["inputs"]["filename_prefix"]+".png")
            path.parent.mkdir(parents=True,exist_ok=True)
            Image.new("L",(20,20)).save(path)
            row["size"]=[20,20]
            return path
        with patch.object(f.sys,"argv",["run","--no-dean"]),patch.object(f,"ensure_server"),patch.object(f,"generate",side_effect=fake),patch.object(f.webbrowser,"open"):
            self.assertEqual(f.main(),0)
        records = json.loads(next(self.root.rglob("trials.json")).read_text(encoding="utf8"))
        self.assertTrue(list(self.root.rglob("compare_001.png")))
        self.assertEqual(len({r["output"] for r in records}),7)


if __name__=="__main__":
    unittest.main()
