import json

from PIL import Image

from night_school.dean.evaluator import StencilEvaluator
from night_school.dean.policy import QualityPolicy
from night_school.dean.inspector import StencilInspector


def test_inspector_creates_report(tmp_path):
    stencil_path = tmp_path / "stencil.png"

    image = Image.new("L", (100, 100), 255)
    image.paste(0, (20, 20, 80, 80))
    image.save(stencil_path)

    inspector = StencilInspector(
        evaluator=StencilEvaluator(),
        policy=QualityPolicy()
    )

    inspector.inspect(stencil_path)

    assert stencil_path.with_suffix(".json").exists()


def test_inspector_returns_warnings(tmp_path):
    stencil_path = tmp_path / "blank.png"

    Image.new("L", (100, 100), 255).save(stencil_path)

    inspector = StencilInspector(
        evaluator=StencilEvaluator(),
        policy=QualityPolicy()
    )

    warnings = inspector.inspect(stencil_path)

    assert "BLANK_IMAGE" in warnings


def test_inspector_records_original(tmp_path):
    stencil_path = tmp_path / "stencil.png"
    original_path = tmp_path / "original.jpg"

    Image.new("L", (100, 100), 255).save(stencil_path)
    Image.new("RGB", (100, 100)).save(original_path)

    inspector = StencilInspector(
        evaluator=StencilEvaluator(),
        policy=QualityPolicy()
    )

    inspector.inspect(stencil_path, original_path)

    data = json.loads(
        stencil_path.with_suffix(".json").read_text()
    )

    assert data["original"] == "original.jpg"
    assert data["stencil"] == "stencil.png"


def test_inspector_preserves_stencil(tmp_path):
    stencil_path = tmp_path / "stencil.png"

    Image.new("L", (100, 100), 255).save(stencil_path)

    before = stencil_path.read_bytes()

    inspector = StencilInspector(
        evaluator=StencilEvaluator(),
        policy=QualityPolicy()
    )

    inspector.inspect(stencil_path)

    assert stencil_path.read_bytes() == before