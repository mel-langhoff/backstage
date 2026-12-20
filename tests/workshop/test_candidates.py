import numpy as np

from PIL import Image

from night_school.workshop.candidates import (
    RefinementCandidate,
    CandidateGenerator
)


def test_candidate_has_name():
    image = Image.new("L", (10, 10))

    candidate = RefinementCandidate(
        name="example",
        image=image
    )

    assert candidate.name == "example"


def test_generates_seven_candidates():
    image = Image.new("L", (100, 100))

    generator = CandidateGenerator()

    candidates = generator.generate(image)

    assert len(candidates) == 7


def test_candidate_names_are_unique():
    image = Image.new("L", (100, 100))

    candidates = CandidateGenerator().generate(image)

    names = [candidate.name for candidate in candidates]

    assert len(names) == len(set(names))


def test_candidates_are_binary():
    image = Image.fromarray(
        np.arange(256, dtype=np.uint8).reshape(16, 16)
    )

    candidates = CandidateGenerator().generate(image)

    for candidate in candidates:
        pixels = np.array(candidate.image)

        assert set(pixels.ravel()) <= {0, 255}


def test_preserves_dimensions():
    image = Image.new("RGB", (100, 200))

    candidates = CandidateGenerator().generate(image)

    for candidate in candidates:
        assert candidate.image.size == image.size


def test_preserves_original():
    image = Image.new("RGB", (100, 100), "purple")

    before = image.tobytes()

    CandidateGenerator().generate(image)

    assert image.tobytes() == before


def test_includes_all_strategies():
    image = Image.new("L", (100, 100))

    candidates = CandidateGenerator().generate(image)

    names = {candidate.name for candidate in candidates}

    assert names == {
        "fixed_96",
        "fixed_128",
        "fixed_160",
        "otsu",
        "adaptive_fine",
        "adaptive_balanced",
        "adaptive_broad"
    }