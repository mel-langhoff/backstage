from night_school.clients.outputs import extract_output_paths


def test_extract_single_image(tmp_path):
    outputs = {
        "9": {
            "images": [
                {
                    "filename": "stencil_00001_.png",
                    "subfolder": "night_school/batch/dylan",
                    "type": "output"
                }
            ]
        }
    }

    paths = extract_output_paths(outputs, tmp_path)

    assert paths == [
        tmp_path
        / "night_school/batch/dylan"
        / "stencil_00001_.png"
    ]


def test_extract_multiple_images(tmp_path):
    outputs = {
        "9": {
            "images": [
                {
                    "filename": "first.png",
                    "subfolder": "",
                    "type": "output"
                },
                {
                    "filename": "second.png",
                    "subfolder": "",
                    "type": "output"
                }
            ]
        }
    }

    assert extract_output_paths(outputs, tmp_path) == [
        tmp_path / "first.png",
        tmp_path / "second.png"
    ]


def test_ignore_temporary_images(tmp_path):
    outputs = {
        "9": {
            "images": [
                {
                    "filename": "preview.png",
                    "subfolder": "",
                    "type": "temp"
                }
            ]
        }
    }

    assert extract_output_paths(outputs, tmp_path) == []


def test_empty_outputs(tmp_path):
    assert extract_output_paths({}, tmp_path) == []


def test_ignore_non_image_outputs(tmp_path):
    outputs = {
        "9": {
            "text": ["Example output"]
        }
    }

    assert extract_output_paths(outputs, tmp_path) == []