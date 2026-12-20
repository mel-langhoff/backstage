from pathlib import Path


def extract_output_paths(
    outputs: dict,
    output_dir: Path
) -> list[Path]:

    paths = []

    for node_output in outputs.values():

        for image in node_output.get("images", []):

            if image.get("type") != "output":
                continue

            path = (
                output_dir
                / image.get("subfolder", "")
                / image["filename"]
            )

            paths.append(path)

    return paths