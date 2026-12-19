from night_school.workflows.stencil import node
from night_school.workflows.reference import build_reference_workflow


def build_master_workflow(
    image,
    reference,
    lora,
    positive,
    negative,
    style_weight=0.35,
    control_strength=0.8,
    denoise=0.65
):
    workflow = build_reference_workflow(
        image=image,
        reference=reference,
        lora=lora,
        positive=positive,
        negative=negative,
        style_weight=style_weight,
        denoise=denoise
    )

    workflow.update({
                    "15": node(
                "LineArtPreprocessor",
                image=["4", 0],
                resolution=512,
                coarse="enable"
            ),
        "16": node(
            "ControlNetLoader",
            control_net_name="control_v11p_sd15_lineart_fp16.safetensors"
        ),
        "17": node(
            "ControlNetApplyAdvanced",
            positive=["6", 0],
            negative=["7", 0],
            control_net=["16", 0],
            image=["15", 0],
            strength=control_strength,
            start_percent=0.0,
            end_percent=1.0
        )
    })

    workflow["8"]["inputs"]["positive"] = ["17", 0]
    workflow["8"]["inputs"]["negative"] = ["17", 1]

    workflow["10"]["inputs"]["filename_prefix"] = (
        "night_school/master"
    )

    workflow["18"] = node(
    "SaveImage",
    images=["15", 0],
    filename_prefix="night_school/debug_lineart"
    )
    
    return workflow