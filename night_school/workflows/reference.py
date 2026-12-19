from night_school.workflows.stencil import node, build_workflow


def build_reference_workflow(
    image,
    reference,
    lora,
    positive,
    negative,
    style_weight=0.35,
    denoise=0.55
):
    workflow = build_workflow(
        image=image,
        lora=lora,
        positive=positive,
        negative=negative,
        denoise=denoise
    )

    workflow.update({
        "11": node(
            "LoadImage",
            image=reference
        ),
        "12": node(
            "CLIPVisionLoader",
            clip_name="CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
        ),
        "13": node(
            "IPAdapterModelLoader",
            ipadapter_file="ip-adapter-plus_sd15.safetensors"
        ),
        "14": node(
            "IPAdapterAdvanced",
            model=["3", 0],
            ipadapter=["13", 0],
            image=["11", 0],
            clip_vision=["12", 0],
            weight=style_weight,
            weight_type="style transfer",
            combine_embeds="concat",
            start_at=0.0,
            end_at=1.0,
            embeds_scaling="V only"
        )
    })

    workflow["8"]["inputs"]["model"] = ["14", 0]

    workflow["10"]["inputs"]["filename_prefix"] = (
        "night_school/reference"
    )

    return workflow