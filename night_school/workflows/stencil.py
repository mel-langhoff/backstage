def node(class_type, **inputs):
    return {
        "class_type": class_type,
        "inputs": inputs
    }


def build_workflow(
    image,
    lora,
    positive,
    negative,
    strength=0.8,
    denoise=0.55,
    seed=42
):
    return {
        "1": node(
            "CheckpointLoaderSimple",
            ckpt_name="v1-5-pruned-emaonly.safetensors"
        ),
        "2": node(
            "LoadImage",
            image=image
        ),
        "3": node(
            "LoraLoader",
            model=["1", 0],
            clip=["1", 1],
            lora_name=lora,
            strength_model=strength,
            strength_clip=strength
        ),
        "4": node(
            "ImageScale",
            image=["2", 0],
            upscale_method="bicubic",
            width=512,
            height=768,
            crop="center"
        ),
        "5": node(
            "VAEEncode",
            pixels=["4", 0],
            vae=["1", 2]
        ),
        "6": node(
            "CLIPTextEncode",
            text=positive,
            clip=["3", 1]
        ),
        "7": node(
            "CLIPTextEncode",
            text=negative,
            clip=["3", 1]
        ),
        "8": node(
            "KSampler",
            model=["3", 0],
            positive=["6", 0],
            negative=["7", 0],
            latent_image=["5", 0],
            seed=seed,
            steps=25,
            cfg=7.0,
            sampler_name="euler",
            scheduler="normal",
            denoise=denoise
        ),
        "9": node(
            "VAEDecode",
            samples=["8", 0],
            vae=["1", 2]
        ),
        "10": node(
            "SaveImage",
            images=["9", 0],
            filename_prefix="night_school/audition"
        )
    }