import os
import random
import sys
from typing import Sequence, Mapping, Any, Union
import torch


def get_value_at_index(obj: Union[Sequence, Mapping], index: int) -> Any:
    """Returns the value at the given index of a sequence or mapping.

    If the object is a sequence (like list or string), returns the value at the given index.
    If the object is a mapping (like a dictionary), returns the value at the index-th key.

    Some return a dictionary, in these cases, we look for the "results" key

    Args:
        obj (Union[Sequence, Mapping]): The object to retrieve the value from.
        index (int): The index of the value to retrieve.

    Returns:
        Any: The value at the given index.

    Raises:
        IndexError: If the index is out of bounds for the object and the object is not a mapping.
    """
    try:
        return obj[index]
    except KeyError:
        return obj["result"][index]


def find_path(name: str, path: str = None) -> str:
    """
    Recursively looks at parent folders starting from the given path until it finds the given name.
    Returns the path as a Path object if found, or None otherwise.
    """
    # If no path is given, use the current working directory
    if path is None:
        path = os.getcwd()

    # Check if the current directory contains the name
    if name in os.listdir(path):
        path_name = os.path.join(path, name)
        print(f"{name} found: {path_name}")
        return path_name

    # Get the parent directory
    parent_directory = os.path.dirname(path)

    # If the parent directory is the same as the current directory, we've reached the root and stop the search
    if parent_directory == path:
        return None

    # Recursively call the function with the parent directory
    return find_path(name, parent_directory)


def add_comfyui_directory_to_sys_path() -> None:
    """
    Add 'ComfyUI' to the sys.path
    """
    comfyui_path = find_path("ComfyUI")
    if comfyui_path is not None and os.path.isdir(comfyui_path):
        sys.path.append(comfyui_path)
        print(f"'{comfyui_path}' added to sys.path")


def add_extra_model_paths() -> None:
    """
    Parse the optional extra_model_paths.yaml file and add the parsed paths to the sys.path.
    """
    try:
        from main import load_extra_path_config
    except ImportError:
        print(
            "Could not import load_extra_path_config from main.py. Looking in utils.extra_config instead."
        )
        from utils.extra_config import load_extra_path_config

    extra_model_paths = find_path("extra_model_paths.yaml")

    if extra_model_paths is not None:
        load_extra_path_config(extra_model_paths)
    else:
        print("Could not find the extra_model_paths config file.")


add_comfyui_directory_to_sys_path()
add_extra_model_paths()


def import_custom_nodes() -> None:
    """Find all custom nodes in the custom_nodes folder and add those node objects to NODE_CLASS_MAPPINGS

    This function sets up a new asyncio event loop, initializes the PromptServer,
    creates a PromptQueue, and initializes the custom nodes.
    """
    import asyncio
    import execution
    from nodes import init_extra_nodes

    sys.path.insert(0, find_path("ComfyUI"))
    import server

    # Creating a new event loop and setting it as the default loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # Creating an instance of PromptServer with the loop
    server_instance = server.PromptServer(loop)
    execution.PromptQueue(server_instance)

    # Initializing custom nodes
    asyncio.run(init_extra_nodes())


from nodes import (
    NODE_CLASS_MAPPINGS,
    CLIPTextEncode,
    LoraLoader,
    ControlNetApplyAdvanced,
    ControlNetLoader,
    ImageBatch,
    LoadImage,
    KSampler,
    VAEDecode,
    VAELoader,
    CLIPLoader,
    UNETLoader,
)


def main():
    import_custom_nodes()
    with torch.inference_mode():
        unetloader = UNETLoader()
        unetloader_37 = unetloader.load_unet(
            unet_name="wan2.1_vace_1.3B_fp16.safetensors", weight_dtype="default"
        )

        cliploader = CLIPLoader()
        cliploader_184 = cliploader.load_clip(
            clip_name="umt5_xxl_fp16.safetensors", type="wan", device="default"
        )

        loraloader = LoraLoader()
        loraloader_178 = loraloader.load_lora(
            lora_name="Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors",
            strength_model=0.30000000000000004,
            strength_clip=1,
            model=get_value_at_index(unetloader_37, 0),
            clip=get_value_at_index(cliploader_184, 0),
        )

        cliptextencode = CLIPTextEncode()
        cliptextencode_6 = cliptextencode.encode(
            text="cute pink baby pig, small farm piglet, cartoon style illustration, bright and cheerful atmosphere, vivid green grass field, wooden barn in background, sunny day with blue sky and soft clouds, smooth animation transition, consistent character design, same proportions, same facial expression style, soft lighting, clean lineart, vibrant colors, lively motion, pig running forward, dynamic pose, legs stretched in mid-run, happy expression\n",
            clip=get_value_at_index(loraloader_178, 1),
        )

        cliptextencode_7 = cliptextencode.encode(
            text="no deformed limbs, no extra legs, no mutated face, no missing ears, no color shift, no motion blur, no low quality, no grayscale, no realistic style, no inconsistent proportions, no background change, no different weather, no different animal, no text, no watermark, no wrong perspective, no random objects, no hand-drawn sketch look, no blurriness, no camera shake\n",
            clip=get_value_at_index(loraloader_178, 1),
        )

        vaeloader = VAELoader()
        vaeloader_39 = vaeloader.load_vae(vae_name="wan_2.1_vae.safetensors")

        primitiveint = NODE_CLASS_MAPPINGS["PrimitiveInt"]()
        primitiveint_131 = primitiveint.EXECUTE_NORMALIZED(value=17)

        solidmask = NODE_CLASS_MAPPINGS["SolidMask"]()
        solidmask_146 = solidmask.EXECUTE_NORMALIZED(value=1, width=448, height=448)

        solidmask_152 = solidmask.EXECUTE_NORMALIZED(value=0, width=448, height=448)

        primitiveint_171 = primitiveint.EXECUTE_NORMALIZED(value=15)

        primitivestring = NODE_CLASS_MAPPINGS["PrimitiveString"]()
        primitivestring_190 = primitivestring.EXECUTE_NORMALIZED(
            value="flux1-dev-Q4_K_S.gguf"
        )

        primitivestring_191 = primitivestring.EXECUTE_NORMALIZED(value="flux")

        cliptextencode_192 = cliptextencode.encode(
            text="colored illustration of a small pink pig running happily on green grass in a farm scene, behind the pig there is a simple wooden house or barn and a wooden fence, the sky in the background is bright blue with soft white clouds, the background strictly follows the original sketch structure and only colors are added without new elements, all buildings, fences, and clouds exactly match the original composition, clean black outlines preserved, all linework exactly unchanged, smooth even color fill, natural soft shading, bright balanced colors, fresh anime style, static high-quality illustration",
            clip=get_value_at_index(primitivestring_191, 0),
        )

        cliptextencode_193 = cliptextencode.encode(
            text="line redrawing, outline color change, painterly, watercolor, rough strokes, sketchy texture, dynamic motion blur, exaggerated running, added scenery, added structures, new buildings, new fences, extra clouds, extra animals, people, trees, plants, vehicles, decorations, shadows, reflections, gradient noise, glowing, overexposed light, soft focus, grain, blur, texture overlay, distortion, added patterns, uneven coloring, wrong colors, incorrect background composition,\nchanged background layout, altered perspective, inconsistent lighting direction, inconsistent sky or grass color, pig body shape change, facial feature change, size or position shift between frames, roof shape change, roof brightness variation, barn or fence position shift, background misalignment, perspective shift, outline disappearance or addition, building duplication, extra houses, new barns, added buildings, added walls, added roofs, wrong structure placement, incorrect architectural elements, unwanted house or hut, added objects in left area of frame",
            clip=get_value_at_index(primitivestring_191, 0),
        )

        vaeloader_198 = vaeloader.load_vae(vae_name="ae.safetensors")

        controlnetloader = ControlNetLoader()
        controlnetloader_199 = controlnetloader.load_controlnet(
            control_net_name="flux-canny-controlnet-v3.safetensors"
        )

        primitivestring_202 = primitivestring.EXECUTE_NORMALIZED(value="1:1")

        loadimage = LoadImage()
        loadimage_203 = loadimage.load_image(
            image="f617c64d-da50-47ca-8094-6c271dcd2b7e.png"
        )

        primitivestring_207 = primitivestring.EXECUTE_NORMALIZED(
            value="flux1-dev-Q4_K_S.gguf"
        )

        primitivestring_208 = primitivestring.EXECUTE_NORMALIZED(value="flux")

        cliptextencode_209 = cliptextencode.encode(
            text="colored illustration of a small pink pig running happily on green grass in a farm scene, behind the pig there is a simple wooden house or barn and a wooden fence, the sky in the background is bright blue with soft white clouds, the background strictly follows the original sketch structure and only colors are added without new elements, all buildings, fences, and clouds exactly match the original composition, clean black outlines preserved, all linework exactly unchanged, smooth even color fill, natural soft shading, bright balanced colors, fresh anime style, static high-quality illustration ",
            clip=get_value_at_index(primitivestring_208, 0),
        )

        cliptextencode_210 = cliptextencode.encode(
            text="line redrawing, outline color change, painterly, watercolor, rough strokes, sketchy texture, dynamic motion blur, exaggerated running, added scenery, added structures, new buildings, new fences, extra clouds, extra animals, people, trees, plants, vehicles, decorations, shadows, reflections, gradient noise, glowing, overexposed light, soft focus, grain, blur, texture overlay, distortion, added patterns, uneven coloring, wrong colors, incorrect background composition,\nchanged background layout, altered perspective, inconsistent lighting direction, inconsistent sky or grass color, pig body shape change, facial feature change, size or position shift between frames, roof shape change, roof brightness variation, barn or fence position shift, background misalignment, perspective shift, outline disappearance or addition, building duplication, extra houses, new barns, added buildings, added walls, added roofs, wrong structure placement, incorrect architectural elements, unwanted house or hut, added objects in left area of frame",
            clip=get_value_at_index(primitivestring_208, 0),
        )

        vaeloader_215 = vaeloader.load_vae(vae_name="ae.safetensors")

        controlnetloader_216 = controlnetloader.load_controlnet(
            control_net_name="flux-canny-controlnet-v3.safetensors"
        )

        primitivestring_219 = primitivestring.EXECUTE_NORMALIZED(value="1:1")

        loadimage_220 = loadimage.load_image(
            image="413f7cd4-e29d-4fd1-a5ad-11c9c8e54901.png"
        )

        modelsamplingsd3 = NODE_CLASS_MAPPINGS["ModelSamplingSD3"]()
        fluxguidance = NODE_CLASS_MAPPINGS["FluxGuidance"]()
        controlnetapplyadvanced = ControlNetApplyAdvanced()
        emptysd3latentimage = NODE_CLASS_MAPPINGS["EmptySD3LatentImage"]()
        ksampler = KSampler()
        vaedecode = VAEDecode()
        masktoimage = NODE_CLASS_MAPPINGS["MaskToImage"]()
        repeatimagebatch = NODE_CLASS_MAPPINGS["RepeatImageBatch"]()
        imagebatch = ImageBatch()
        imagetomask = NODE_CLASS_MAPPINGS["ImageToMask"]()
        wanvacetovideo = NODE_CLASS_MAPPINGS["WanVaceToVideo"]()
        trimvideolatent = NODE_CLASS_MAPPINGS["TrimVideoLatent"]()
        createvideo = NODE_CLASS_MAPPINGS["CreateVideo"]()
        savevideo = NODE_CLASS_MAPPINGS["SaveVideo"]()

        for q in range(10):
            modelsamplingsd3_48 = modelsamplingsd3.patch(
                shift=8, model=get_value_at_index(loraloader_178, 0)
            )

            fluxguidance_194 = fluxguidance.EXECUTE_NORMALIZED(
                guidance=3, conditioning=get_value_at_index(cliptextencode_192, 0)
            )

            primitiveint_204 = primitiveint.EXECUTE_NORMALIZED(
                value=1024, image=get_value_at_index(loadimage_203, 0)
            )

            controlnetapplyadvanced_195 = controlnetapplyadvanced.apply_controlnet(
                strength=0.95,
                start_percent=0,
                end_percent=1,
                positive=get_value_at_index(fluxguidance_194, 0),
                negative=get_value_at_index(cliptextencode_193, 0),
                control_net=get_value_at_index(controlnetloader_199, 0),
                image=get_value_at_index(primitiveint_204, 0),
                vae=get_value_at_index(vaeloader_198, 0),
            )

            emptysd3latentimage_200 = emptysd3latentimage.EXECUTE_NORMALIZED(
                width=get_value_at_index(primitivestring_202, 0),
                height=get_value_at_index(primitivestring_202, 1),
                batch_size=1,
            )

            ksampler_196 = ksampler.sample(
                seed=random.randint(1, 2**64),
                steps=20,
                cfg=5,
                sampler_name="dpmpp_2m",
                scheduler="sgm_uniform",
                denoise=0.8,
                model=get_value_at_index(primitivestring_190, 0),
                positive=get_value_at_index(controlnetapplyadvanced_195, 0),
                negative=get_value_at_index(controlnetapplyadvanced_195, 1),
                latent_image=get_value_at_index(emptysd3latentimage_200, 0),
            )

            vaedecode_197 = vaedecode.decode(
                samples=get_value_at_index(ksampler_196, 0),
                vae=get_value_at_index(vaeloader_198, 0),
            )

            masktoimage_148 = masktoimage.EXECUTE_NORMALIZED(
                mask=get_value_at_index(solidmask_146, 0)
            )

            repeatimagebatch_149 = repeatimagebatch.EXECUTE_NORMALIZED(
                amount=get_value_at_index(primitiveint_171, 0),
                image=get_value_at_index(masktoimage_148, 0),
            )

            imagebatch_150 = imagebatch.batch(
                image1=["226", 0], image2=get_value_at_index(repeatimagebatch_149, 0)
            )

            fluxguidance_211 = fluxguidance.EXECUTE_NORMALIZED(
                guidance=3, conditioning=get_value_at_index(cliptextencode_209, 0)
            )

            primitiveint_221 = primitiveint.EXECUTE_NORMALIZED(
                value=1024, image=get_value_at_index(loadimage_220, 0)
            )

            controlnetapplyadvanced_212 = controlnetapplyadvanced.apply_controlnet(
                strength=0.95,
                start_percent=0,
                end_percent=1,
                positive=get_value_at_index(fluxguidance_211, 0),
                negative=get_value_at_index(cliptextencode_210, 0),
                control_net=get_value_at_index(controlnetloader_216, 0),
                image=get_value_at_index(primitiveint_221, 0),
                vae=get_value_at_index(vaeloader_215, 0),
            )

            emptysd3latentimage_217 = emptysd3latentimage.EXECUTE_NORMALIZED(
                width=get_value_at_index(primitivestring_219, 0),
                height=get_value_at_index(primitivestring_219, 1),
                batch_size=1,
            )

            ksampler_213 = ksampler.sample(
                seed=random.randint(1, 2**64),
                steps=20,
                cfg=5,
                sampler_name="dpmpp_2m",
                scheduler="sgm_uniform",
                denoise=0.8,
                model=get_value_at_index(primitivestring_207, 0),
                positive=get_value_at_index(controlnetapplyadvanced_212, 0),
                negative=get_value_at_index(controlnetapplyadvanced_212, 1),
                latent_image=get_value_at_index(emptysd3latentimage_217, 0),
            )

            vaedecode_214 = vaedecode.decode(
                samples=get_value_at_index(ksampler_213, 0),
                vae=get_value_at_index(vaeloader_215, 0),
            )

            imagebatch_145 = imagebatch.batch(
                image1=get_value_at_index(imagebatch_150, 0), image2=["227", 0]
            )

            masktoimage_154 = masktoimage.EXECUTE_NORMALIZED(
                mask=get_value_at_index(solidmask_152, 0)
            )

            imagebatch_153 = imagebatch.batch(
                image1=get_value_at_index(masktoimage_154, 0),
                image2=get_value_at_index(repeatimagebatch_149, 0),
            )

            imagebatch_155 = imagebatch.batch(
                image1=get_value_at_index(imagebatch_153, 0),
                image2=get_value_at_index(masktoimage_154, 0),
            )

            imagetomask_156 = imagetomask.EXECUTE_NORMALIZED(
                channel="red", image=get_value_at_index(imagebatch_155, 0)
            )

            wanvacetovideo_49 = wanvacetovideo.EXECUTE_NORMALIZED(
                width=448,
                height=448,
                length=get_value_at_index(primitiveint_131, 0),
                batch_size=1,
                strength=0.8,
                positive=get_value_at_index(cliptextencode_6, 0),
                negative=get_value_at_index(cliptextencode_7, 0),
                vae=get_value_at_index(vaeloader_39, 0),
                control_video=get_value_at_index(imagebatch_145, 0),
                control_masks=get_value_at_index(imagetomask_156, 0),
            )

            ksampler_3 = ksampler.sample(
                seed=random.randint(1, 2**64),
                steps=4,
                cfg=1,
                sampler_name="uni_pc",
                scheduler="simple",
                denoise=0.9,
                model=get_value_at_index(modelsamplingsd3_48, 0),
                positive=get_value_at_index(wanvacetovideo_49, 0),
                negative=get_value_at_index(wanvacetovideo_49, 1),
                latent_image=get_value_at_index(wanvacetovideo_49, 2),
            )

            trimvideolatent_58 = trimvideolatent.EXECUTE_NORMALIZED(
                trim_amount=get_value_at_index(wanvacetovideo_49, 3),
                samples=get_value_at_index(ksampler_3, 0),
            )

            vaedecode_8 = vaedecode.decode(
                samples=get_value_at_index(trimvideolatent_58, 0),
                vae=get_value_at_index(vaeloader_39, 0),
            )

            createvideo_68 = createvideo.EXECUTE_NORMALIZED(
                fps=8, images=get_value_at_index(vaedecode_8, 0)
            )

            savevideo_69 = savevideo.EXECUTE_NORMALIZED(
                filename_prefix="video/ComfyUI",
                format="auto",
                codec="auto",
                video=get_value_at_index(createvideo_68, 0),
            )

            primitivestring_201 = primitivestring.EXECUTE_NORMALIZED(
                value="704 x 704", anything=get_value_at_index(primitivestring_202, 2)
            )

            primitivestring_218 = primitivestring.EXECUTE_NORMALIZED(
                value="704 x 704", anything=get_value_at_index(primitivestring_219, 2)
            )


if __name__ == "__main__":
    main()
