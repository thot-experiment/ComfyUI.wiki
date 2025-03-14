# ComfyUI Model Architecture Guide

This is my first pass at an architecture onboarding document for ComfyUI's inference core. Current as of ComfyUI v0.3.26

## Simple Graph Execution Step-by-Step

I find it's helpful to start off with a concrete understanding of the high level control flow when dealing with something as complex as comfy. Let's start off with a simple SD1.5 graph.

![image](https://github.com/user-attachments/assets/92c919d8-c75a-4699-87b2-406f0797777c)

We start off in the [**Load Diffusion Model** `UNETLoader` (nodes.py:888)](https://github.com/comfyanonymous/ComfyUI/blob/9aac21f894a122ddb8d825c57ad61c0db5e630db/nodes.py#L888) node which immediately hands off control to `comfy/sd.py` for the actual model loading, first loading the torch file to get the [`state_dict` (a torch primitive)](https://pytorch.org/tutorials/beginner/saving_loading_models.html#what-is-a-state-dict) in [`load_diffusion_model` (sd.py:1026)](https://github.com/comfyanonymous/ComfyUI/blob/9aac21f894a122ddb8d825c57ad61c0db5e630db/comfy/sd.py#L1026) and then dropping into the confusingly named [`load_diffusion_model_state_dict` (sd.py:964)](https://github.com/comfyanonymous/ComfyUI/blob/9aac21f894a122ddb8d825c57ad61c0db5e630db/comfy/sd.py#L964) (which should perhaps be `load_diffusion_model`<b>`_from_`</b>`state_dict`). This is the codepath that most models will take.

Inside of `load_diffusion_model_state_dict` there's a bit of early model detection code, but either way control goes to [`comfy/model_detection.py`](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/model_detection.py) for actually switching codepaths for the specific model we're dealing with. There are two steps to achieve this, first analyze the `state_dict`  to build a `model_config` dictionary which is sort of a best guess at the "shape" of inference. That dictionary then gets matched against the `unet_config` dicts in the model classes in [`comfy/supported_models.py`](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/supported_models.py) if there's a match we get a model class that has a `get_model` method which will instantiate an actual model implementation from [`comfy/model_base.py`](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/model_base.py)

The classes inside of `supported_models.py` don't actually contain inference code but are a good place to hardcode specific values that might not be found in the heuristics of `comfy/model_detection.py` like overriding the autodetected latent format, or providing a layer key prefix for later model execution code.

Control returns back to `load_diffusion_model_state_dict` in `sd.py` at this point for a bit of housekeeping and finally the model class' `get_model` method is executed, which puts us in [`comfy/model_base.py`](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/model_base.py) the place where the specifics of most models are actually implemented. If you thought the leadup was an indirection hellscape you haven't seen anything yet. (I swear it kinda makes sense once you've worked with it a bit)

Everything inherits from [`BaseModel` (model_base.py:98)](https://github.com/comfyanonymous/ComfyUI/blob/9aac21f894a122ddb8d825c57ad61c0db5e630db/comfy/model_base.py#L98), since the generative image model field builds on itself iteratively most models will have something that's based on a similar enough architecture that implementing the model in comfy will only require you to override a method or two here, for example encoding and formatting extra conditioning in a certain way, or overriding `process_latent_in` if you need to reformat/scale an input latent for a particular model.

At this point we have a `model` that's an instance of one of the classes from `model_base.py`, this objects forms the contents of a purple noodle in base comfy. It contains references to the inference logic for a particular model, though the which is then passed into some sort of sampler, all (most?) of these will end up calling into `sampling.py`. 

The main function for each step when sampling the model is [`sampling_function` (samplers.py:363)](https://github.com/comfyanonymous/ComfyUI/blob/9aac21f894a122ddb8d825c57ad61c0db5e630db/comfy/samplers.py#L363) The control flow there goes to `calc_cond_batch` which calls `apply_model` from `mode_base.py`, this flow is executed repatedly for each denoising step to caclulate the noise amount to be removed from the noisy latent to get the conditioned image. In our case control ends up inside `comfy/ldm/modules/diffusionmodules/openaimodel.py` in the [`UNetModel` (openaimodel.py:375)](https://github.com/comfyanonymous/ComfyUI/blob/9aac21f894a122ddb8d825c57ad61c0db5e630db/comfy/ldm/modules/diffusionmodules/openaimodel.py#L375) class. This is where the true arcane magic happens, this is the comfy equivalent of the `diffusers` library, forked code descended from the original [`CompVis/stable-diffusion`](https://github.com/CompVis/stable-diffusion) repo. 

## Extra things to be aware of:
I have totally ignored the model_patcher and executor code here, this is what enables the cacheing and model modification (such as controlnets and LoRAs) but i have no idea how any of it works and it's all like 4 layers of instantiated classes deep, I expect to dive into that stuff the second time I write this document.

## Core Files

- [**nodes.py**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/model_base.py): where all the basic core comfy nodes live, good place to start putting breakpoints if you want to follow code execution 
- [**comfy_extras/**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy_extras): specialized nodes for specific models/workflows, files must be explicitly loaded in `nodes.py`
- [**model_detection.py**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/model_detection.py): logic to detect model types based on their state dictionaries
- [**supported_models.py**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/supported_models.py): defines model classes for different architectures
- [**model_base.py**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/model_base.py): Contains BaseModel class handling core inference logic
- [**samplers.py**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/samplers.py): Sampling algorithms and utility functions
- [**openaimodel.py**](https://github.com/comfyanonymous/ComfyUI/blob/v0.3.26/comfy/ldm/modules/diffusionmodules/openaimodel.py): Contains the UNet implementation used by many diffusion models
