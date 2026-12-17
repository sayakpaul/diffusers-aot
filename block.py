from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download

from diffusers import Flux3Transformer2DModel
from diffusers.modular_pipelines import ComponentSpec, SequentialPipelineBlocks
from diffusers.modular_pipelines.flux3.decoders import Flux3DecodeStep
from diffusers.modular_pipelines.flux3.encoders import Flux3DistilledTextEncoderStep
from diffusers.modular_pipelines.flux3.modular_blocks_flux3_distilled import Flux3DistilledCoreDenoiseStep


IMAGE_SHAPE = (1, 4096, 128)
TEXT_SHAPE = (1, 80, 20480)


class KleinTextToImage(SequentialPipelineBlocks):
    model_name = "flux3-distilled"
    block_names = ["text_encoder", "denoise", "decode"]
    block_classes = [Flux3DistilledTextEncoderStep, Flux3DistilledCoreDenoiseStep, Flux3DecodeStep]

    @property
    def inputs(self):
        inputs = super().inputs
        for param in inputs:
            if param.name == "max_sequence_length":
                param.default = TEXT_SHAPE[1]
        return inputs


class CompiledTransformer:
    dtype = torch.bfloat16
    config = SimpleNamespace(in_channels=IMAGE_SHAPE[-1])

    def __init__(self, model):
        self.model = model

    def forward(self, hidden_states, encoder_hidden_states, timestep, target_timestep, img_ids, txt_ids, return_dict):
        if hidden_states.shape != IMAGE_SHAPE or encoder_hidden_states.shape != TEXT_SHAPE:
            raise ValueError("Expected a single 1024x1024 image and an 80-token text window.")
        return self.model(
            hidden_states=hidden_states.contiguous(),
            encoder_hidden_states=encoder_hidden_states.contiguous(),
            timestep=timestep,
            target_timestep=target_timestep,
            img_ids=img_ids.contiguous(),
            txt_ids=txt_ids.contiguous(),
            return_dict=return_dict,
        )

    __call__ = forward


class JITTransformer(CompiledTransformer):
    @classmethod
    def from_pretrained(cls, directory, device_map="cuda", **kwargs):
        transformer = Flux3Transformer2DModel.from_pretrained(
            directory, subfolder="transformer", dtype=cls.dtype, device_map=device_map
        )
        return cls(torch.compile(transformer, backend="inductor", fullgraph=True, dynamic=False))


class AOTTransformer(CompiledTransformer):
    @classmethod
    def from_pretrained(cls, directory, device_map="cuda", **kwargs):
        device = torch.device(device_map)
        if device.type != "cuda":
            raise ValueError("The compiled FLUX.3 Klein denoiser requires CUDA.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if Path(directory).is_dir():
            package = Path(directory) / "transformer.pt2"
        else:
            hub_args = ("cache_dir", "force_download", "local_files_only", "revision", "subfolder", "token")
            package = hf_hub_download(
                repo_id=directory,
                filename="transformer.pt2",
                **{key: kwargs[key] for key in hub_args if kwargs.get(key) is not None},
            )
        model = torch._inductor.aoti_load_package(str(package), device_index=index)
        torch.cuda.synchronize(index)
        return cls(model)


class CompiledKleinTextToImage(KleinTextToImage):
    def __init__(self, package_dir=None):
        super().__init__()
        self.package_dir = package_dir

    @property
    def expected_components(self):
        components = [spec for spec in super().expected_components if spec.name != "transformer"]
        components.append(
            ComponentSpec("transformer", self.transformer_cls, pretrained_model_name_or_path=self.package_dir)
        )
        return components


class JITKleinTextToImage(CompiledKleinTextToImage):
    transformer_cls = JITTransformer


class AOTKleinTextToImage(CompiledKleinTextToImage):
    transformer_cls = AOTTransformer
