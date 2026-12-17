import argparse
import shutil
import time
from pathlib import Path

import torch
from block import (
    IMAGE_SHAPE,
    TEXT_SHAPE,
    AOTKleinTextToImage,
    CompiledKleinTextToImage,
    JITKleinTextToImage,
    KleinTextToImage,
)
from huggingface_hub import snapshot_download
from package_hub import ARTIFACTS, BASE_MODEL, BASE_REVISION

from diffusers import Flux3Transformer2DModel, ModularPipelineBlocks


@torch.no_grad()
def compile_transformer(model, package):
    transformer = Flux3Transformer2DModel.from_pretrained(
        model, subfolder="transformer", dtype=torch.bfloat16, device_map="cuda"
    )
    torch.manual_seed(42)
    with torch.device("cuda"):
        inputs = {
            "hidden_states": torch.randn(IMAGE_SHAPE, dtype=torch.bfloat16),
            "encoder_hidden_states": torch.randn(TEXT_SHAPE, dtype=torch.bfloat16),
            "timestep": torch.tensor([1.0], dtype=torch.bfloat16),
            "target_timestep": torch.tensor([0.9], dtype=torch.bfloat16),
            "img_ids": torch.randn(IMAGE_SHAPE[1], 4),
            "txt_ids": torch.randn(TEXT_SHAPE[1], 4),
            "return_dict": False,
        }
    start = time.perf_counter()
    print("Exporting FLUX.3 Klein")
    exported = torch.export.export(transformer, (), kwargs=inputs, strict=True)
    print(f"Compiling one exported transformer graph with {len(exported.graph.nodes)} nodes")
    torch._inductor.aoti_compile_and_package(exported, package_path=str(package))
    print(f"Export and compilation took {time.perf_counter() - start:.2f} s")
    compiled = torch._inductor.aoti_load_package(str(package))
    actual = compiled(**inputs)[0].float()
    expected = transformer(**inputs)[0].float()
    similarity = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    print(f"Transformer output cosine similarity {similarity.item():.6f}")
    if not similarity.item() > 0.99:
        raise ValueError("Compiled output differs from the eager reference.")


def save_pipeline(blocks, model, directory):
    blocks.save_pretrained(str(directory))
    for name in ("block.py", "gms.json"):
        shutil.copyfile(Path(__file__).with_name(name), directory / name)

    pipeline = blocks.init_pipeline(model)
    if isinstance(blocks, CompiledKleinTextToImage):
        package_dir = str(directory.resolve()) if isinstance(blocks, AOTKleinTextToImage) else model
        saved_blocks = ModularPipelineBlocks.from_pretrained(
            str(directory), trust_remote_code=True, package_dir=package_dir
        )
        config = dict(pipeline.config)
        config.pop("transformer")
        pipeline = type(pipeline)(blocks=saved_blocks, modular_config_dict=config)
    pipeline.save_pretrained(str(directory))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=ARTIFACTS / "fullgraph")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    model = (
        str(args.model_dir.resolve())
        if args.model_dir
        else snapshot_download(
            BASE_MODEL,
            revision=BASE_REVISION,
            allow_patterns=["modular_model_index.json", "text_encoder/*", "transformer/*", "vae/*"],
        )
    )
    save_pipeline(KleinTextToImage(), model, args.output / "eager")
    save_pipeline(JITKleinTextToImage(), model, args.output / "jit")
    aot_dir = args.output / "aot"
    aot_dir.mkdir(parents=True, exist_ok=True)
    compile_transformer(model, aot_dir / "transformer.pt2")
    save_pipeline(AOTKleinTextToImage(), model, aot_dir)
