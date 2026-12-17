import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub.utils import validate_repo_id


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT.parent / "diffusers-aot-artifacts"
BASE_MODEL = "black-forest-labs/flux-3-image-klein"
BASE_REVISION = "3b767ff9b5261d71645e2ec49d87d298d955238d"


def package_hub(repo_id, source, base_revision, output_dir=ARTIFACTS / "hub"):
    validate_repo_id(repo_id)
    if "/" not in repo_id:
        raise ValueError("Use a model ID in the form namespace/repo.")
    output = output_dir / repo_id
    output.mkdir(parents=True, exist_ok=True)
    index = json.loads((source / "modular_model_index.json").read_text())
    for name in ("text_encoder", "tokenizer", "vae"):
        spec = index[name][2]
        spec.update(pretrained_model_name_or_path=BASE_MODEL, revision=base_revision)
        index[name] = [*spec["type_hint"], spec]
    transformer = index["transformer"][2]
    transformer.update(pretrained_model_name_or_path=repo_id, type_hint=["diffusers", "AutoModel"])
    index["transformer"] = [*transformer["type_hint"], transformer]
    config = {"_class_name": "AOTTransformer", "auto_map": {"AutoModel": "block.AOTTransformer"}}
    manifest = json.loads((source / "gms.json").read_text())
    manifest["id"] = repo_id
    for name, data in (("config.json", config), ("modular_model_index.json", index), ("gms.json", manifest)):
        (output / name).write_text(json.dumps(data, indent=2) + "\n")
    shutil.copyfile(ROOT / "block.py", output / "block.py")
    shutil.copyfile(source / "modular_config.json", output / "modular_config.json")
    shutil.copy2(source / "transformer.pt2", output / "transformer.pt2")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    parser.add_argument("--source", type=Path, default=ARTIFACTS / "fullgraph" / "aot")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS / "hub")
    parser.add_argument("--base-revision", default=BASE_REVISION)
    args = parser.parse_args()
    print(package_hub(args.repo_id, args.source, args.base_revision, args.output_dir))
