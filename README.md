# Serving FLUX.3 Klein with Diffusers and AOT compilation

This example serves FLUX.3 Klein as a modular text-to-image pipeline using the `diffusers-cli serve` CLI. It compiles only the denoiser. Compiling it ahead of time (AOT) avoids making the first request wait for compilation.

## Files

| Path | Purpose |
| --- | --- |
| `block.py` | Defines the custom pipeline block and how it loads the denoiser. |
| `build.py` | Builds and saves all three pipeline versions. |
| `benchmark.py` | Times requests and saves the first image from each version. |
| `gms.json` | Defines the inputs and outputs for the server. |
| `package_hub.py` | Prepares the AOT pipeline for the Hugging Face Hub. |

The [Hub repository](https://huggingface.co/sayakpaul/flux3-klein-aot) holds the compiled denoiser, pipeline configuration, and a copy of `block.py` for serving. By default, the scripts write local builds, images, and logs to `../diffusers-aot-artifacts/`.

## Performance

Each request generated one 1024 × 1024 image in 16 steps on an NVIDIA H100. Timing started after the server loaded the model.

| Mode | First request | Median of next five |
| --- | ---: | ---: |
| Eager (no compilation) | 2.735 s | 1.962 s |
| JIT (compiled on first request) | 41.608 s | 1.401 s |
| AOT (compiled in advance) | 2.153 s | 1.399 s |

[View the sample images and timings on the Hub](https://huggingface.co/sayakpaul/flux3-klein-aot/tree/main/results).

## Serve from the Hub

Use a Diffusers installation with `serve` support. Run `hf auth login` with an account that can access the private pipeline and the [base model](https://huggingface.co/black-forest-labs/flux-3-image-klein). The compiled denoiser was tested on an H100 with PyTorch 2.13.0 and CUDA 13.0.

```bash
diffusers-cli serve sayakpaul/flux3-klein-aot \
  --trust-remote-code \
  --dtype bf16
```

To reproduce the benchmark, run `python build.py` followed by `python benchmark.py` from this directory.
