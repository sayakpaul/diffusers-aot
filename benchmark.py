import argparse
import base64
import os
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import requests
from package_hub import ARTIFACTS


def benchmark(root, mode, port):
    url = f"http://127.0.0.1:{port}"
    model = root / mode
    command = [
        "diffusers-cli",
        "serve",
        str(model),
        "--trust-remote-code",
        "--dtype",
        "bf16",
        "--port",
        str(port),
        "--max-wait",
        "15m",
    ]
    body = {
        "model": "flux-3-image-klein",
        "inputs": {
            "prompt": "A bright orange sailboat on a turquoise alpine lake, snowy peaks, late afternoon sunlight, film photograph"
        },
        "parameters": {"steps": 16, "seed": 42},
        "response_format": "b64_json",
        "output_format": "image/png",
    }
    with tempfile.TemporaryDirectory(dir=root.resolve()) as workdir, (root / f"{mode}.log").open("w") as log:
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=f"{workdir}/inductor", TRITON_CACHE_DIR=f"{workdir}/triton")
        print(f"Starting {mode}", flush=True)
        start = time.perf_counter()
        server = subprocess.Popen([*command, "--output-dir", workdir], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while time.perf_counter() - start < 600:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited. See {log.name}")
                try:
                    if requests.get(f"{url}/health", timeout=2).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError(f"Server startup timed out. See {log.name}")
            times = []
            for _ in range(6):
                before = time.perf_counter()
                response = requests.post(
                    f"{url}/v1/generations", json=body, headers={"Prefer": "wait=900"}, timeout=920
                )
                times.append(time.perf_counter() - before)
                if not response.ok or response.json()["status"] != "complete":
                    raise RuntimeError(f"{response.text[:500]} (see {log.name})")
                if len(times) == 1:
                    image = response.json()["outputs"]["image"][0]
                    (root / f"{mode}.png").write_bytes(base64.b64decode(image["base64"]))
            print(
                f"{mode}  first request {times[0]:.3f}s  median of next five {statistics.median(times[1:]):.3f}s",
                flush=True,
            )
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=ARTIFACTS / "fullgraph")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    for mode in ("jit", "eager", "aot"):
        benchmark(args.root, mode, args.port)
