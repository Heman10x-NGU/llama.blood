"""Linux and CUDA checks on Modal. Run from the repo root:

  modal run bench/modal_cuda.py::warm   build the cached base image, no GPU
  modal run bench/modal_cuda.py::cpu    build, seal check, and the no-driver error, no GPU
  modal run bench/modal_cuda.py::gpu    kernel and bridge checks on an L4, billed per second

The base image holds the compilers, Blood, and llama.cpp, so an edit to this repo rebuilds only the last
layer. That layer compiles our binaries on a CPU builder, so the GPU function only runs them.
"""
import subprocess
import time

import modal

CUDA_TAG = "12.6.3-devel-ubuntu24.04"
BLOOD = "0.0.22"
BLOOD_SHA256 = "f2189452575967f00d754e8a9c67dc6a915f9d8e8110b65514dcf52547e20b7b"
LLAMA_TAG = "b13707"
LLAMA_COMMIT = "6db905fd7330a1684474c418282effaf8f418a6a"
MODEL_URL = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf"
MODEL_SHA256 = "fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8"
MODEL = "/models/l32-1b-q4_0.gguf"
TIMEOUT = 600

app = modal.App("llama-blood-cuda")
models = modal.Volume.from_name("llama-blood-models", create_if_missing=True)


def build_llama():
    # An image step of its own, because the default builder has too few cores for 3 GPU targets.
    # The builder and the GPU host can have different CPUs, so no -march=native.
    # The builder has no libcuda.so.1, so the linker must leave the driver's symbols for run time.
    subprocess.run(
        "cmake -S /llama -B /llama/build -DGGML_CUDA=ON '-DCMAKE_CUDA_ARCHITECTURES=80;89;90'"
        " -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release"
        " -DCMAKE_CUDA_FLAGS=-t3 -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined"
        " && cmake --build /llama/build -j 32 --target llama-server llama-batched-bench llama-bench llama-tokenize",
        shell=True, check=True)


base = (
    modal.Image.from_registry(
        f"nvidia/cuda:{CUDA_TAG}",
        # Modal needs Python in the image before it adds its own layers.
        setup_dockerfile_commands=[
            "RUN apt-get update && apt-get install -y --no-install-recommends git clang lld cmake curl xxd"
            " python3 python3-pip binutils ca-certificates && ln -sf /usr/bin/python3 /usr/bin/python"
        ],
    )
    .run_commands(
        "pip install --break-system-packages numpy==2.3.5 gguf==0.19.0",
        f"curl -fsSL -o /tmp/blood.tgz https://github.com/anomalyco/blood/releases/download/v{BLOOD}/blood-{BLOOD}-linux-x86_64.tar.gz"
        f" && echo '{BLOOD_SHA256}  /tmp/blood.tgz' | sha256sum -c -"
        " && mkdir -p /opt/blood && tar -xzf /tmp/blood.tgz -C /opt/blood && rm /tmp/blood.tgz"
        " && ln -s /opt/blood/blood /opt/blood/blood-dev /usr/local/bin/ && blood --version",
    )
    .run_commands(
        f"git clone --depth 1 -b {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /llama"
        f" && test \"$(git -C /llama rev-parse HEAD)\" = {LLAMA_COMMIT}",
    )
    .run_function(build_llama, cpu=32, memory=65536, timeout=TIMEOUT)
)


@app.function(image=base, timeout=TIMEOUT)
def warm():
    subprocess.run(
        "blood --version; nvcc --version | tail -2; clang --version | head -1; ls /llama/build/bin | grep '^llama-'",
        shell=True, check=True)


# Only what a build and the checks need. models/, site/, and old binaries stay here.
src = base
for d in ("src", "gate0", "gate1", "server", "tests", "tools"):
    src = src.add_local_dir(d, f"/src/{d}", copy=True, ignore=["**/__pycache__", "fixtures", "**/kernels_fatbin.h", "**/kernels.fatbin"])
for f in ("workspace.blood", "package.lock"):
    src = src.add_local_file(f, f"/src/{f}", copy=True)
src = src.workdir("/src").run_commands("blood pkg fetch")
built = src.run_commands(
    "bash tools/build_cuda.sh",
    "blood build bcpp.main --release -o blood_cpp",
    "blood build gate1.main --release -o gate1_run",
    "clang -std=gnu23 -O2 -Wall -Wextra -Werror -Isrc tests/cuda_bridge_test.c src/cuda_bridge.c -ldl -o cuda_bridge_test",
)


def run(cmd: str, want_code: int = 0, want_text: str = "") -> None:
    """Runs CMD, prints it with its raw output, and raises when the exit code or the text is wrong."""
    print(f"\n$ {cmd}", flush=True)
    t = time.monotonic()
    p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"{p.stdout.rstrip()}\n[exit {p.returncode}, {time.monotonic() - t:.1f} s]", flush=True)
    if p.returncode != want_code or want_text not in p.stdout:
        raise RuntimeError(f"want exit {want_code} and {want_text!r}: {cmd}")


@app.function(image=src, timeout=TIMEOUT, cpu=8)
def cpu():
    """A clean build without the CUDA kernels, then with them, on a machine without a GPU."""
    run("blood check")
    run("blood build bcpp.main --release -o blood_cpp")
    run("./blood_cpp selfcheck", 1, "no NVIDIA driver found")
    run("grep -c 'built without CUDA kernels' blood_cpp", 0, "1")
    run("bash tools/build_cuda.sh")
    # The build must notice the new header, or a stale binary would have no kernels.
    run("blood build bcpp.main --release -o blood_cpp")
    run("grep -c 'built without CUDA kernels' blood_cpp", 1, "0")
    run("./blood_cpp selfcheck", 1, "no NVIDIA driver found")
    run("blood build llama_blood_server.main --release -o llama-blood-server")
    run("objdump -p blood_cpp | grep NEEDED")
    run("bash tests/check_seal.sh llama-blood-server", 0, "seal ok: 0 network symbols")
    run("cp llama-blood-server /tmp/s && cp blood_cpp /tmp/c && cp /tmp/s blood_cpp && bash tests/check_seal.sh; r=$?; cp /tmp/c blood_cpp; exit $r",
        1, "network symbols in the CLI")
    print("\nmodal cpu: PASS")


@app.function(image=base, timeout=TIMEOUT, volumes={"/models": models})
def fetch():
    run(f"[ -f {MODEL} ] || curl -fsSL --retry 5 -o {MODEL}.part {MODEL_URL} && [ -f {MODEL} ] || mv {MODEL}.part {MODEL}")
    run(f"echo '{MODEL_SHA256}  {MODEL}' | sha256sum -c -")
    models.commit()


@app.function(image=built, timeout=TIMEOUT, gpu="L4", volumes={"/models": models}, scaledown_window=2)
def l4():
    t = time.monotonic()
    run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")
    run("./blood_cpp selfcheck", 0, "shaders ok")
    run("./cuda_bridge_test", 0, "cuda_bridge_test: PASS")
    run("python3 tests/kernel_cases_cuda.py", 0, "9/9 cases")
    run(f"./blood_cpp info {MODEL} | diff - tests/expected/info_1b.txt")
    run("/llama/build/bin/llama-server --list-devices", 0, "CUDA0")
    print(f"\nmodal l4: PASS in {time.monotonic() - t:.1f} s")


@app.local_entrypoint()
def gpu():
    fetch.remote()
    l4.remote()
