<h1 align="center">torchvulkan</h1>

<p align="center">
  <i>A Cross-Platform Vulkan Backend for PyTorch</i>
</p>

<p align="center">
  <a href="https://pypi.org/project/torchvulkan/"><img alt="PyPI" src="https://img.shields.io/pypi/v/torchvulkan"></a>
  <a href="https://github.com/zainsharief/torchvulkan/actions/workflows/test_torchvulkan.yml"><img alt="CI" src="https://github.com/zainsharief/torchvulkan/actions/workflows/test_torchvulkan.yml/badge.svg"></a>
  <img alt="PyTorch 2.15" src="https://img.shields.io/badge/PyTorch-2.15-ee4c2c">
  <a href="https://github.com/zainsharief/torchvulkan/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue.svg"></a>
</p>

**torchvulkan** registers a native 'vulkan' device with PyTorch. It lets you train and run models on any Vulkan 1.3 GPU - including AMD, Intel Arc, NVIDIA, and Apple Silicon, without installing CUDA, ROCm, or vendor-specific toolkits. The backend will be presented at [Vulkanised 2027](https://vulkan.org/events/vulkanised-2027): "*torchvulkan: Training PyTorch Models on Any GPU with Vulkan Compute*."

## Quick start

```bash
pip install torchvulkan
```

```python
import torch
import torchvulkan

model = torch.nn.Linear(1024, 10).to("vulkan")
x = torch.randn(64, 1024, device="vulkan")
model(x).sum().backward()
```

The device works like `cuda`: move tensors and modules with `.to("vulkan")`, select GPUs with `"vulkan:1"`, and use `torch.autocast("vulkan")` for mixed precision.

Wheels are available for Python 3.11–3.15 on Linux and Windows (x86_64) and macOS (Apple Silicon), and require PyTorch 2.15. On macOS, a modified version of MoltenVK is bundled.

## Performance

Time for one `float16` training step (forward + backward) on the [example](#examples) models: the MLP at batch 1024, the LLM at GPT-2 small's shape (12 layers, width 768, 1024 tokens, batch 8) and ResNet-50 on 224x224 images (batch 32).

| Device | Backend | MLP (141M params) | LLM (78M params) | ResNet-50 (26M params) |
| --- | --- | ---: | ---: | ---: |
| AMD RX 9070 XT | **vulkan** | **14.1 ms** | **150.5 ms** | **53.9 ms** |
| | ROCm | 9.4 ms | 90.1 ms | 52.7 ms |
| NVIDIA RTX 3060 | **vulkan** | **52.8 ms** | **422 ms** | **137 ms** |
| | CUDA | 35.6 ms | 239 ms | 93.2 ms |
| Apple M3 | **vulkan** | **364 ms** | **2364 ms** | **546 ms** |
| | MPS | 310 ms | 3938 ms | 508 ms |

To reproduce:

```bash
pip install matplotlib
python benchmark/benchmark.py all
```

### Emulated float64

GPUs without native `float64`, such as Apple's, run it emulated in integer arithmetic. Matmul and convolution work in block fixed point, and the linalg factorizations run in blocks on top of that matmul. Times are in ms, before and after these optimizations; the RX 9070 XT has native `float64` to compare with, the M3 Pro only its CPU.

| Operation | RX 9070 XT emulated | RX 9070 XT native | M3 Pro emulated | M3 Pro CPU |
| --- | ---: | ---: | ---: | ---: |
| matmul 1024 | 21.0 → **1.9** | 8.0 | 168 → **18.0** | 5.4 |
| matmul 2048 | 184 → **14.9** | 55.5 | 1241 → **139** | 45.9 |
| conv2d (8x32x56x56, 64 3x3 filters) | 12.7 → **1.2** | 4.9 | 77 → **8.8** | 4.6 |
| Cholesky 256 | 24.3 → **7.0** | 4.4 | 26.2 → **6.8** | |
| LU 256 | 20.7 → **12.6** | 9.0 | 21.8 → **10.8** | |
| triangular solve 256 | 85.7 → **3.0** | 4.4 | 15.2 → **3.2** | |
| QR 256 | 82.9 → **63.4** | 23.3 | **70.7** | |

## Examples


| Example | Model | Data |
| --- | --- | --- |
| [`examples/mlp.py`](examples/mlp.py) | A multi-layer perceptron with GELU and dropout, trained with AdamW. | MNIST |
| [`examples/llm.py`](examples/llm.py) | A small modern decoder-only transformer: RMSNorm, rotary embeddings, grouped-query attention, a SwiGLU MLP and tied embeddings. | Its own source code |
| [`examples/resnet.py`](examples/resnet.py) | A ResNet with residual blocks, batch norm and global average pooling, trained with SGD and a one-cycle schedule. | CIFAR-10 |

## Python API

`torchvulkan` mirrors `torch.cuda` and is also available as `torch.vulkan`:

```python
import torchvulkan

# devices
torchvulkan.is_available()            # -> bool: a usable Vulkan device was found
torchvulkan.device_count()            # -> int: number of Vulkan devices (discrete GPUs first)
torchvulkan.current_device()          # -> int: index of the current device
torchvulkan.set_device(1)             # make "vulkan" mean "vulkan:1"
torchvulkan.get_device_name()         # -> str
torchvulkan.get_device_properties()   # -> name, total_memory, vendor_id, api_version, ...
torchvulkan.synchronize()             # block until queued GPU work has finished

# memory
torchvulkan.memory_allocated()        # bytes held by tensors
torchvulkan.max_memory_allocated()    # peak since the last reset_peak_memory_stats()
torchvulkan.memory_reserved()         # bytes held by the allocator, including its cache
torchvulkan.memory_stats()            # -> dict
torchvulkan.mem_get_info()            # -> (free, total): what can be allocated given the budget
torchvulkan.empty_cache()             # release cached device memory back to the driver

# random numbers (per-device)
torchvulkan.manual_seed(0)            # also: manual_seed_all, seed, seed_all, initial_seed
torchvulkan.get_rng_state()           # also: set_rng_state, get_rng_state_all, set_rng_state_all

torchvulkan.is_bf16_supported()       # -> bool: bfloat16 runs on the GPU
torchvulkan.__version__               # package version
```

## Environment variables

| Variable | Description |
| --- | --- |
| `TORCHVULKAN_STRICT=1` | Error instead of falling back to the CPU |
| `TORCHVULKAN_TUNE_BUDGET_S` | Autotuning time limit per operation in seconds (default `20`, `0` for none) |
| `TORCHVULKAN_TUNE_LOG=1` | Log autotuner decisions |
| `TORCHVULKAN_CACHE_DIR` | Pipeline and tuning cache directory (default `~/.cache/torchvulkan`, `%LOCALAPPDATA%\torchvulkan` on Windows) |
| `TORCHVULKAN_PIPELINE_CACHE=0` | Disable the pipeline cache |
| `TORCHVULKAN_STAGING_CACHE_MB` | Host staging memory for transfers (default `256`) |
| `TORCHVULKAN_SYSTEM_VULKAN=1` | macOS: use the system Vulkan loader instead of the bundled MoltenVK |
| `TORCHVULKAN_AMD_LLPC=0` | Windows, AMD: use the driver's default shader compiler instead of LLPC |
| `TORCHVULKAN_VALIDATION=1` | Enable the Khronos validation layer (`sync` adds synchronization validation) |
| `TORCHVULKAN_PROFILE=1` | Print driver statistics for each compiled pipeline |
| `TORCHVULKAN_EMULATE=1` | Force emulated dtypes, for testing |

## Limitations

- `torch.compile` works with `backend="aot_eager"` but not Inductor
- No `torch.distributed` backend
- `float64` on a device without native support is emulated in integer arithmetic (a warning says so). Basic arithmetic matches native `float64` bit for bit; matmul, convolution and linalg can differ in the last bits. Transcendentals are computed in `float32`

## Building from source

Requires the [Vulkan SDK](https://vulkan.lunarg.com/), [Slang](https://github.com/shader-slang/slang/releases) (`slangc` on `PATH`) and a C++20 compiler.

```bash
git clone --recursive https://github.com/zainsharief/torchvulkan
pip install ./torchvulkan
```

> [!NOTE]
> **Disclaimer:** `torchvulkan` is an independent open-source project and is not affiliated with or endorsed by PyTorch or the Linux Foundation.
