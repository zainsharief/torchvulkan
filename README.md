<h1 align="center">torchvulkan</h1>

<p align="center">
  <i>A Cross-Platform Vulkan Backend for PyTorch</i>
</p>

<p align="center">
  <a href="https://pypi.org/project/torchvulkan/"><img alt="PyPI" src="https://img.shields.io/pypi/v/torchvulkan"></a>
  <a href="https://github.com/zainsharief/torchvulkan/actions/workflows/test_torchvulkan.yml"><img alt="CI" src="https://github.com/zainsharief/torchvulkan/actions/workflows/test_torchvulkan.yml/badge.svg"></a>
  <img alt="PyTorch 2.16" src="https://img.shields.io/badge/PyTorch-2.16-ee4c2c">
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

Wheels are available for Python 3.11–3.15 on Linux and Windows (x86_64) and macOS (Apple Silicon), and require PyTorch 2.16. On macOS, a modified version of MoltenVK is bundled.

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

GPUs without native `float64`, such as Apple's, run it emulated in integer arithmetic. An [earlier emulation](https://github.com/zainsharief/torchvulkan/pull/88) was dropped for being too slow. The current one differs in three ways:

- Matmul and convolution add up runs of 16 products as integers and round once per run, instead of after every operation.
- Division and square root find several bits per step from a `float32` estimate, instead of one.
- Cholesky, LU, QR and triangular solves run in `float64`, on blocks of 32 columns, so that most of the work is matmul.

AMD RX 9070 XT, with emulation forced, against its native `float64` (ms):

| Operation | Earlier | Now | Speedup | Native |
| --- | ---: | ---: | ---: | ---: |
| matmul 1024 | 20.5 | **2.2** | 9.2x | 8.0 |
| matmul 2048 | 153 | **14.1** | 10.8x | 53.7 |
| matrix-vector 1024 | 1.94 | **1.39** | 1.4x | 5.3 |
| conv2d | 8.4 | **1.38** | 6.1x | 5.3 |
| add, 4M values | 0.27 | **0.27** | 1.0x | 0.35 |
| divide, 4M values | 0.37 | **0.24** | 1.6x | 0.25 |
| sqrt, 4M values | 0.66 | **0.21** | 3.1x | 0.23 |
| Cholesky 256 | 4.1* | **6.2** | | 5.0 |
| Cholesky 512 | 17.3* | **12.3** | | 22.3 |
| solve 256 | 77.2* | **16.1** | | 13.6 |
| solve 512 | 189* | **50.4** | | 71.2 |
| triangular solve 256 | 4.1* | **2.9** | | 4.6 |
| triangular solve 512 | 14.2* | **5.7** | | 17.6 |

Apple M3 Pro, which has no native `float64`, against its CPU (ms):

| Operation | Earlier | Now | Speedup | CPU |
| --- | ---: | ---: | ---: | ---: |
| matmul 1024 | 191 | **18.6** | 10.3x | 5.6 |
| matmul 2048 | 1520 | **145** | 10.5x | 46.1 |
| matrix-vector 1024 | 3.6 | **2.1** | 1.7x | 0.03 |
| conv2d | 82.5 | **8.9** | 9.3x | 5.2 |
| add, 4M values | 1.17 | **1.06** | 1.1x | 0.91 |
| divide, 4M values | 3.5 | **1.03** | 3.4x | 0.89 |
| sqrt, 4M values | 4.8 | **1.10** | 4.4x | 0.61 |
| Cholesky 256 | 4.8* | **6.8** | | 0.14 |
| Cholesky 512 | 21.5* | **14.3** | | 0.68 |
| solve 256 | 101* | **16.4** | | 0.23 |
| solve 512 | 244* | **48.5** | | 1.10 |
| triangular solve 256 | 3.4* | **3.1** | | 0.13 |
| triangular solve 512 | 16.2* | **7.6** | | 0.77 |

\* The earlier emulation had no `float64` linalg and computed these in `float32` (relative errors of 1e-7 to 1e-4, now 1e-16 to 1e-13), so there is no speedup to compare.

Matrices are square; `solve` has 8 right-hand sides, and conv2d applies 64 3x3 filters to an 8x32x56x56 input. On Apple Silicon the CPU is still faster, most of all for linalg, so keep heavy `float64` work there.

## Examples

| Example | Model | Data |
| --- | --- | --- |
| [`examples/mlp.py`](examples/mlp.py) | A multi-layer perceptron with GELU and dropout, trained with AdamW. | MNIST |
| [`examples/llm.py`](examples/llm.py) | A small modern decoder-only transformer: RMSNorm, rotary embeddings, grouped-query attention, a SwiGLU MLP and tied embeddings. | Its own source code |
| [`examples/conv.py`](examples/conv.py) | A ResNet with residual blocks, batch norm and global average pooling, trained with SGD and a one-cycle schedule. | CIFAR-10 |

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
- `float64` on a device without native support is emulated in integer arithmetic (a warning says so; see [Emulated float64](#emulated-float64) for speed). Basic arithmetic matches native `float64` bit for bit; matmul, convolution and linalg can differ in the last bits. Transcendentals are computed in `float32`

## Building from source

Requires the [Vulkan SDK](https://vulkan.lunarg.com/), [Slang](https://github.com/shader-slang/slang/releases) (`slangc` on `PATH`) and a C++20 compiler.

```bash
git clone --recursive https://github.com/zainsharief/torchvulkan
pip install ./torchvulkan
```

> [!NOTE]
> **Disclaimer:** `torchvulkan` is an independent open-source project and is not affiliated with or endorsed by PyTorch or the Linux Foundation.
