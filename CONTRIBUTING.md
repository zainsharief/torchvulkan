# Contributing to torchvulkan

Thanks for helping. torchvulkan is a PyTorch backend that runs on any Vulkan driver, so a change is judged by
what it does on every GPU, not only the one it was written on. This guide covers what fits the project, how to
prepare a pull request, and why one may be closed.

## Before you start

- **Open an issue first** for a new kernel, a new subsystem, a change to the autotuner, or anything over a few
  hundred lines. Agreeing on the approach first saves both of us time. Small fixes don't need an issue.
- **Search the open pull requests and issues.** If someone is already working on it, help there.
- **New contributors: at most two open pull requests at a time.** Get one through review before you open more.
- **Don't send trivial changes** such as typo fixes, reformatting or renames on their own.

## What fits the project

These rules come from pull requests that were closed. Read them before you write code.

- **ATen ops only.** torchvulkan implements PyTorch's own operators. It doesn't add a custom op namespace,
  fused ops for one model, or integrations for other applications. Patches for another project don't belong 
  in this repository. If a model is slow, make the ATen ops it calls fast.
- **Portable across drivers.** Don't pick kernels or algorithms by vendor ID or driver name. Gate on Vulkan
  features and extensions, and where a kernel is faster on some devices only, offer it to the autotuner and let
  it time the choice. A workaround for a driver bug must be correct on every driver, not hidden behind
  `if (vendor)`.
- **The autotuner decides.** Don't hardcode tile sizes, size thresholds or seed configurations measured on one
  GPU. Add the option to the kernel's `TuneSpace` and let the tuner pick.
- **Match PyTorch, not your CPU.** Results follow PyTorch's documented behaviour (dtype promotion, NaN and inf,
  integer overflow, `out=` and in-place semantics). Where PyTorch's result is undefined or platform-dependent,
  choose one portable definition.
- **Never violate the Vulkan specification**, even where your driver tolerates it.
- **Extend what exists.** Add a mode to an existing shader, or a dtype entry to an existing kernel, before
  writing a new kernel. A second kernel for the same op has to beat the existing one on current `main`,
  across devices.
- **No new environment variables** to switch your change on or off. If the choice matters, the tuner should make
  it. The variables listed in the README are for users, not for individual features.

## Pull requests

- **One change per pull request, based on `main`.** Don't stack pull requests on each other or merge other open
  pull requests into yours. If your change needs another one first, say so and wait for that one to land.
- **Keep unrelated changes out**, including CI, toolchain and dependency changes. Send those separately.
- **Small is better.** A pull request over ~800 changed lines, excluding generated files, needs an issue
  agreeing on it first.
- **Title:** `type: what it does`, lower case, in the imperative. `type` is one of `feat`, `fix`, `perf`,
  `refactor`, `test`, `docs`, `ci` or `chore`. For example: `fix: split long attention dispatches to stay under
  GPU watchdogs`. Pull requests are squash-merged and the title becomes the commit message.
- **Description:** short and in your own words. Cover what was wrong or slow, what the change does, how you tested
  it, and on which GPUs. Leave out design narration and measurements of other revisions.
- **Keep it current.** Rebase on `main` when it conflicts. A pull request with no activity for 30 days may be
  closed. It can be reopened.
- **Draft pull requests** are fine while you iterate. Mark it ready when CI passes and you want a review.

## Performance changes

A `perf:` pull request needs numbers a reviewer can trust:

- **Measured against current `main`**, on the same machine, warmed up, with the GPU otherwise idle.
- **Name the device, driver and OS**, for example: RX 6800 XT, Mesa 26.3 RADV, Linux.
- **Show the op-level time and an end-to-end result.** Use `benchmark/benchmark.py` (`mlp`, `llm`, `resnet`) or a
  real model, and say which. An op that gets faster without moving a model's step time is rarely worth the code.
- **Check other device classes.** Report results from a second vendor (AMD, NVIDIA, Intel, Apple) if you can, or
  say that you couldn't. Changes that make other GPUs slower aren't merged.
- **Show the accuracy too:** compare against the CPU or float32 for floating point, and give exact matches for
  integer ops.

Don't commit one-off benchmark scripts. Put the command and the results in the description instead.

## Bug fixes

Give a minimal reproduction: the code, the device and driver, and the wrong output or crash. If the bug only
happens on certain hardware, say which. If CI can't run that hardware, explain how you verified the fix.

## Tests

- **Run the suite before you push:** `tox` (or `pytest tests/`). Run it again with `TORCHVULKAN_EMULATE=1` if you
  touched dtype handling or shaders.
- **Most coverage comes from PyTorch's OpInfo tests** in `tests/test_pytorch_ops.py`, which check every
  registered op against the CPU in every supported dtype, forward and backward. A new op is covered as soon as it
  is registered.
- **Add a test only for what OpInfo can't reach**, such as a layout, a size past a kernel limit, or a regression.
  Put it in an existing test file. Don't add a new test file for every pull request.
- **Use `TORCHVULKAN_STRICT=1`** to make sure your op runs on the GPU and doesn't fall back to the CPU.

### CI

CI builds and tests on Ubuntu and Windows (Mesa lavapipe, a CPU Vulkan driver) and on macOS (Apple GPU through
MoltenVK), across three Python versions. It also runs with every dtype emulated, under the validation layers
with synchronization checks, and under ASan and UBSan. The C++ builds with `-Wall -Wextra -Werror`, and the lines
a change touches must follow `.clang-format` (`git clang-format main` formats them). Every job must pass. CI from
first-time contributors waits for a maintainer to approve it.

lavapipe is strict about what it executes. A kernel that passes on your GPU and fails there usually has a real
bug, such as a barrier that only some subgroups reach, or a load that runs past a buffer in a branch that's never
taken. If a job fails for reasons unrelated to your change (a runner shut down, a timeout), say so in the pull
request and a maintainer will re-run it.

## Code guidelines

Match the code around your change. In particular:

**Host code (C++20, `src/`)**

- Ops live in `src/api/ops/<area>.cpp` as plain functions. No C++ templates or code generation for kernels. Shared
  helpers go in `src/api/ops/helpers.h`.
- Dispatch a kernel by filling its generated `kernels::<Kernel>::Spec` and `kernels::<Kernel>::Push` structs. Leaving
  out a constant the kernel reads doesn't compile.
- Bind tensors through `Bindings` (`io.read(t)`, `io.write(t)`), which tracks what the dispatch reads and writes and
  handles copy-on-write. Never push a raw address.
- Elementwise ops register `Structured<at::native::structured_<op>_out>` and a `DispatchStub` kernel that calls
  `run_elementwise` (see `binary.cpp`). Other structured ops register `StructuredKernel` (see `upsample.cpp`). Both run
  PyTorch's own argument checks, so don't repeat them. An op that isn't structured writes its `out=` with `fill_out`.
- If PyTorch's composite for an op already works on the device, don't register the op.
- Don't chunk an op for time or call `flush()` to break it up: the dispatcher slices long dispatches and submits by
  estimated time. Pass a `DispatchCost` when a kernel does far more work than its tensors' sizes suggest.
- A single workgroup can't be sliced. A kernel that runs a whole algorithm in one takes a range of steps and keeps its
  state in buffers (see `for_each_piece` in `linalg.cpp`).
- Split work for the device's limits with `for_each_range`, and temporaries for its memory with `rows_in_budget`.
- Name tuning params and read them by name (`config["bk"]`). List the kernels that read a param if not all do.
- Don't register a `CompositeImplicitAutograd` op at `PrivateUse1`: it breaks autograd.
- torchvulkan builds against one PyTorch minor version (see `pyproject.toml`). Don't widen the pin.

**Shaders (Slang, `src/shaders/`)**

- `ops/` holds one file per kernel, named `<op>`, `<op>_simd` or `<op>_coop`. Shared code goes in `helpers/`,
  dtype support in `core/` and `dtype/`. `scripts/config.py` only lists kernels and their dtype entries.
- Write a kernel once over `ITorchVulkan`. No preprocessor defines and no per-dtype copies.
- Pass buffers as plain `uint64_t` addresses. Pointer-typed push constants don't compile on every driver.
- Put 8-byte push-constant members before 4-byte ones.
- Op-specific specialization constants start at ID 24. Check that the IDs don't collide with those of the helpers
  your kernel imports.
- Use `dispatch_thread` or `flat_thread` from `core/indexing.slang` instead of `SV_DispatchThreadID`, which MoltenVK
  gets wrong in a sliced dispatch.
- Never let one workgroup depend on another in the same dispatch: they may run in different submissions.
- Every subgroup in a workgroup must reach the same barriers. Don't size `groupshared` arrays with a
  specialization constant.
- Avoid names reserved in Metal Shading Language (for example `thread`): they break pipeline creation on macOS.

**Comments:** explain what a reader couldn't work out from the code (a driver quirk, a numerical trick, an
invariant). Don't narrate the change or repeat the code.

## AI-assisted contributions

You can use AI tools. You are responsible for everything you submit:

- **You must understand the change** and be able to explain any line of it in review. "The model wrote it" isn't
  an answer.
- **Write the description yourself, briefly.** Long generated summaries, tables of unverified numbers and
  measurements from revisions other than the one under review will get the pull request closed.
- **Run the code** on real hardware and report what you measured. Don't report numbers you didn't measure.
- **Say in the description that you used AI tools**, and which parts they wrote.

## Building and testing locally

You need the [Vulkan SDK](https://vulkan.lunarg.com/), [Slang](https://github.com/shader-slang/slang/releases)
(`slangc` on `PATH`) and a C++20 compiler.

```bash
git clone --recursive https://github.com/zainsharief/torchvulkan
cd torchvulkan
pip install .
tox                              # or: pytest tests/
TORCHVULKAN_EMULATE=1 tox        # every dtype emulated
TORCHVULKAN_VALIDATION=sync tox  # Khronos validation and synchronization checks
```

To check correctness without the GPU, install Mesa and point the Vulkan loader at lavapipe with
`VK_DRIVER_FILES=<path to lvp_icd json>`. On macOS this also needs `TORCHVULKAN_SYSTEM_VULKAN=1`, because the
wheel bundles its own MoltenVK.

## How pull requests are reviewed and closed

Pull requests are squash-merged by a maintainer after review and green CI. Maintainers may decline or close a
pull request when:

- it doesn't follow this guide (see *What fits the project*),
- it's tuned for one GPU, one application or one model,
- it duplicates or overlaps work already on `main` or in review,
- the gain doesn't justify the code it adds, or wasn't shown against current `main`,
- it's stacked on other unmerged pull requests, or
- it has had no activity for 30 days.

A closed pull request isn't a judgement on you. Often part of it is welcome on its own: the closing comment will
say which part, and a smaller pull request with just that part is the fastest way in.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
