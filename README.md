# Conservation Spectral SDK — Vulkan Compute

GPU-accelerated spectral graph analysis using Vulkan Compute shaders.

## What It Does

Computes the graph Laplacian, eigenvectors, Fiedler vector, and conservation-projected weights — all on the GPU via Vulkan Compute. Built for spectral analysis of harmonic/musical graphs, but applicable to any weighted undirected graph.

## Architecture

```
┌─────────────────────────────────────────────┐
│  ConservationSpectral (C++ API)             │
├─────────────────────────────────────────────┤
│  VulkanEngine  │  Pipeline  │  Dispatch     │
├─────────────────────────────────────────────┤
│  GLSL Compute Shaders (.comp → SPIR-V)      │
│  ├─ laplacian.comp    (adjacency → L)       │
│  ├─ power_iteration.comp  (dominant eigvec) │
│  ├─ conservation.comp (weight projection)   │
│  └─ fiedler.comp      (2nd eigenvector)     │
├─────────────────────────────────────────────┤
│  Vulkan Runtime (cross-platform GPU)        │
└─────────────────────────────────────────────┘
```

## Build

```bash
# Install dependencies (Debian/Ubuntu)
sudo apt install libvulkan-dev vulkan-tools shaderc libvulkan-dev

# Build
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)

# Run test: 5-node chord progression
./test_chord
```

## Test Output

The test builds a 5-node chord graph (C, Dm, Em, F, G) weighted by harmonic proximity and runs the full spectral pipeline:

1. **Laplacian** — `L = D - A` computed on GPU
2. **Power Iteration** — dominant eigenvector of L
3. **Fiedler Vector** — 2nd smallest eigenvector via shifted inverse iteration
4. **Conservation Projection** — weights orthogonal to Fiedler, preserving spectral structure

## Shaders

| Shader | Input | Output | Workgroup |
|--------|-------|--------|-----------|
| `laplacian.comp` | Adjacency matrix `A` | Laplacian `L = D - A` | 64 |
| `power_iteration.comp` | Matrix + vector | Normalized matvec | 64 |
| `conservation.comp` | Eigenvector + weights | Projected weights | 64 |
| `fiedler.comp` | Laplacian + vector | Fiedler vector | 64 |

## API

```cpp
#include <conservation_spectral/vulkan_engine.h>

conservation_spectral::ConservationSpectral cs;

// Full pipeline in one call
auto result = cs.analyze(adjacency_matrix, n);
// result.laplacian, result.eigenvectors, result.fiedler_vector, result.weights

// Or individual operations
auto lap = cs.computeLaplacian(adj, n);
auto eig = cs.powerIteration(lap, n);
auto fiedler = cs.computeFiedler(lap, n);
auto weights = cs.conservationProject(fiedler, uniform_weights, n);
```

## Why Vulkan?

Vulkan Compute is the **lowest-level cross-platform GPU API** — works on NVIDIA, AMD, Intel, Apple (MoltenVK), ARM Mali, and Qualcomm Adreno. No vendor lock-in, no driver version requirements beyond Vulkan 1.1.

## License

MIT

Part of the [SuperInstance OpenConstruct](https://github.com/SuperInstance/OpenConstruct) ecosystem.
