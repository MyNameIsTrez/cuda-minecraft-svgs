# CUDA/HIP thread indexing, in Minecraft terms

SVGs that explain `int tid = blockIdx.x * blockDim.x + threadIdx.x;` and the GPU
execution model to people who already know Minecraft's 16x16x16 subchunks.

| CUDA / HIP | Minecraft |
|---|---|
| grid (`gridDim`) | world, or the queue of chunk tasks |
| block (`blockIdx`, `blockDim`) | subchunk (16x16x16) |
| thread (`threadIdx`) | block |
| MC chunk (16x16x256) | a group of 16 CUDA blocks, not one block |
| `blockIdx.x * blockDim.x` | world X of the subchunk's first block |
| `threadIdx.x` | block offset inside the subchunk |
| SM (NVIDIA) / CU (AMD CDNA), WGP (AMD RDNA) | a worker thread in the chunk pool |
| block scheduler | the pool's dispatcher |
| occupancy | several chunk tasks resident on one worker |
| warp (NVIDIA) / wavefront or wave (AMD) | 32 consecutive threads of a block (two 16-block strips); 32 lanes on NVIDIA and AMD RDNA wave32, 64 on AMD CDNA |
| lane ID | position in the warp, `linear % 32` |
| lockstep | one `/fill` applied to a strip |
| divergence | both branches run, other lanes masked |
| shuffle (`__shfl_sync`) | a block reads a neighbouring strip's block directly |
| coalescing | the warp's 32 accesses landing in as few 128-byte memory lines as possible, in any order |
| `__shared__` + `__syncthreads()` | scratchpad and barrier inside one subchunk |
| no order between blocks | chunk load order near the player |
| kernel launch boundary | worldgen stage boundary (ChunkStatus) |

## Figures

All dark mode. The isometric ones use a translucent subchunk so inner structure shows through.

### 1. World and subchunk

Grid, block, warp and thread as world, subchunk, two strips and block, in one translucent subchunk with lane IDs
on the strips; per-axis formulas, `linear`/`warp`/`lane`.

![World, subchunk, warp and thread](01-world-and-subchunk.svg)

### 2. The 1D index

The 1D calculation on a row of 4 subchunks (tid = 3 * 16 + 5 = 53, the thread from figure 1). Flat on purpose:
a 64-block row in 3D would slope off the page.

![The 1D index](02-index-1d.svg)

### 3. SM scheduler

Grid queue of cubes, block scheduler, SMs, occupancy, shared memory, registers.

![The SM scheduler](03-sm-scheduler.svg)

### 4. Warp behaviour

Lockstep and lane shuffle in the translucent subchunk, then divergence and coalescing as strips.

![Warp behaviour](04-warp-behaviour.svg)

### 5. Order and sync

`__syncthreads()` and `__shared__` in a translucent block, no ordering between blocks, launches as stages.

![Order and sync](05-order-and-sync.svg)

Where the analogy bends: Minecraft's 16 is fixed, `blockDim` is your choice, and an SM keeps many warps in
flight, unlike a CPU worker thread. Also, a real block is limited to 1024 threads on current GPUs, so a
16x16x16 block (4096 threads) is not launchable: the figures keep 16x16x16 because it is the subchunk.

## Regenerating

`python3 gen.py` rewrites all five SVGs (Python 3, standard library only).

## Textures

A texture always means "this is a block in the world" (terrain, the creeper, the lanes' blocks in the divergence row).
Abstract things get flat palette colours instead: green for warps and lanes (gray when stalled), blue for blocks
and their shared memory, orange for threads and their registers, slate for the global-memory strips in figure 4,
and a translucent plane for the `__syncthreads()` barrier.

Block and creeper textures in `textures/` come from Minecraft 1.12.2 (© Mojang). The grass top is
tinted with the plains biome colour (`#91bd59`).

## License

The code (`gen.py`), the README and the generated figures' layout are under the MIT license, see `LICENSE`.
The Minecraft textures in `textures/` are © Mojang and are not covered by it.

## Further reading

Race condition vs. data race (used in figure 5): https://blog.regehr.org/archives/490
