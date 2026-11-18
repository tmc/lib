# NVIDIA examples

Run a demo from its directory with `GOWORK=off go run .`. The raw-library
demos are intentionally small and each owns only the lifecycle and resources
needed for its package.

| Package | Demo |
| --- | --- |
| CUDA Driver | `simple-addition` |
| cuBLAS | `cublas-sgemm` |
| NVLink shared memory | `nvlshm-capabilities`, `tcpboot-roundtrip` |
| MoonEP host layer | `moonep-layout` |

The single-package demos for the CUDA Driver, NVRTC, cuRAND, cuBLASLt, cuFFT,
CUPTI, cuSOLVER, cuSPARSE, cuTENSOR, NVML, NCCL, cuDNN, cuFile and Fabric
Manager are the `Example` functions in those packages under
`github.com/tmc/lib/nvidia`.

`features` probes the CUDA Driver, NVRTC, NVML, cuBLAS, cuBLASLt, cuDNN, cuFFT,
CUPTI, cuRAND, cuSOLVER, cuSPARSE, Fabric Manager, NCCL, `x/nvlshm`,
`x/nvlshm/tcpboot`, and `x/moonep` in one process and reports unavailable host
services explicitly. The compositions are `jit-vector-add` (CUDA context,
NVRTC, typed memory, and typed launch) and `gemm-allreduce` (cuBLAS followed by
NCCL without an intermediate host copy).

The higher-level `x` packages have focused workflows too:

| Package | Demo |
| --- | --- |
| `x/cudaattn` | `cuda-attention-compile` |
| `x/host/elf` and `x/isa/sass` | `vet-triton-cubin` |
| `x/cudakv` | `cuda-kv-cache` |
| `x/cudasafetensors` | `cuda-safetensors` |
| `x/cudasample` | `cuda-token-sampling` |
| `x/cudatensor` and `x/cudair` | `cuda-tensor-dsl` |
| `x/cudatrace` and `x/perfetto` | `cuda-trace` |
| `x/cudaattn`, `x/cudakv`, `x/cudasample`, and `x/egraph` | `llama-infer` |
| `x/nvrtcx`, `x/safetensors`, and `cublas` | `laya-infer` |
| `x/egraph` and `x/nvrtcx` | `qwen-egraph-infer` (fused layer kernels only; not inference) |

`cuda-trace` writes inspectable `.pftrace` artifacts beneath `~/tmp`; open
them with <https://ui.perfetto.dev>.
