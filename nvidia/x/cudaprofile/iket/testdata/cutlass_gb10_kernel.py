import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.runtime.cuda import checkCudaErrors, initialize_cuda_context


@cute.kernel
def gb10_iket_kernel(out_ptr: cute.Pointer):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp_idx = cute.arch.make_warp_uniform(tidx // 32)

    cute.experimental.iket.mark("mark_i32", bidx)
    cute.experimental.iket.mark("mark_f32", 3.5)
    cute.experimental.iket.mark("mark_i64", cutlass.Int64(0x100000000))
    cute.experimental.iket.mark("mark_f64", cutlass.Float64(6.25))

    if warp_idx == 0:
        cute.experimental.iket.range_push("producer_outer", bidx)
        cute.experimental.iket.range_push("producer_inner", 1)
        tok = cute.experimental.iket.range_start("tma_issue", bidx)
        cute.experimental.iket.range_end(tok, bidx)
        cute.experimental.iket.range_pop()
        cute.experimental.iket.range_pop()

    if warp_idx == 1:
        cute.experimental.iket.range_push("consumer_main", bidx)
        iter_tok = cute.experimental.iket.sentinel_token("mma_k_tile")
        for k_tile in cutlass.range(2):
            if k_tile > 0:
                cute.experimental.iket.range_end(iter_tok)
            iter_tok = cute.experimental.iket.range_start("mma_k_tile")
        cute.experimental.iket.range_end(iter_tok)
        cute.experimental.iket.range_pop()

    if tidx == 0:
        out_tensor = cute.make_tensor(out_ptr, (2,))
        out_tensor[bidx] = cutlass.Int32(bidx + 1)


@cute.jit
def run_gb10_iket(out_ptr: cute.Pointer, stream: cuda.CUstream):
    gb10_iket_kernel(out_ptr).launch(
        grid=[2, 1, 1],
        block=[64, 1, 1],
        stream=stream,
    )


def main() -> None:
    initialize_cuda_context(0)
    d_out = checkCudaErrors(cuda.cuMemAlloc(8))
    stream = checkCudaErrors(cuda.cuStreamCreate(0))
    ptr = cute.runtime.make_ptr(
        cutlass.Int32, int(d_out), cute.AddressSpace.gmem, assumed_align=16
    )

    compiled = cute.compile(run_gb10_iket, ptr, stream)

    # 1. Direct stream launch.
    compiled(ptr, stream)
    checkCudaErrors(cuda.cuStreamSynchronize(stream))

    # 2. CUDA Graph capture and launch.
    checkCudaErrors(
        cuda.cuStreamBeginCapture(
            stream, cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_GLOBAL
        )
    )
    compiled(ptr, stream)
    graph = checkCudaErrors(cuda.cuStreamEndCapture(stream))
    graph_exec = checkCudaErrors(cuda.cuGraphInstantiate(graph, 0))
    checkCudaErrors(cuda.cuGraphLaunch(graph_exec, stream))
    checkCudaErrors(cuda.cuStreamSynchronize(stream))

    checkCudaErrors(cuda.cuGraphExecDestroy(graph_exec))
    checkCudaErrors(cuda.cuGraphDestroy(graph))
    checkCudaErrors(cuda.cuStreamDestroy(stream))
    checkCudaErrors(cuda.cuMemFree(d_out))


if __name__ == "__main__":
    main()
