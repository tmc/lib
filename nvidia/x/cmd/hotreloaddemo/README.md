# hotreloaddemo

Edit a CUDA kernel and watch it validate, recompile with NVRTC, patch into a live CUDA graph, pass or fail a CPU parity check, and get benchmarked. A self-contained web instrument page updates over Server-Sent Events.

1. Build: `CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build` (CUDA is loaded at run time).
2. Run on a GPU host: `./hotreloaddemo -dir kernels -http 127.0.0.1:8090`.
3. Open `http://127.0.0.1:8090/` (or forward the loopback port over SSH). Stream raw events with `curl -N http://127.0.0.1:8090/events`.
4. Edit `kernels/saxpy.cu`, or copy in one of `edits/*.cu`: a vectorized variant, a wrong result, and a syntax error.
5. Each generation is patched in with `cuGraphExecKernelNodeSetParams`, with automatic recapture when grid/block/shared-mem/signature changes or `-recapture` is set. A failed parity check reverts to the last good kernel, and a compile error keeps it serving.
