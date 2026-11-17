package main

import "github.com/tmc/lib/nvidia/x/compile/nvrtc"

// The serve and forward kernels can be precompiled into the binary, which
// removes the NVRTC compile from startup. On a CUDA host with NVRTC,
// nvJitLink and nvFatbin:
//
//	go generate -run precompile
//	go build -tags llamaaot
//
// go generate writes each image (*_aot.bin) and the file that embeds it
// with its digests (*_aot_image.go). Neither is committed. A build
// without the llamaaot tag compiles with NVRTC at startup exactly as it
// always did: the bindings (serve_aot.go, serve_iket_aot.go,
// forward_aot.go) and the AOT loader build only with the tag, and
// kernels_noaot_cuda.go compiles. With the tag, a kernel module loads from its
// image only if the image was built from the embedded source and holds
// machine code for exactly the device's target; otherwise it compiles,
// and the log says which path ran and why.
//
// The images hold machine code for sm_89 (L4), sm_90a (H100), sm_100a
// (B200), sm_103a (B300), sm_120a (RTX PRO 6000) and sm_121a (GB10), and
// no PTX, which an exact image never uses. A host whose NVRTC lacks a target can run the command
// with a shorter -arch; devices it omits then compile at startup. That
// rewrites the committed binding, which records -arch, so don't commit it.
// cudabin precompile -check reports whether the files are current, and
// -check -noimage, which needs no CUDA, whether the bindings are.
// cudabin precompile -noimage rewrites only the committed bindings
// (serve_aot.go, serve_iket_aot.go, forward_aot.go) and needs no CUDA.
//
// The options must match the NVRTC path's, which
// TestAOTMatchesCompileOptions checks (go test -tags llamaaot).

//go:generate go run -C ../../nvidia/x/cmd ./cudabin precompile -dir ../../../examples/llama-infer -var serveAOT -o serve_aot.go -tag llamaaot -tagbinding -exact -arch sm_89,sm_90a,sm_100a,sm_103a,sm_120a,sm_121a -D CUDAPROFILE_DISABLE=1 serve.cu
//go:generate go run -C ../../nvidia/x/cmd ./cudabin precompile -dir ../../../examples/llama-infer -var serveIKETAOT -o serve_iket_aot.go -tag llamaaot -tagbinding -exact -arch sm_89,sm_90a,sm_100a,sm_103a,sm_120a,sm_121a -D LLAMA_SERVE_IKET=1 serve.cu
//go:generate go run -C ../../nvidia/x/cmd ./cudabin precompile -dir ../../../examples/llama-infer -var forwardAOT -o forward_aot.go -tag llamaaot -tagbinding -exact -arch sm_89,sm_90a,sm_100a,sm_103a,sm_120a,sm_121a forward.cu

// forwardKernelOptions returns the NVRTC options for forward.cu, with arch
// selecting the target.
func forwardKernelOptions(arch nvrtc.Option) []nvrtc.Option {
	return []nvrtc.Option{
		nvrtc.WithName("llama_forward.cu"),
		arch,
	}
}
