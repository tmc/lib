//go:build llamaaot && !darwin && !tpu

package main

import (
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/fatbin"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// loadKernels loads a kernel module from aot's precompiled image or, if
// the image is unusable on dev or skip gives a reason not to use it,
// compiles with compile, as the binary does without an image. It returns
// the compiler output when it compiled. It logs which path ran.
func loadKernels(dev *cuda.Device, what string, aot *fatbin.Module, skip string, compile func() (*nvrtc.CompiledModule, error)) (*cuda.Module, *nvrtc.CompiledModule, error) {
	start := time.Now()
	var reason error
	if skip != "" {
		reason = errors.New(skip)
	} else {
		mod, err := aot.LoadImage(dev)
		if err == nil {
			log.Printf("%s kernels: loaded precompiled image in %v (%s)", what, time.Since(start), aot.Compiler)
			return mod, nil, nil
		}
		if !errors.Is(err, fatbin.ErrUnusable) {
			return nil, nil, err
		}
		reason = err
	}
	cm, err := compile()
	if err != nil {
		return nil, nil, err
	}
	mod, err := loadCUDAProgram(dev, cm)
	if err != nil {
		return nil, nil, fmt.Errorf("load module: %w", err)
	}
	log.Printf("%s kernels: compiled with NVRTC in %v (%v)", what, time.Since(start), reason)
	return mod, cm, nil
}

// loadServeKernels loads serve.cu for dev, with or without IKET
// instrumentation.
func loadServeKernels(dev *cuda.Device, disableIKET bool, noSub ...bool) (*cuda.Module, error) {
	what := "serve (IKET)"
	if disableIKET {
		what = "serve"
	}
	skip := ""
	if len(noSub) > 0 && noSub[0] {
		skip = "kernel-level trace needs substages compiled out"
	}
	if servePhysicalLinesEnabled() {
		skip = "LLAMA_INFER_SERVE_PHYSICAL_LINES needs serve.cu compiled without #line"
	}
	if serveSourcePath != "" {
		skip = "compiler.serve_source_path replaces the embedded serve.cu"
	}
	mod, _, err := loadKernels(dev, what, serveImage(disableIKET), skip, func() (*nvrtc.CompiledModule, error) {
		cm, err := compileServeKernels(dev, disableIKET, noSub...)
		if err != nil {
			return nil, fmt.Errorf("compile kernels: %w", err)
		}
		return cm, nil
	})
	return mod, err
}

// loadForwardKernels loads forward.cu for dev. The kernel report reads the
// compiler's PTX and cubin, so with -kernel-report it always compiles.
func loadForwardKernels(dev *cuda.Device) (*cuda.Module, *nvrtc.CompiledModule, error) {
	var skip string
	if *kernelReportPath != "" {
		skip = "-kernel-report needs the compiler output"
	}
	return loadKernels(dev, "forward", forwardAOT, skip, func() (*nvrtc.CompiledModule, error) {
		cm, err := nvrtc.Compile(ForwardKernelsCUDA, forwardKernelOptions(nvrtc.WithDeviceArch(dev))...)
		if err != nil {
			return nil, fmt.Errorf("compile forward kernels: %w", err)
		}
		return cm, nil
	})
}
