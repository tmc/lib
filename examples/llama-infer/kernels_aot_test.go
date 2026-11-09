//go:build llamaaot && !tpu

package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprecompiled"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestAOTMatchesCompileOptions checks that each precompiled image is built
// with the options of the NVRTC path it replaces. An option added to one
// and not the other would make the code that runs depend on whether the
// binary has an image.
func TestAOTMatchesCompileOptions(t *testing.T) {
	arch := nvrtcx.WithPhysicalArch(8, 9)
	tests := []struct {
		name   string
		aot    *cudaprecompiled.Module
		source string
		opts   []nvrtcx.Option
	}{
		{"serve", serveImage(true), "serve.cu", serveKernelOptions(arch, true)},
		{"serve IKET", serveImage(false), "serve.cu", serveKernelOptions(arch, false)},
		{"forward", forwardAOT, "forward.cu", forwardKernelOptions(arch)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			flags, err := nvrtcx.CompileFlags(tt.opts...)
			if err != nil {
				t.Fatal(err)
			}
			var defines []string
			for _, f := range flags {
				switch {
				case strings.HasPrefix(f, "-D"):
					defines = append(defines, f)
				case f == "--gpu-architecture=sm_89", f == "--generate-line-info":
					// cudaprecompile sets the target per image and
					// nvrtcx adds line info to both.
				default:
					t.Errorf("NVRTC path has flag %q, which the image build lacks", f)
				}
			}
			if !slices.Equal(defines, tt.aot.Options) {
				t.Errorf("NVRTC path defines %q, image built with %q; rerun go generate", defines, tt.aot.Options)
			}
			if !slices.Equal(tt.aot.Sources, []string{tt.source}) || len(tt.aot.Headers) != 0 || len(tt.aot.Include) != 0 {
				t.Errorf("image built from %q, headers %q, include %q; want %s alone", tt.aot.Sources, tt.aot.Headers, tt.aot.Include, tt.source)
			}
			if !tt.aot.Exact {
				t.Error("image is not Exact, so it could run code a compile for the device would not produce")
			}
		})
	}
}
