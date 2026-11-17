//go:build linux && !tpu

package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// TestServePDLPTXCoherentLoads compiles serve.cu with NVRTC and checks the
// PTX of each servePDLKernels entry: the PDL build waits and issues no
// ld.global.nc, a load the compiler need not order against
// griddepcontrol.wait and whose cache is not coherent with the predecessor's
// stores. The default build, the control, must issue ld.global.nc in some
// listed kernel, or the check could not see one. It needs libnvrtc, not a GPU.
func TestServePDLPTXCoherentLoads(t *testing.T) {
	cudatest.RequireNVRTC(t)
	archs := []nvrtc.Option{nvrtc.WithPhysicalArch(9, 0)}
	if _, err := cudatest.CompileSource(`extern "C" __global__ void probe() {}`, 12, 1); err == nil {
		archs = append(archs, nvrtc.WithPhysicalArch(12, 1, "a"))
	}
	for _, arch := range archs {
		flags, err := nvrtc.CompileFlags(arch)
		if err != nil {
			t.Fatal(err)
		}
		t.Run(strings.Join(flags, " "), func(t *testing.T) {
			compile := func(opts []nvrtc.Option) map[string]string {
				cm, err := nvrtc.Compile(serveCompileSource(), append(opts, nvrtc.WithNoCache())...)
				if err != nil {
					t.Fatal(err)
				}
				return servePTXEntries(cm.PTX())
			}
			pdl := compile(servePDLKernelOptions(arch))
			base := compile(serveKernelOptions(arch, true))
			for _, err := range servePDLPTXErrors(pdl, servePDLKernels) {
				t.Error(err)
			}
			nc := 0
			for _, name := range servePDLKernels {
				nc += strings.Count(base[name], "ld.global.nc")
			}
			if nc == 0 {
				t.Error("default build: no ld.global.nc in any listed kernel, so the check cannot see one")
			}
			t.Logf("default build: %d ld.global.nc in the listed kernels", nc)
		})
	}
}
