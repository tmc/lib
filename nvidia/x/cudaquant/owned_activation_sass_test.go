// SPDX-License-Identifier: Apache-2.0

package cudaquant

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestOwnedActivationKernelInstructions compiles each activation kernel for
// every owned target and requires the hardware conversions in its PTX, no
// float64 instruction in its SASS, and packed conversions (F2FP) and
// butterfly shuffles where the kernel uses them. Nothing runs; the test
// skips without NVRTC, and skips the SASS half without nvdisasm.
func TestOwnedActivationKernelInstructions(t *testing.T) {
	if err := nvrtc.Load(""); err != nil {
		t.Skipf("NVRTC unavailable: %v", err)
	}
	// compute_121 first appears in NVRTC 12.9.
	if major, minor, err := nvrtc.Version(); err != nil {
		t.Fatal(err)
	} else if major < 12 || major == 12 && minor < 9 {
		t.Skipf("sm_121a requires NVRTC 12.9; NVRTC is %d.%d", major, minor)
	}
	f64 := []string{"DADD", "DMUL", "DFMA", "DSETP", "F2F.F64", "F2F.F32.F64", "MUFU.RCP64H"}
	tests := []struct {
		format ActivationFormat
		target string
		ptx    []string
		sass   []string
	}{
		{ActFormatBF16, "sm_90a", []string{"cvt.rn.bf16x2.f32"}, []string{"F2FP"}},
		{ActFormatBF16, "sm_121a", []string{"cvt.rn.bf16x2.f32"}, []string{"F2FP"}},
		{ActFormatFP8PerToken, "sm_90", []string{"cvt.rn.satfinite.e4m3x2.f32", "shfl.sync.bfly"}, []string{"F2FP", "SHFL.BFLY"}},
		{ActFormatFP8PerToken, "sm_121a", []string{"cvt.rn.satfinite.e4m3x2.f32", "shfl.sync.bfly"}, []string{"F2FP", "SHFL.BFLY"}},
		{ActFormatMXFP8Block32, "sm_90a", []string{"cvt.rn.satfinite.e4m3x2.f32", "shfl.sync.bfly"}, []string{"F2FP", "SHFL.BFLY"}},
		{ActFormatMXFP8Block32, "sm_100a", []string{"cvt.rn.satfinite.e4m3x2.f32", "cvt.rp.satfinite.ue8m0x2.f32"}, []string{"F2FP", "SHFL.BFLY"}},
		{ActFormatMXFP8Block32, "sm_121a", []string{"cvt.rn.satfinite.e4m3x2.f32", "cvt.rp.satfinite.ue8m0x2.f32"}, []string{"F2FP", "SHFL.BFLY"}},
	}
	for _, tt := range tests {
		t.Run(string(tt.format)+"/"+tt.target, func(t *testing.T) {
			var cm *nvrtcx.CompiledModule
			_, err := ownedActivationArtifact(tt.target, tt.format, func(src string, opts ...nvrtcx.Option) (normQuantModule, error) {
				var err error
				cm, err = nvrtcx.Compile(src, append(opts, nvrtcx.WithNoCache())...)
				return cm, err
			})
			if err != nil {
				t.Fatal(err)
			}
			_, entry, _ := OwnedActivationKernelSource(tt.format)
			if ptx := cm.PTX(); ptx != "" {
				for _, inst := range tt.ptx {
					if !strings.Contains(ptx, inst) {
						t.Errorf("PTX lacks %s", inst)
					}
				}
				if strings.Contains(ptx, ".f64") {
					t.Errorf("PTX uses .f64")
				}
			}
			d, err := cudasass.DisassembleCUBIN(cm.CUBIN())
			if err != nil {
				t.Skipf("nvdisasm: %v", err)
			}
			if err := d.AssertOpcodes(entry, tt.sass, f64); err != nil {
				t.Error(err)
			}
		})
	}
}
