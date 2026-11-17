package nvrtc_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestCompiledModuleToArtifact(t *testing.T) {
	schema, err := kernel.NewSchema(
		kernel.Param{Name: "y", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "x", Type: "ptr", IsPointer: true},
		kernel.Param{Name: "a", Type: "f32"},
	)
	if err != nil {
		t.Fatalf("NewSchema: %v", err)
	}

	// 1. PTX artifact adapter
	ptxModule := &nvrtc.CompiledModule{}
	ptxModule.SetJITOptions(kernel.JITOptions{MaxRegisters: 32, OptLevel: 4})

	// Inject PTX output using export or simulate compiled module
	// By testing ToArtifact with output kinds
	testCases := []struct {
		name         string
		output       nvrtc.OutputKind
		expectedKind kernel.Kind
		requiresLink bool
	}{
		{"PTX", nvrtc.OutputPTX, kernel.KindPTX, false},
		{"LTOIR", nvrtc.OutputLTOIR, kernel.KindLTOIR, true},
		{"TileIR", nvrtc.OutputTileIR, kernel.KindTileIR, false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			cm := nvrtc.ExportNewCompiledModule(tc.output, "dummy-data", []byte("raw-bytes-here"))
			cm.SetJITOptions(kernel.JITOptions{MaxRegisters: 64, OptLevel: 3})

			input := schema
			input.Params = append([]kernel.Param(nil), schema.Params...)
			art, err := cm.ToArtifact("test_kernel", input, "sm_121a")
			if err != nil {
				t.Fatalf("ToArtifact failed: %v", err)
			}
			if art.Kind() != tc.expectedKind {
				t.Errorf("art.Kind = %v, want %v", art.Kind(), tc.expectedKind)
			}
			if art.RequiresLink() != tc.requiresLink {
				t.Errorf("art.RequiresLink() = %v, want %v", art.RequiresLink(), tc.requiresLink)
			}
			if art.JITOptions().MaxRegisters != 64 || art.JITOptions().OptLevel != 3 {
				t.Errorf("art.JITOptions() mismatch: %+v", art.JITOptions())
			}
			cm.SetJITOptions(kernel.JITOptions{MaxRegisters: 16, OptLevel: 1})
			input.Params[0].Name = "changed caller schema"
			view := art.Schema()
			view.Params[0].Name = "changed view"
			if art.JITOptions().MaxRegisters != 64 || art.Schema().Params[0].Name != "y" {
				t.Fatal("adapter artifact changed with module or schema view")
			}
		})
	}
}
