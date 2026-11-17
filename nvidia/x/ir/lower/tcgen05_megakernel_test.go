package lower

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

func TestTMEMMegakernelPTXPreviewAndHopperLowering(t *testing.T) {
	plan, err := tcgen05.BuildTMEMCrossLayerMegakernel(tcgen05.TMEMCrossLayerSpec{
		Name:            "blackwell_2cta_tmem_mega",
		Target:          "sm_100a",
		NumLayers:       2,
		Tokens:          128,
		HiddenDim:       64,
		IntermediateDim: 64,
		QDim:            64,
		KVDim:           64,
		ClusterSize:     2,
		GateCols:        128,
		UpCols:          128,
		QKVCols:         256,
		WeightFormat:    "nvfp4",
	})
	if err != nil {
		t.Fatalf("BuildTMEMCrossLayerMegakernel: %v", err)
	}

	ptx := plan.PTXPreview()
	for _, want := range []string{
		".target sm_100a",
		".maxclusterrank 2",
		"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32",
		"tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::2X",
		"tcgen05.ld.sync.aligned.32x32b.x4.b32",
		"tcgen05.st.sync.aligned.32x32b.x4.b32",
		"tcgen05.dealloc.cta_group::2.sync.aligned.b32",
		"tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned",
		"SwiGLU",
		"RMSNorm",
	} {
		if !strings.Contains(ptx, want) {
			t.Errorf("PTXPreview missing %q\n%s", want, ptx)
		}
	}

	mega, err := LowerUMMAPipelineToMegakernel(plan)
	if err != nil {
		t.Fatalf("LowerUMMAPipelineToMegakernel: %v", err)
	}
	if len(mega.Stages) != 6 {
		t.Fatalf("len(mega.Stages) = %d, want 6", len(mega.Stages))
	}
	cudaSrc, err := mega.CUDA()
	if err != nil {
		t.Fatalf("mega.CUDA(): %v", err)
	}
	if !strings.Contains(cudaSrc, "blackwell_2cta_tmem_mega(") {
		t.Errorf("lowered Hopper Megakernel CUDA missing kernel entry point:\n%s", cudaSrc)
	}
}
