package obsotlp_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsotlp"
)

func ExampleAttachIKETPCSamples() {
	src := []byte(`extern "C" __global__ void Norm(const float* x, float* y, int n) {
    float ss = 0.0f; MY_IKET_BEGIN(MY_IKET_LOAD)
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    y[threadIdx.x] = ss; MY_IKET_END()
}
`)
	ranges, err := obsotlp.ParseIKETSourceStageLineRanges(src, map[string]uint32{"MY_IKET_LOAD": 1})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("%+v\n", ranges[0])

	spans := []obsotlp.Span{{Name: "norm.load", Attrs: map[string]any{
		"span_kind": obsotlp.SpanKindIKETStage, "kernel_name": "Norm", "stage_name": "norm.load", "iket_depth": 0,
	}}}
	m := obsotlp.IKETSourceMap{File: "norm.cu", Ranges: ranges, StageNames: map[uint32]string{1: "norm.load"}}
	_, err = obsotlp.AttachIKETPCSamples(spans, m, []obsotlp.PCSampleLine{{
		Function: "Norm", File: "norm.cu", Line: 3, Samples: 4,
		Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 3,
			"smsp__pcsamp_warps_issue_stalled_selected":        1,
		},
	}})
	if err != nil {
		fmt.Println(err)
		return
	}
	a := spans[0].Attrs
	fmt.Println(a["pcsamp.total_samples"], a["pcsamp.top_stall_reason"], a["pcsamp.top_stall_pct"], a["pcsamp.top_source_line"])
	// Output:
	// {Function:Norm StageID:1 Depth:0 StartLine:3 EndLine:4}
	// 4 long_scoreboard 75 3
}
