//go:build !darwin && !tpu

package qwen35

import "testing"

func TestCooperativePrefillSelection(t *testing.T) {
	const path = "cooperative.cubin"
	for _, test := range []struct {
		name                                      string
		sm                                        int
		denseFP8, moe, invariant, replay, enabled bool
	}{
		{"dense GB10", 121, true, false, false, false, true},
		{"other architecture", 120, true, false, false, false, false},
		{"routed", 121, true, true, false, false, false},
		{"NVFP4", 121, false, false, false, false, false},
		{"invariant", 121, true, false, true, false, false},
		{"exact replay", 121, true, false, false, true, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			opts := EngineOptions{PrefillFP8CooperativeCubin: path, BatchInvariant: test.invariant, ExactReplay: test.replay}
			got := selectTilePrefill(opts, test.denseFP8, test.moe, test.sm)
			wantPath := ""
			if test.enabled {
				wantPath = path
			}
			if got.PrefillFP8CooperativeCubin != wantPath ||
				got.PrefillTileFP8Wide != test.enabled || got.PrefillFP8MMA != test.enabled {
				t.Fatalf("selectTilePrefill = %+v, want cooperative cubin %q", got, wantPath)
			}
		})
	}
}

func TestCooperativePrefillShapeAndArtifact(t *testing.T) {
	valid := GPUWeight{Rows: 17408, Cols: 5120, ScaleCols: 40, Format: QuantFP8Block}
	if !cooperativeWeight(&valid, cooperativeGateShape) {
		t.Fatal("qualified shape was rejected")
	}
	for _, bad := range []GPUWeight{
		{Rows: 1024, Cols: 5120, ScaleCols: 40, Format: QuantFP8Block},
		{Rows: 5120, Cols: 17408, ScaleCols: 136, Format: QuantFP8Block},
		{Rows: 17408, Cols: 5120, ScaleCols: 39, Format: QuantFP8Block},
		{Rows: 17408, Cols: 5120, ScaleCols: 40, Format: QuantBF16},
	} {
		if cooperativeWeight(&bad, cooperativeGateShape) {
			t.Fatalf("accepted unqualified weight: %+v", bad)
		}
	}
	if err := verifyCooperativePrefill([]byte("wrong artifact"), cooperativePrefillDigest); err == nil {
		t.Fatal("accepted unqualified cubin")
	}
}

func TestCooperativeDownPrefill(t *testing.T) {
	opts := EngineOptions{PrefillFP8CooperativeDownCubin: "down.cubin"}
	enabled := selectTilePrefill(opts, true, false, 121)
	if !enabled.PrefillFP8MMA || enabled.PrefillTileFP8Wide || enabled.PrefillFP8CooperativeDownCubin != opts.PrefillFP8CooperativeDownCubin {
		t.Fatalf("unexpected cooperative down options: %+v", enabled)
	}
	for _, disabled := range []EngineOptions{
		selectTilePrefill(opts, true, false, 120),
		selectTilePrefill(opts, false, false, 121),
		selectTilePrefill(opts, true, true, 121),
		selectTilePrefill(EngineOptions{PrefillFP8CooperativeDownCubin: "down.cubin", ExactReplay: true}, true, false, 121),
		selectTilePrefill(EngineOptions{PrefillFP8CooperativeDownCubin: "down.cubin", BatchInvariant: true}, true, false, 121),
	} {
		if disabled.PrefillFP8MMA || disabled.PrefillFP8CooperativeDownCubin != "" {
			t.Fatalf("unexpected cooperative down options: %+v", disabled)
		}
	}
	down := GPUWeight{Rows: 5120, Cols: 17408, ScaleCols: 136, Format: QuantFP8Block}
	if !cooperativeWeight(&down, cooperativeDownShape) || cooperativeWeight(&down, cooperativeGateShape) {
		t.Fatal("down projection admitted on the wrong route")
	}
}

func TestCooperativeQKVPrefill(t *testing.T) {
	opts := EngineOptions{PrefillFP8CooperativeQKVCubin: "qkv.cubin"}
	enabled := selectTilePrefill(opts, true, false, 121)
	if !enabled.PrefillFP8MMA || enabled.PrefillTileFP8Wide || enabled.PrefillFP8CooperativeQKVCubin != opts.PrefillFP8CooperativeQKVCubin {
		t.Fatalf("unexpected cooperative QKV options: %+v", enabled)
	}
	for _, disabled := range []EngineOptions{
		selectTilePrefill(opts, true, false, 120),
		selectTilePrefill(opts, false, false, 121),
		selectTilePrefill(opts, true, true, 121),
		selectTilePrefill(EngineOptions{PrefillFP8CooperativeQKVCubin: "qkv.cubin", ExactReplay: true}, true, false, 121),
		selectTilePrefill(EngineOptions{PrefillFP8CooperativeQKVCubin: "qkv.cubin", BatchInvariant: true}, true, false, 121),
	} {
		if disabled.PrefillFP8MMA || disabled.PrefillFP8CooperativeQKVCubin != "" {
			t.Fatalf("unexpected cooperative QKV options: %+v", disabled)
		}
	}
	qkv := GPUWeight{Rows: 10240, Cols: 5120, ScaleCols: 40, Format: QuantFP8Block}
	if !cooperativeWeight(&qkv, cooperativeQKVShape) || cooperativeWeight(&qkv, cooperativeGateShape) || cooperativeWeight(&qkv, cooperativeDownShape) {
		t.Fatal("QKV projection admitted on the wrong route")
	}
}

func TestCooperativeFencedGatePrefill(t *testing.T) {
	opts := EngineOptions{PrefillFP8CooperativeFencedGateCubin: "gate-fenced.cubin"}
	got := selectTilePrefill(opts, true, false, 121)
	if !got.PrefillFP8MMA || got.PrefillTileFP8Wide || got.PrefillFP8CooperativeCubin != "" ||
		got.PrefillFP8CooperativeDownCubin != "" || got.PrefillFP8CooperativeQKVCubin != "" ||
		got.PrefillFP8CooperativeFencedGateCubin != opts.PrefillFP8CooperativeFencedGateCubin {
		t.Fatalf("unexpected standalone fenced Gate/Up options: %+v", got)
	}
	exact := opts
	exact.ExactReplay = true
	invariant := opts
	invariant.BatchInvariant = true
	for _, disabled := range []EngineOptions{
		selectTilePrefill(opts, true, false, 120),
		selectTilePrefill(opts, false, false, 121),
		selectTilePrefill(opts, true, true, 121),
		selectTilePrefill(exact, true, false, 121),
		selectTilePrefill(invariant, true, false, 121),
	} {
		if disabled.PrefillFP8MMA || disabled.PrefillFP8CooperativeFencedGateCubin != "" {
			t.Fatalf("unexpected fenced Gate/Up options in unsupported mode: %+v", disabled)
		}
	}
}

func TestCooperativeFencedDownPrefill(t *testing.T) {
	opts := EngineOptions{PrefillFP8CooperativeFencedDownCubin: "down-fenced.cubin"}
	got := selectTilePrefill(opts, true, false, 121)
	if !got.PrefillFP8MMA || got.PrefillTileFP8Wide || got.PrefillFP8CooperativeCubin != "" ||
		got.PrefillFP8CooperativeDownCubin != "" || got.PrefillFP8CooperativeQKVCubin != "" ||
		got.PrefillFP8CooperativeFencedGateCubin != "" ||
		got.PrefillFP8CooperativeFencedDownCubin != opts.PrefillFP8CooperativeFencedDownCubin {
		t.Fatalf("unexpected standalone fenced Down options: %+v", got)
	}
	exact := opts
	exact.ExactReplay = true
	invariant := opts
	invariant.BatchInvariant = true
	for _, disabled := range []EngineOptions{
		selectTilePrefill(opts, true, false, 120),
		selectTilePrefill(opts, false, false, 121),
		selectTilePrefill(opts, true, true, 121),
		selectTilePrefill(exact, true, false, 121),
		selectTilePrefill(invariant, true, false, 121),
	} {
		if disabled.PrefillFP8MMA || disabled.PrefillFP8CooperativeFencedDownCubin != "" {
			t.Fatalf("unexpected fenced Down options in unsupported mode: %+v", disabled)
		}
	}
}

func TestCooperativeFencedQKVPrefill(t *testing.T) {
	opts := EngineOptions{PrefillFP8CooperativeFencedQKVCubin: "qkv-fenced.cubin"}
	got := selectTilePrefill(opts, true, false, 121)
	if !got.PrefillFP8MMA || got.PrefillTileFP8Wide || got.PrefillFP8CooperativeQKVCubin != "" ||
		got.PrefillFP8CooperativeFencedGateCubin != "" || got.PrefillFP8CooperativeFencedDownCubin != "" ||
		got.PrefillFP8CooperativeFencedQKVCubin != opts.PrefillFP8CooperativeFencedQKVCubin {
		t.Fatalf("unexpected standalone fenced QKV options: %+v", got)
	}
	exact := opts
	exact.ExactReplay = true
	invariant := opts
	invariant.BatchInvariant = true
	for _, disabled := range []EngineOptions{
		selectTilePrefill(opts, true, false, 120),
		selectTilePrefill(opts, false, false, 121),
		selectTilePrefill(opts, true, true, 121),
		selectTilePrefill(exact, true, false, 121),
		selectTilePrefill(invariant, true, false, 121),
	} {
		if disabled.PrefillFP8MMA || disabled.PrefillFP8CooperativeFencedQKVCubin != "" {
			t.Fatalf("unexpected fenced QKV options in unsupported mode: %+v", disabled)
		}
	}
}

func TestCooperativeFencedOutputPrefill(t *testing.T) {
	opts := EngineOptions{PrefillFP8CooperativeFencedOutputCubin: "output-fenced.cubin"}
	got := selectTilePrefill(opts, true, false, 121)
	if !got.PrefillFP8MMA || got.PrefillTileFP8Wide || got.PrefillFP8CooperativeFencedQKVCubin != "" ||
		got.PrefillFP8CooperativeFencedGateCubin != "" || got.PrefillFP8CooperativeFencedDownCubin != "" ||
		got.PrefillFP8CooperativeFencedOutputCubin != opts.PrefillFP8CooperativeFencedOutputCubin {
		t.Fatalf("unexpected standalone fenced output options: %+v", got)
	}
	exact := opts
	exact.ExactReplay = true
	invariant := opts
	invariant.BatchInvariant = true
	for _, disabled := range []EngineOptions{
		selectTilePrefill(opts, true, false, 120),
		selectTilePrefill(opts, false, false, 121),
		selectTilePrefill(opts, true, true, 121),
		selectTilePrefill(exact, true, false, 121),
		selectTilePrefill(invariant, true, false, 121),
	} {
		if disabled.PrefillFP8MMA || disabled.PrefillFP8CooperativeFencedOutputCubin != "" {
			t.Fatalf("unexpected fenced output options in unsupported mode: %+v", disabled)
		}
	}
	out := GPUWeight{Rows: 5120, Cols: 6144, ScaleCols: 48, Format: QuantFP8Block}
	if !cooperativeWeight(&out, cooperativeOutputShape) || cooperativeWeight(&out, cooperativeDownShape) {
		t.Fatal("output projection admitted on the wrong route")
	}
}
