package kernelfuzz

import (
	"context"
	"slices"
	"testing"
	"time"
)

func TestLegalShapeSetEdgesAndOddHeadDims(t *testing.T) {
	t.Parallel()
	spec := LegalShapeSpec{
		Kernel: "test_attn",
		Tested: []map[string]int{
			{"n": 256, "head_dim": 64},
		},
		Params: []ParamBound{
			{Name: "n", Min: 1, Max: 1024, Align: 1, Tile: 64},
			{Name: "head_dim", Min: 1, Max: 128, Align: 1, Tile: 32, AllowOdd: true},
		},
	}
	shapes, err := LegalShapeSet(spec, 32)
	if err != nil {
		t.Fatalf("LegalShapeSet: %v", err)
	}
	if len(shapes) < 10 {
		t.Fatalf("expected >=10 shapes, got %d", len(shapes))
	}
	if shapes[0].Source != "tested" {
		t.Fatalf("first shape source = %q, want tested", shapes[0].Source)
	}

	var seenN, seenHD []int
	for _, s := range shapes {
		if !spec.Params[0].Legal(s.Params["n"]) || !spec.Params[1].Legal(s.Params["head_dim"]) {
			t.Fatalf("emitted illegal shape: %+v", s)
		}
		seenN = append(seenN, s.Params["n"])
		seenHD = append(seenHD, s.Params["head_dim"])
	}

	for _, wantN := range []int{1, 63, 64, 65, 1024} {
		if !slices.Contains(seenN, wantN) {
			t.Errorf("missing required n edge %d in %v", wantN, seenN)
		}
	}
	for _, wantHD := range []int{1, 3, 31, 33, 63, 65, 127, 128} {
		if !slices.Contains(seenHD, wantHD) {
			t.Errorf("missing required head_dim edge %d in %v", wantHD, seenHD)
		}
	}
}

func TestLegalShapeSetAlignment(t *testing.T) {
	t.Parallel()
	spec := LegalShapeSpec{
		Kernel: "q8_gemm",
		Params: []ParamBound{
			{Name: "k", Min: 32, Max: 576, Align: 32, Tile: 64},
		},
	}
	shapes, err := LegalShapeSet(spec, 16)
	if err != nil {
		t.Fatalf("LegalShapeSet: %v", err)
	}
	for _, s := range shapes {
		k := s.Params["k"]
		if k < 32 || k > 576 || k%32 != 0 {
			t.Fatalf("illegal aligned k=%d", k)
		}
	}
}

func TestRunSanpatchLaunchTimeout(t *testing.T) {
	t.Parallel()
	err := RunSanpatchLaunch(context.Background(), 20*time.Millisecond, nil, func(ctx context.Context) error {
		<-ctx.Done()
		time.Sleep(100 * time.Millisecond)
		return nil
	})
	if err == nil {
		t.Fatal("expected timeout error")
	}
}
