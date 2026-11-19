package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"testing"
)

func TestServeLayerRangeValidation(t *testing.T) {
	tests := []struct {
		name      string
		lo, hi    int
		total     int
		wantErr   bool
		wantEmbed bool
		wantHead  bool
		wantPart  bool
	}{
		{"full-16", 0, 16, 16, false, true, true, false},
		{"stage0-k1", 0, 1, 16, false, true, false, true},
		{"stage1-k1", 1, 16, 16, false, false, true, true},
		{"stage0-half", 0, 8, 16, false, true, false, true},
		{"stage1-half", 8, 16, 16, false, false, true, true},
		{"stage0-last", 0, 15, 16, false, true, false, true},
		{"stage1-last", 15, 16, 16, false, false, true, true},
		{"middle-stage", 4, 12, 16, false, false, false, true},
		{"empty-zero", 0, 0, 16, true, false, false, false},
		{"empty-mid", 8, 8, 16, true, false, false, false},
		{"inverted", 9, 8, 16, true, false, false, false},
		{"neg-lo", -1, 8, 16, true, false, false, false},
		{"hi-past-total", 8, 17, 16, true, false, false, false},
		{"zero-total", 0, 1, 0, true, false, false, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := serveLayerRange{lo: tt.lo, hi: tt.hi}
			err := validateServeLayerRange(r, tt.total)
			if (err != nil) != tt.wantErr {
				t.Fatalf("validateServeLayerRange(%v, %d) err=%v, wantErr=%v", r, tt.total, err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if got := r.count(); got != tt.hi-tt.lo {
				t.Errorf("count() = %d, want %d", got, tt.hi-tt.lo)
			}
			if got := r.hasEmbed(); got != tt.wantEmbed {
				t.Errorf("hasEmbed() = %v, want %v", got, tt.wantEmbed)
			}
			if got := r.hasHead(tt.total); got != tt.wantHead {
				t.Errorf("hasHead(%d) = %v, want %v", tt.total, got, tt.wantHead)
			}
			if got := r.isPartial(tt.total); got != tt.wantPart {
				t.Errorf("isPartial(%d) = %v, want %v", tt.total, got, tt.wantPart)
			}
		})
	}
}

func TestResolveServeLayerRangeDefault(t *testing.T) {
	got, err := resolveServeLayerRange(serveLayerRange{}, false, 16)
	if err != nil {
		t.Fatalf("resolve default: %v", err)
	}
	want := serveLayerRange{lo: 0, hi: 16}
	if got != want {
		t.Fatalf("got %v, want %v", got, want)
	}
	if _, err := resolveServeLayerRange(serveLayerRange{}, true, 16); err == nil {
		t.Fatal("explicit empty range [0,0) accepted, want error")
	}
}

func TestServeStageSplitPoints(t *testing.T) {
	tests := []struct {
		total int
		want  []int
	}{
		{1, nil},
		{2, []int{1}},
		{3, []int{1, 2}},
		{4, []int{1, 2, 3}},
		{16, []int{1, 8, 15}},
		{22, []int{1, 11, 21}},
		{32, []int{1, 16, 31}},
	}
	for _, tt := range tests {
		got := serveStageSplitPoints(tt.total)
		if !slices.Equal(got, tt.want) {
			t.Errorf("serveStageSplitPoints(%d) = %v, want %v", tt.total, got, tt.want)
		}
	}
}

func TestServeLayerRangeOpsPlanAndMutants(t *testing.T) {
	const total = 16
	for _, k := range serveStageSplitPoints(total) {
		s0, err := planServeLayerRangeStageOps(serveLayerRange{0, k}, total, 1, false)
		if err != nil {
			t.Fatalf("stage0 [0,%d): %v", k, err)
		}
		s1, err := planServeLayerRangeStageOps(serveLayerRange{k, total}, total, 1, false)
		if err != nil {
			t.Fatalf("stage1 [%d,%d): %v", k, total, err)
		}
		if !s0.HasEmbed || s0.HasFinalNorm || s0.HasHead || s0.NumLayers != k {
			t.Errorf("k=%d stage0 = %+v, want embed only and %d layers", k, s0, k)
		}
		if s1.HasEmbed || !s1.HasFinalNorm || !s1.HasHead || s1.NumLayers != total-k {
			t.Errorf("k=%d stage1 = %+v, want tail only and %d layers", k, s1, total-k)
		}
		if s0.NumLayers+s1.NumLayers != total {
			t.Errorf("k=%d total layers = %d, want %d", k, s0.NumLayers+s1.NumLayers, total)
		}
	}

	// Planted mutant (a): off-by-one boundary does not partition [0, total).
	k := total / 2
	dup0, _ := planServeLayerRangeStageOps(serveLayerRange{0, k}, total, 0, false)
	dup1, _ := planServeLayerRangeStageOps(serveLayerRange{k - 1, total}, total, 1, false)
	if dup0.NumLayers+dup1.NumLayers == total {
		t.Fatal("off-by-one duplicate boundary mutant was not detected")
	}
	skip1, _ := planServeLayerRangeStageOps(serveLayerRange{k + 1, total}, total, 1, false)
	if dup0.NumLayers+skip1.NumLayers == total {
		t.Fatal("off-by-one skipped boundary mutant was not detected")
	}

	// Planted mutant (b): skipped final norm leaves HasHead true with HasFinalNorm false.
	noNorm, err := planServeLayerRangeStageOps(serveLayerRange{k, total}, total, 1, true)
	if err != nil {
		t.Fatal(err)
	}
	if !noNorm.HasHead || noNorm.HasFinalNorm {
		t.Fatalf("skipped-final-norm mutant plan = %+v, want HasHead=true HasFinalNorm=false", noNorm)
	}
}

// TestServeCUDALayerRangeWiring verifies on host (including darwin) that
// serve_cuda.go sizes kvLayout by numLayers rather than cfg.NumHiddenLayers
// and guards embed and tail ops by hasEmbed/hasHead.
func TestServeCUDALayerRangeWiring(t *testing.T) {
	f, err := parser.ParseFile(token.NewFileSet(), "serve_cuda.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	var foundKVLayers, foundHasEmbed, foundHasHead bool
	ast.Inspect(f, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok {
			return true
		}
		switch fn.Name.Name {
		case "newServeStepWithSettings":
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				kv, ok := n.(*ast.KeyValueExpr)
				if !ok {
					return true
				}
				if key, ok := kv.Key.(*ast.Ident); ok && key.Name == "Layers" {
					if val, ok := kv.Value.(*ast.Ident); ok && val.Name == "numLayers" {
						foundKVLayers = true
					}
				}
				return true
			})
		case "ops":
			if fn.Recv == nil {
				return true
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				sel, ok := call.Fun.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				switch sel.Sel.Name {
				case "hasEmbed":
					foundHasEmbed = true
				case "hasHead":
					foundHasHead = true
				}
				return true
			})
		}
		return false
	})
	if !foundKVLayers {
		t.Error("newServeStepWithSettings does not set kvLayout.Layers to numLayers")
	}
	if !foundHasEmbed {
		t.Error("(*serveStep).ops does not guard embed with s.hasEmbed()")
	}
	if !foundHasHead {
		t.Error("(*serveStep).ops does not guard final-norm/lm-head with s.hasHead()")
	}
}

func TestPartitionServeLayers(t *testing.T) {
	tests := []struct {
		name    string
		total   int
		stages  int
		want    []serveLayerRange
		wantErr bool
	}{
		{"16-by-2", 16, 2, []serveLayerRange{{0, 8}, {8, 16}}, false},
		{"22-by-2", 22, 2, []serveLayerRange{{0, 11}, {11, 22}}, false},
		{"16-by-3", 16, 3, []serveLayerRange{{0, 6}, {6, 11}, {11, 16}}, false},
		{"16-by-4", 16, 4, []serveLayerRange{{0, 4}, {4, 8}, {8, 12}, {12, 16}}, false},
		{"zero-stages", 16, 0, nil, true},
		{"too-many-stages", 4, 5, nil, true},
		{"zero-layers", 0, 2, nil, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := partitionServeLayers(tt.total, tt.stages)
			if (err != nil) != tt.wantErr {
				t.Fatalf("partitionServeLayers(%d, %d) err=%v, wantErr=%v", tt.total, tt.stages, err, tt.wantErr)
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("partitionServeLayers(%d, %d) = %v, want %v", tt.total, tt.stages, got, tt.want)
			}
		})
	}
}

func TestSelectPPHandoffMode(t *testing.T) {
	if got := selectPPHandoffMode(0, 0); got != ppHandoffSameDeviceD2D || got.String() != "same-device-d2d" {
		t.Errorf("same device mode = %v (%q), want same-device-d2d", got, got.String())
	}
	if got := selectPPHandoffMode(0, 1); got != ppHandoffPeerAsync || got.String() != "peer-async" {
		t.Errorf("distinct device mode = %v (%q), want peer-async", got, got.String())
	}
}
