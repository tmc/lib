package egraphfacts

import (
	"bytes"
	"os"
	"slices"
	"testing"

	"github.com/tmc/modelir"
	"github.com/tmc/modelir/encoding/sexpr"
)

func TestPL20ResidualNormFixture(t *testing.T) {
	data, err := os.ReadFile("testdata/pl20-residual-norm.modelir")
	if err != nil {
		t.Fatal(err)
	}
	doc, err := sexpr.UnmarshalDocument(data)
	if err != nil {
		t.Fatal(err)
	}
	prog, err := doc.Program()
	if err != nil {
		t.Fatal(err)
	}
	if prog.Meta["provenance"] != "handoff-derived substrate" || prog.Meta["provenance_handoff_sha256"] != "beff35159ab374125f4a7010217b3796ebdde7317a00bf776d4cea77f4cb3b43" {
		t.Fatalf("missing handoff provenance: %v", prog.Meta)
	}
	canonical, err := sexpr.MarshalDocument(doc)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(canonical, data) {
		t.Fatal("fixture is not canonical")
	}
	inferred, err := modelir.Infer(prog)
	if err != nil {
		t.Fatal(err)
	}
	fn, ok := prog.FunctionByName(prog.Entry)
	if !ok {
		t.Fatalf("missing entry %q", prog.Entry)
	}
	wantOps := []struct {
		name  string
		input []string
		attrs string
	}{
		{"add", []string{"residual", "branch"}, ""},
		{"cast", []string{"sum"}, "dtype=fp32"},
		{"rmsnorm", []string{"sum_fp32", "norm_weight"}, "eps=1e-5"},
		{"cast", []string{"norm_fp32"}, "dtype=bf16"},
	}
	if !slices.Equal(fn.Returns, []string{"sum", "norm"}) || len(fn.Ops) != len(wantOps) {
		t.Fatalf("unexpected residual norm graph: %+v", fn)
	}
	for i, want := range wantOps {
		got := fn.Ops[i]
		if got.Name != want.name || !slices.Equal(got.Inputs, want.input) || got.Attrs != want.attrs {
			t.Errorf("operation %d: %+v, want %+v", i, got, want)
		}
	}
	for name, want := range map[string]modelir.DType{
		"sum": modelir.DTypeBF16, "sum_fp32": modelir.DTypeFP32,
		"norm_fp32": modelir.DTypeFP32, "norm": modelir.DTypeBF16,
	} {
		got, ok := inferred.Value(prog.Entry, name)
		if !ok || got.DType != want || !slices.Equal(got.Shape, modelir.SymbolicShape{modelir.KnownDim(1), modelir.KnownDim(960)}) {
			t.Errorf("inferred %q: %v, want %s[1,960]", name, got, want)
		}
	}
}
