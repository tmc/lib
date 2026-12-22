package sancheck

import (
	"reflect"
	"testing"
)

func TestLegalShapeSetFuzzDeterministic(t *testing.T) {
	t.Parallel()
	spec := LegalShapeSpec{
		Kernel: "fuzz_det",
		Params: []ParamBound{
			{Name: "n", Min: 1, Max: 1 << 20, Align: 4, Tile: 256},
			{Name: "rows", Min: 1, Max: 4096},
		},
	}
	const maxCases = 64
	a, err := LegalShapeSet(spec, maxCases)
	if err != nil {
		t.Fatal(err)
	}
	b, err := LegalShapeSet(spec, maxCases)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("LegalShapeSet is not deterministic:\n%v\n%v", a, b)
	}
	if len(a) != maxCases {
		t.Fatalf("got %d shapes, want %d", len(a), maxCases)
	}
	fuzz := 0
	for _, s := range a {
		for _, p := range spec.Params {
			if !p.Legal(s.Params[p.Name]) {
				t.Fatalf("illegal shape %v", s.Params)
			}
		}
		if s.Source == "fuzz" {
			fuzz++
		}
	}
	if fuzz == 0 {
		t.Fatal("no fuzz shapes drawn")
	}

	spec.Seed = []byte("other seed")
	c, err := LegalShapeSet(spec, maxCases)
	if err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(a, c) {
		t.Fatal("a different Seed drew the same shapes")
	}
}
