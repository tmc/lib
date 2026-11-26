package kernelfuzz

import (
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func TestGeneratePTXLitmus(t *testing.T) {
	var seed [16]byte
	c, err := GeneratePTXLitmus(fuzztape.New(seed[:]))
	if err != nil {
		t.Fatal(err)
	}
	m, err := ptxast.Parse([]byte(c.PTX))
	if err != nil {
		t.Fatal(err)
	}
	if got, err := CheckPTXRoundTrip(m); err != nil || got != c.PTX {
		t.Fatalf("litmus round trip: %v", err)
	}
}
