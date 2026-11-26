package kernelfuzz

import (
	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// GeneratePTXLitmus uses a recorded tape to select an audited PTX protocol fixture.
func GeneratePTXLitmus(tape *fuzztape.Tape) (ptxast.LitmusCase, error) {
	return ptxast.GenerateLitmus(tape)
}
