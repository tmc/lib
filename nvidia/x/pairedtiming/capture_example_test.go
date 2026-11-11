package pairedtiming_test

import (
	"crypto/sha256"
	"fmt"

	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

func ExampleCompareCaptures() {
	// Synthetic host example only. Real callers must load authenticated native
	// acquisition/admission receipts and verify actual independent preparation.
	digest := func(s string) [32]byte { return sha256.Sum256([]byte(s)) }
	q := pairedtiming.CaptureContext{Sources: [2][32]byte{digest("A"), digest("B")},
		Case: digest("case"), Config: digest("config"), Device: digest("device"), Runtime: digest("runtime"), Boundary: digest("boundary")}
	var captures []pairedtiming.Capture
	for i := 0; i < 2; i++ {
		seed, intercept := uint64(i), 0.0
		c := pairedtiming.Capture{Context: q, ID: digest(fmt.Sprint("receipt", i)), Process: digest("process"), AllocationSeed: &seed, Intercept: &intercept}
		for a := range 2 {
			c.Graphs[a] = digest(fmt.Sprint("graph", i, a))
			c.States[a] = digest(fmt.Sprint("state", i, a))
		}
		input := uint64(0)
		c.Rounds = []pairedtiming.CaptureRound{{InputSeed: &input, Block: &pairedtiming.Block{A1: 12, B1: 10, B2: 10, A2: 12}}}
		captures = append(captures, c)
	}
	verify := func(c pairedtiming.Capture) error { return fmt.Errorf("native acquisition evidence absent") }
	r, err := pairedtiming.CompareCaptures(q, captures, pairedtiming.CaptureOptions{MinCaptures: 2, Draws: 1000, Seed: 1}, verify)
	fmt.Println(r.Status, r.Statistics == nil, err != nil, len(r.Captures))
	// Output: NOT_EVALUATED true true 2
}
