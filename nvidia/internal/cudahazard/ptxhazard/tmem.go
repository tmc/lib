package ptxhazard

import (
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// checkTMEM recognizes the producer side of a possible handoff to an MMA
// warp. PTX ISA 9.5 §9.7.18.6.4.4 shows the producer waiting for a TMEM
// load before arriving on the consumer's barrier. Under §9.7.18.8.5 the
// load and store waits each cover all earlier operations of their kind
// issued by the thread. A tcgen05.commit instead tracks MMA, copy and shift
// operations (§9.7.18.6.2.1.1).
//
// A barrier address does not encode the consumer or its TMEM region. We
// treat a thread arrival, including one that also expects transaction
// bytes, as a possible handoff; the caller must check the waiting warp
// and region. This rule checks the wait only.
func checkTMEM(c *ptxCheck) {
	if !tcgen05Target(c.module.Target()) {
		return
	}
	type pending uint8
	const (
		load pending = 1 << iota
		store
	)
	clone := func(p *pending) *pending {
		v := *p
		return &v
	}
	merge := func(dst, src *pending) bool {
		old := *dst
		*dst |= *src
		return *dst != old
	}
	step := func(p *pending, pc int, in *ptxast.Instr) {
		if len(in.Mods) == 0 {
			return
		}
		switch in.Mnemonic {
		case "tcgen05":
			switch in.Mods[0] {
			case "ld":
				*p |= load
			case "st":
				*p |= store
			case "wait::ld":
				*p &^= load
			case "wait::st":
				*p &^= store
			}
		case "mbarrier":
			if in.Mods[0] != "arrive" && in.Mods[0] != "arrive_drop" {
				return
			}
			if *p&load != 0 {
				c.report(pc, ruleTMEM, "possible TMEM handoff before tcgen05.wait::ld")
			}
			if *p&store != 0 {
				c.report(pc, ruleTMEM, "possible TMEM handoff before tcgen05.wait::st")
			}
		}
	}
	flow(c, new(pending), clone, merge, nil, step, nil)
}

// tcgen05Target reports whether target is a Blackwell data-center
// architecture with tensor memory: sm_100, sm_101, sm_103 and sm_110 and
// their a and f variants. sm_101 is the pre-PTX-9.0 name of sm_110.
func tcgen05Target(target string) bool {
	for _, family := range []string{"sm_100", "sm_101", "sm_103", "sm_110"} {
		if rest, ok := strings.CutPrefix(target, family); ok && (rest == "" || rest == "a" || rest == "f") {
			return true
		}
	}
	return false
}
