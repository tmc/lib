package sass

import (
	"fmt"
	"strings"
)

// BlameArc links a waiting instruction (victim PC) to the scoreboard producer
// that armed the waited-on barrier.
type BlameArc struct {
	WaiterPC          uint64
	WaiterOpcode      string
	ProducerPC        uint64
	ProducerOpcode    string
	Barrier           int
	Kind              string // "write" or "read"
	SharedRegs        []Register
	CoTenant          bool // true when producer shares the barrier but has no register overlap with waiter
	Uncertain         bool // true when the arc crosses a branch or basic-block boundary
	UncertaintyReason string
}

func (a BlameArc) String() string {
	var tags []string
	if len(a.SharedRegs) > 0 {
		regs := make([]string, len(a.SharedRegs))
		for i, r := range a.SharedRegs {
			regs[i] = r.String()
		}
		tags = append(tags, "regs="+strings.Join(regs, ","))
	} else if a.CoTenant {
		tags = append(tags, "co-tenant")
	}
	if a.Uncertain {
		tags = append(tags, "uncertain:"+a.UncertaintyReason)
	}
	return fmt.Sprintf("%#04x %s --(b%d %s, %s)--> %#04x %s",
		a.ProducerPC, a.ProducerOpcode, a.Barrier, a.Kind, strings.Join(tags, " "), a.WaiterPC, a.WaiterOpcode)
}

// ScoreboardBlame traces each instruction in fn that waits on a scoreboard
// barrier back to the producer(s) that armed that barrier in straight-line
// program order.
//
// Arcs contained within a single basic block have Uncertain == false. Arcs that
// cross a branch or basic-block boundary are marked Uncertain == true because
// static straight-line order cannot prove which predecessor path executed.
func ScoreboardBlame(fn *Function, arch Arch) ([]BlameArc, error) {
	if fn == nil {
		return nil, fmt.Errorf("cudasass: nil function")
	}

	// Map each instruction PC to its basic-block index.
	blocks := BasicBlocks(fn)
	blockOfPC := make(map[uint64]int, len(fn.Instructions))
	for bi, b := range blocks {
		for _, inst := range b.Instructions {
			blockOfPC[inst.Address] = bi
		}
	}

	type armed struct {
		inst    Instruction
		blockID int
		kind    string
	}
	var active [6][]armed
	var arcs []BlameArc

	for _, inst := range fn.Instructions {
		ctrl, err := DecodeControl(inst.Encoding, arch)
		if err != nil {
			return nil, fmt.Errorf("cudasass: instruction %#x: %w", inst.Address, err)
		}
		curBlock := blockOfPC[inst.Address]
		_, waiterUses, waiterOK := DefsUses(inst)

		for b := 0; b < 6; b++ {
			if !ctrl.Waits(b) {
				continue
			}
			for _, prod := range active[b] {
				uncertain := prod.blockID != curBlock
				reason := ""
				if uncertain {
					reason = "crosses branch boundary"
				}
				var shared []Register
				coTenant := false
				if waiterOK {
					if pDefs, _, pOK := DefsUses(prod.inst); pOK {
						for _, d := range pDefs {
							for _, u := range waiterUses {
								if d == u {
									shared = append(shared, d)
								}
							}
						}
						if len(shared) == 0 && prod.kind == "write" {
							coTenant = true
						}
					}
				}
				arcs = append(arcs, BlameArc{
					WaiterPC:          inst.Address,
					WaiterOpcode:      inst.Opcode,
					ProducerPC:        prod.inst.Address,
					ProducerOpcode:    prod.inst.Opcode,
					Barrier:           b,
					Kind:              prod.kind,
					SharedRegs:        shared,
					CoTenant:          coTenant,
					Uncertain:         uncertain,
					UncertaintyReason: reason,
				})
			}
			active[b] = nil // barrier drained by wait
		}

		if ctrl.WriteBarrier < 6 {
			active[ctrl.WriteBarrier] = append(active[ctrl.WriteBarrier], armed{
				inst:    inst,
				blockID: curBlock,
				kind:    "write",
			})
		}
		if ctrl.ReadBarrier < 6 {
			active[ctrl.ReadBarrier] = append(active[ctrl.ReadBarrier], armed{
				inst:    inst,
				blockID: curBlock,
				kind:    "read",
			})
		}
	}

	return arcs, nil
}
