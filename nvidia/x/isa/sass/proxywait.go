package sass

import (
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// UnfencedBulkSources reports potential generic-to-async proxy ordering
// defects. It only considers an adjacent shared store and shared-to-global
// bulk copy that use the exact same address operand in one basic block.
// It applies to Hopper and newer architectures (SM >= 9.0) that support
// bulk async copies (UBLKCP.G.S).
// An adjacent pair may not describe all synchronization in a kernel.
func UnfencedBulkSources(fn *Function, target string) ([]uint64, error) {
	sm, err := cuda.ParseSM(target)
	if err != nil || !sm.AtLeast(9, 0) {
		return nil, nil
	}
	for _, inst := range fn.Instructions {
		if inst.Opcode == "UBLKCP.G.S" {
			g, err := NewCFG(fn)
			if err != nil {
				return nil, err
			}
			var pcs []uint64
			for _, block := range g.Blocks {
				for i := 1; i < len(block.Instructions); i++ {
					store, copy := block.Instructions[i-1], block.Instructions[i]
					if !strings.HasPrefix(store.Opcode, "STS.") || copy.Opcode != "UBLKCP.G.S" ||
						store.Predicate != "" || copy.Predicate != "" {
						continue
					}
					dst, _, _ := strings.Cut(store.Operands, ",")
					_, src, ok := strings.Cut(copy.Operands, ",")
					src, _, _ = strings.Cut(src, ",")
					if dst = strings.TrimSpace(dst); ok && strings.HasPrefix(dst, "[") && dst == strings.TrimSpace(src) {
						pcs = append(pcs, copy.Address)
					}
				}
			}
			return pcs, nil
		}
	}
	return nil, nil
}
