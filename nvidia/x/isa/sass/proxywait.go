package sass

import "strings"

// UnfencedBulkSources reports potential generic-to-async proxy ordering
// defects. It only considers an adjacent shared store and shared-to-global
// bulk copy that use the exact same address operand in one basic block.
// CUDA 13.5 controls for sm_100a, sm_103a, and sm_121a establish this pattern.
// An adjacent pair may not describe all synchronization in a kernel.
func UnfencedBulkSources(fn *Function, target string) ([]uint64, error) {
	if target != "sm_100a" && target != "sm_103a" && target != "sm_121a" {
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
