package sass

import (
	"fmt"
	"math/rand"
	"regexp"
	"sort"
)

// Scramble returns a copy of fn with internal general-purpose registers
// bijectively renamed and independent instructions reordered within basic
// blocks. The returned function is semantically equivalent to fn under
// [CompareWithWitness].
func Scramble(fn *Function, seed int64) (*Function, error) {
	if fn == nil {
		return nil, fmt.Errorf("sassequiv: nil function")
	}
	out := &Function{
		Name:        fn.Name,
		BaseAddress: fn.BaseAddress,
		ELFSection:  fn.ELFSection,
	}
	if len(fn.Labels) > 0 {
		out.Labels = make(map[string]uint64, len(fn.Labels))
		for k, v := range fn.Labels {
			out.Labels[k] = v
		}
	}
	out.Instructions = make([]Instruction, len(fn.Instructions))
	copy(out.Instructions, fn.Instructions)

	rng := rand.New(rand.NewSource(seed))

	// 1. Collect GPRs that are defined before any use (safe internal temporaries).
	defined := map[int]bool{}
	usedBeforeDef := map[int]bool{}
	for _, inst := range out.Instructions {
		defs, uses, ok := DefsUses(inst)
		if !ok {
			continue
		}
		for _, u := range uses {
			if u.Class == GPR && u.Num != RZNum && !defined[u.Num] {
				usedBeforeDef[u.Num] = true
			}
		}
		for _, d := range defs {
			if d.Class == GPR && d.Num != RZNum && !usedBeforeDef[d.Num] {
				defined[d.Num] = true
			}
		}
	}

	var regs []int
	for r := range defined {
		if !usedBeforeDef[r] {
			regs = append(regs, r)
		}
	}
	sort.Ints(regs)

	if len(regs) >= 2 {
		perm := make([]int, len(regs))
		copy(perm, regs)
		rng.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
		// Ensure at least one register actually moves when possible.
		if perm[0] == regs[0] {
			perm[0], perm[1] = perm[1], perm[0]
		}
		rename := make(map[string]string, len(regs))
		for i, r := range regs {
			rename[fmt.Sprintf("R%d", r)] = fmt.Sprintf("R%d", perm[i])
		}
		regRE := regexp.MustCompile(`\bR\d+\b`)
		for i := range out.Instructions {
			out.Instructions[i].Operands = regRE.ReplaceAllStringFunc(out.Instructions[i].Operands, func(tok string) string {
				if dst, ok := rename[tok]; ok {
					return dst
				}
				return tok
			})
		}
	}

	// 2. Reorder adjacent independent instructions within straight-line runs.
	labelAddr := map[uint64]bool{}
	for _, addr := range out.Labels {
		labelAddr[addr] = true
	}
	for i := 0; i+1 < len(out.Instructions); i++ {
		a, b := out.Instructions[i], out.Instructions[i+1]
		if labelAddr[a.Address] || labelAddr[b.Address] {
			continue
		}
		if canSwapIndependent(a, b) {
			out.Instructions[i], out.Instructions[i+1] = b, a
			out.Instructions[i].Address = a.Address
			out.Instructions[i+1].Address = b.Address
			i++ // advance past swapped pair
		}
	}

	return out, nil
}

func canSwapIndependent(a, b Instruction) bool {
	ca, oka := Classify(a.Opcode)
	cb, okb := Classify(b.Opcode)
	if !oka || !okb {
		return false
	}
	if ca.Branch || cb.Branch || ca.Fence || cb.Fence {
		return false
	}
	if (ca.Loads || ca.Stores) && (cb.Loads || cb.Stores) {
		return false
	}
	if a.Predicate != b.Predicate {
		return false
	}
	defsA, usesA, okA := DefsUses(a)
	defsB, usesB, okB := DefsUses(b)
	if !okA || !okB {
		return false
	}
	hasOverlap := func(xs, ys []Register) bool {
		for _, x := range xs {
			for _, y := range ys {
				if x == y {
					return true
				}
			}
		}
		return false
	}
	return !hasOverlap(defsA, usesB) && !hasOverlap(defsB, usesA) && !hasOverlap(defsA, defsB)
}
