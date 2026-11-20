package sass

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

type equivFuncPair struct {
	name          string
	before, after *Function
}

type operandMutation struct {
	kind   string
	addr   uint64
	before string
	after  string
	fn     *Function
}

var (
	bracketOffRE  = regexp.MustCompile(`(\[(?:U?R\d+(?:\.64)?(?:\+U?R\d+)?))(\+-?0x[0-9a-fA-F]+)?(\])`)
	cbankOffRE    = regexp.MustCompile(`(c\[0x[0-9a-fA-F]+\]\[)0x([0-9a-fA-F]+)(\])`)
	mutRegTokenRE = regexp.MustCompile(`\b(U?R\d+|U?P[0-6])\b`)
)

// TestSingleOperandMutationSweep applies deterministic single-operand mutations
// across committed .sass equivalence pairs, golden listings, and native
// DecodeCUBIN .cubin.hex fixtures. No mutated live operand may compare Equal.
func TestSingleOperandMutationSweep(t *testing.T) {
	var pairs []equivFuncPair

	for _, pair := range equalPairs {
		bDis := parse(t, listing(t, pair[0]))
		aDis := parse(t, listing(t, pair[1]))
		for _, fnB := range bDis.Functions {
			fnA := aDis.Function(fnB.Name)
			if fnA == nil {
				t.Fatalf("%s missing function %s", pair[1], fnB.Name)
			}
			pairs = append(pairs, equivFuncPair{
				name:   pair[1] + ":" + fnB.Name,
				before: fnB,
				after:  fnA,
			})
		}
	}

	for _, name := range corpus {
		d1 := parse(t, listing(t, name))
		d2 := parse(t, listing(t, name))
		for i, fn := range d1.Functions {
			pairs = append(pairs, equivFuncPair{
				name:   name + ":" + fn.Name,
				before: fn,
				after:  d2.Functions[i],
			})
		}
	}

	minFloor := 500
	if isaTablesTracked() && !hasNativeISATables() {
		t.Fatal("ISA tables are tracked in this checkout but not all linked")
	}
	if hasAnyNativeISATable() {
		cubinFixtures := []string{
			filepath.Join("testdata", "roundtrip", "sm121a-roundtrip.cubin.hex"),
			filepath.Join("testdata", "effects-sm90.cubin.hex"),
			filepath.Join("testdata", "align", "align.cubin.hex"),
			filepath.Join("testdata", "waits", "bounded.sm_121a.cubin.hex"),
			filepath.Join("testdata", "fault", "fault.cubin.hex"),
			filepath.Join("testdata", "hierarchy", "control.sm_121a.cubin.hex"),
		}
		decodedAny := false
		for _, path := range cubinFixtures {
			raw := mustReadCubinHex(t, path)
			d1, err := DecodeCUBIN(raw)
			if errors.Is(err, ErrNoISATables) {
				allowMissingISATables(t, err)
				continue
			}
			if err != nil {
				t.Fatalf("DecodeCUBIN(%s): %v", path, err)
			}
			d2, err := DecodeCUBIN(raw)
			if err != nil {
				t.Fatalf("DecodeCUBIN(%s): %v", path, err)
			}
			decodedAny = true
			for i, fn := range d1.Functions {
				// Only include functions that self-compare Equal (i.e. have no
				// unmodeled side-effecting instructions).
				if CompareEquiv(fn, d2.Functions[i]).Verdict == Equal {
					pairs = append(pairs, equivFuncPair{
						name:   filepath.Base(path) + ":" + fn.Name,
						before: fn,
						after:  d2.Functions[i],
					})
				}
			}
		}
		if decodedAny {
			minFloor = 900
		}
		if hasNativeISATables() {
			minFloor = 1000
		}
	}

	total, diff, unk := runSingleOperandMutationSweep(t, pairs, 1100)
	t.Logf("single-operand mutation sweep: total=%d different=%d unknown=%d equal=0", total, diff, unk)
	if total < minFloor {
		t.Fatalf("mutation sweep ran %d comparisons, want >= %d", total, minFloor)
	}
	if diff == 0 {
		t.Fatalf("mutation sweep produced 0 Different verdicts out of %d", total)
	}
}

func runSingleOperandMutationSweep(t *testing.T, pairs []equivFuncPair, target int) (total, diff, unk int) {
	t.Helper()
	type item struct {
		pair equivFuncPair
		mut  operandMutation
	}
	var all []item
	rng := rand.New(rand.NewPCG(233, 20261117))
	for _, p := range pairs {
		muts := collectSingleOperandMutations(p.after)
		capN := 0
		switch {
		case len(p.after.Instructions) > 850:
			capN = 4
		case len(p.after.Instructions) > 400:
			capN = 55
		}
		if capN > 0 && len(muts) > capN {
			rng.Shuffle(len(muts), func(i, j int) { muts[i], muts[j] = muts[j], muts[i] })
			muts = muts[:capN]
		}
		for _, m := range muts {
			all = append(all, item{pair: p, mut: m})
		}
	}
	if len(all) == 0 {
		return 0, 0, 0
	}

	// Deterministically shuffle with a fixed seed so every operator class and
	// function is sampled uniformly when len(all) > target.
	rng.Shuffle(len(all), func(i, j int) { all[i], all[j] = all[j], all[i] })
	if target > 0 && len(all) > target {
		// Always keep all wide_hi_reg mutations so decoded multi-word width
		// checks are never sampled out.
		var mustKeep, rest []item
		for _, it := range all {
			if it.mut.kind == "wide_hi_reg" {
				mustKeep = append(mustKeep, it)
			} else {
				rest = append(rest, it)
			}
		}
		keepRest := max(0, target-len(mustKeep))
		if keepRest < len(rest) {
			rest = rest[:keepRest]
		}
		all = append(mustKeep, rest...)
	}

	byKind := map[string][2]int{}
	for _, it := range all {
		res := CompareEquiv(it.pair.before, it.mut.fn)
		total++
		counts := byKind[it.mut.kind]
		switch res.Verdict {
		case Different:
			diff++
			counts[0]++
		case Unknown:
			unk++
			counts[1]++
		case Equal:
			t.Errorf("%s [%s @ %#x] (%s -> %s) compared Equal (%v)",
				it.pair.name, it.mut.kind, it.mut.addr, it.mut.before, it.mut.after, res)
		}
		byKind[it.mut.kind] = counts
	}
	return total, diff, unk
}

func collectSingleOperandMutations(fn *Function) []operandMutation {
	live := liveInstructionMask(fn)
	sm := resolveDecodeSM(fn, "")
	var out []operandMutation

	emitEdit := func(idx int, kind string, newPred, newOperands string) {
		orig := fn.Instructions[idx]
		if newPred == orig.Predicate && newOperands == orig.Operands {
			return
		}
		cp := cloneFunction(fn)
		cp.Instructions[idx].Predicate = newPred
		cp.Instructions[idx].Operands = newOperands
		out = append(out, operandMutation{
			kind:   kind,
			addr:   orig.Address,
			before: strings.TrimSpace(orig.Predicate + " " + orig.Opcode + " " + orig.Operands),
			after:  strings.TrimSpace(newPred + " " + orig.Opcode + " " + newOperands),
			fn:     cp,
		})
	}

	for idx, in := range fn.Instructions {
		if !live[idx] {
			continue
		}
		op := in.Opcode
		base := BaseOpcode(op)
		ops := splitOperands(in.Operands)

		// Decoded multi-word source register check on binary-encoded instructions:
		// clobbering the high word R(k+1) of a 2- or 4-register source operand must
		// never compare Equal.
		if sm != "" && in.Encoding.Present() {
			if dec, err := Decode(sm, in.Encoding.Bytes()); err == nil && len(dec.Operands) == len(ops) {
				for oi, dop := range dec.Operands {
					if dop.Role == OperandUse && dop.HasReg && dop.Width >= 2 {
						o := parseOperand(ops[oi])
						if strings.HasPrefix(o.core, "R") && o.core != "RZ" && o.prefix == "" {
							if regNum, err := strconv.Atoi(o.core[1:]); err == nil && regNum+1 < 255 {
								cp := cloneFunction(fn)
								hiReg := fmt.Sprintf("R%d", regNum+1)
								ins := make([]Instruction, 0, len(cp.Instructions)+1)
								ins = append(ins, cp.Instructions[:idx]...)
								ins = append(ins, Instruction{
									Opcode:   "MOV",
									Operands: hiReg + ", 0x13579bdf",
								})
								ins = append(ins, cp.Instructions[idx:]...)
								// Only use straight-line functions without relative branch targets
								// when inserting an instruction shifts PCs, or keep original PCs
								// and place the clobber at in.Address - 4 when gap permits.
								if !hasBranchTargets(fn) {
									for k := range ins {
										ins[k].Address = uint64(k) * 0x10
									}
									cp.Instructions = ins
									out = append(out, operandMutation{
										kind:   "wide_hi_reg",
										addr:   in.Address,
										before: op + " " + in.Operands,
										after:  "MOV " + hiReg + ", 0x13579bdf; " + op + " " + in.Operands,
										fn:     cp,
									})
								}
							}
						}
					}
				}
			}
		}

		switch base {
		case "BRA":
			if strings.HasPrefix(in.Predicate, "@") && in.Predicate != "@PT" && in.Predicate != "@UPT" && in.Predicate != "@!PT" && in.Predicate != "@!UPT" {
				var flipped string
				if strings.HasPrefix(in.Predicate, "@!") {
					flipped = "@" + in.Predicate[2:]
				} else {
					flipped = "@!" + in.Predicate[1:]
				}
				emitEdit(idx, "bra_pred", flipped, in.Operands)
			}

		case "LDG", "LDS", "LDL":
			if len(ops) >= 2 {
				if m := mutateBracketOffset(ops[1]); m != ops[1] {
					cpOps := append([]string(nil), ops...)
					cpOps[1] = m
					emitEdit(idx, "load_offset", in.Predicate, strings.Join(cpOps, ", "))
				}
			}

		case "STG", "STS", "STL", "RED", "ATOM", "ATOMG", "ATOMS":
			if len(ops) >= 2 {
				for oi := range ops {
					if m := mutateBracketOffset(ops[oi]); m != ops[oi] {
						cpOps := append([]string(nil), ops...)
						cpOps[oi] = m
						emitEdit(idx, "store_offset", in.Predicate, strings.Join(cpOps, ", "))
						break
					}
				}
			}

		case "LDC", "ULDC":
			if len(ops) == 2 && !strings.Contains(ops[1], "[0x28]") {
				if m := cbankOffRE.ReplaceAllStringFunc(ops[1], func(s string) string {
					sub := cbankOffRE.FindStringSubmatch(s)
					v, err := strconv.ParseUint(sub[2], 16, 32)
					if err != nil {
						return s
					}
					return fmt.Sprintf("%s0x%x%s", sub[1], (v+0x40)&0xfff, sub[3])
				}); m != ops[1] {
					emitEdit(idx, "ldc_offset", in.Predicate, ops[0]+", "+m)
				}
			}

		case "FADD", "FMUL", "FFMA", "FSETP":
			// Immediate tweak if a float literal is present.
			mutImm := false
			for oi := 1; oi < len(ops); oi++ {
				tok := strings.TrimSpace(ops[oi])
				if isFloatLiteral(tok) && !hasZeroMulOperand(base, ops) {
					f, err := strconv.ParseFloat(tok, 64)
					if err == nil {
						cpOps := append([]string(nil), ops...)
						cpOps[oi] = strconv.FormatFloat(f*1.5+1.0, 'g', 9, 64)
						emitEdit(idx, "fp_imm", in.Predicate, strings.Join(cpOps, ", "))
						mutImm = true
						break
					}
				}
			}
			if !mutImm && base != "FSETP" && !hasZeroMulOperand(base, ops) {
				for oi := 1; oi < len(ops); oi++ {
					o := parseOperand(ops[oi])
					if strings.HasPrefix(o.core, "R") && o.core != "RZ" && !strings.Contains(o.prefix, "|") {
						cpOps := append([]string(nil), ops...)
						if strings.HasPrefix(ops[oi], "-") {
							cpOps[oi] = ops[oi][1:]
						} else {
							cpOps[oi] = "-" + ops[oi]
						}
						emitEdit(idx, "fp_src_neg", in.Predicate, strings.Join(cpOps, ", "))
						break
					}
				}
			}

		case "IADD3", "UIADD3":
			if len(ops) == 4 {
				for oi := 1; oi < 4; oi++ {
					if u, ok := parseHexImm(ops[oi]); ok && u != 0 {
						cpOps := append([]string(nil), ops...)
						cpOps[oi] = fmt.Sprintf("0x%x", uint32(u)^0x93579bdf)
						emitEdit(idx, "iadd3_imm", in.Predicate, strings.Join(cpOps, ", "))
						break
					}
				}
			}

		case "PRMT", "UPRMT":
			if len(ops) == 4 && ops[1] != "RZ" && ops[1] != "URZ" {
				if u, ok := parseHexImm(ops[2]); ok {
					cpOps := append([]string(nil), ops...)
					cpOps[2] = fmt.Sprintf("0x%x", (u^0x1111)&0x7777)
					emitEdit(idx, "prmt_sel", in.Predicate, strings.Join(cpOps, ", "))
				}
			}

		case "LOP3", "ULOP3":
			if len(ops) == 6 && ops[1] != "RZ" && ops[1] != "URZ" {
				if ops[4] == "0xc0" {
					if mask, ok := parseHexImm(ops[2]); ok && mask != 0 && uint32(mask) != 0xffffffff {
						cpOps := append([]string(nil), ops...)
						cpOps[4] = "0x3c"
						emitEdit(idx, "lop3_lut", in.Predicate, strings.Join(cpOps, ", "))
					}
				} else if ops[4] == "0xfc" && ops[2] != "RZ" && ops[2] != "URZ" {
					cpOps := append([]string(nil), ops...)
					cpOps[4] = "0xc0"
					emitEdit(idx, "lop3_lut", in.Predicate, strings.Join(cpOps, ", "))
				}
			}

		case "LEA", "ULEA":
			if !strings.Contains(op, ".HI") && len(ops) == 4 && ops[1] != "RZ" && ops[1] != "URZ" {
				if s, ok := parseHexImm(ops[3]); ok && s >= 1 && s <= 31 {
					cpOps := append([]string(nil), ops...)
					cpOps[3] = fmt.Sprintf("0x%x", (s%31)+1)
					emitEdit(idx, "lea_scale", in.Predicate, strings.Join(cpOps, ", "))
				}
			}
		}
	}
	return out
}

func cloneFunction(fn *Function) *Function {
	cp := *fn
	cp.Instructions = append([]Instruction(nil), fn.Instructions...)
	return &cp
}

func hasBranchTargets(fn *Function) bool {
	for _, in := range fn.Instructions {
		b := BaseOpcode(in.Opcode)
		if b == "BRA" || b == "BSSY" || b == "CALL" || b == "JMP" || b == "BRX" {
			return true
		}
	}
	return false
}

func mutateBracketOffset(op string) string {
	return bracketOffRE.ReplaceAllStringFunc(op, func(s string) string {
		sub := bracketOffRE.FindStringSubmatch(s)
		add := "+0x404"
		if sub[2] == "+0x404" {
			add = "+0x808"
		}
		return sub[1] + add + sub[3]
	})
}

func parseHexImm(s string) (uint64, bool) {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "0x") && !strings.HasPrefix(s, "0X") {
		return 0, false
	}
	u, err := strconv.ParseUint(s[2:], 16, 64)
	return u, err == nil
}

func isFloatLiteral(s string) bool {
	if s == "" || strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "-0x") {
		return false
	}
	c := s[0]
	if c == '-' {
		if len(s) < 2 {
			return false
		}
		c = s[1]
	}
	return c >= '0' && c <= '9' && (strings.Contains(s, ".") || strings.ContainsAny(s, "eE"))
}

func hasZeroMulOperand(base string, ops []string) bool {
	if base != "FMUL" && base != "FFMA" {
		return false
	}
	for i := 1; i <= 2 && i < len(ops); i++ {
		t := strings.TrimPrefix(strings.TrimSpace(ops[i]), "-")
		if t == "RZ" || t == "URZ" || t == "0" || t == "0.0" {
			return true
		}
	}
	return false
}

// liveInstructionMask conservatively identifies instructions whose output is
// read and not immediately overwritten in the same straight-line block, without
// consulting sassequiv's value graph.
func liveInstructionMask(fn *Function) []bool {
	usedAnywhere := map[string]bool{}
	branchTargets := map[uint64]bool{}

	for _, in := range fn.Instructions {
		base := BaseOpcode(in.Opcode)
		if in.Predicate != "" {
			for _, m := range mutRegTokenRE.FindAllString(in.Predicate, -1) {
				usedAnywhere[m] = true
			}
		}
		ops := splitOperands(in.Operands)
		if base == "BRA" || base == "BSSY" || base == "CALL" {
			for _, tok := range ops {
				if u, ok := parseHexImm(tok); ok {
					branchTargets[u] = true
				}
			}
		}
		dsts, srcs := destinations(base, ops)
		// Anything appearing inside brackets in dsts (e.g. store address) is a read.
		for _, tok := range ops[:len(dsts)] {
			if strings.Contains(tok, "[") {
				markReadRegs(usedAnywhere, in.Opcode, base, tok)
			}
		}
		for _, s := range srcs {
			markReadRegs(usedAnywhere, in.Opcode, base, s)
		}
	}

	out := make([]bool, len(fn.Instructions))
	for i, in := range fn.Instructions {
		if in.Predicate == "@!PT" || in.Predicate == "@!UPT" {
			continue
		}
		base := BaseOpcode(in.Opcode)
		switch base {
		case "STG", "STS", "STL", "RED", "ATOM", "ATOMG", "ATOMS":
			out[i] = true
			continue
		case "BRA":
			out[i] = in.Predicate != "" && in.Predicate != "@PT" && in.Predicate != "@UPT"
			continue
		}
		ops := splitOperands(in.Operands)
		dsts, _ := destinations(base, ops)
		if len(dsts) == 0 {
			continue
		}
		var written []string
		w := max(1, dstWidth(in.Opcode, base))
		for _, d := range dsts {
			if d.core == "PT" || d.core == "UPT" || d.core == "RZ" || d.core == "URZ" {
				continue
			}
			cw := 1
			if !isPred(d.core) {
				cw = w
			}
			written = append(written, expandRegWords(d.core, cw)...)
		}
		if len(written) == 0 {
			continue
		}
		anyLive := false
		for _, r := range written {
			if !usedAnywhere[r] {
				continue
			}
			if !killedBeforeReadInBlock(fn, i, r, branchTargets) {
				anyLive = true
				break
			}
		}
		out[i] = anyLive
	}
	return out
}

func markReadRegs(used map[string]bool, op, base, expr string) {
	for _, m := range mutRegTokenRE.FindAllString(expr, -1) {
		used[m] = true
		if strings.Contains(expr, m+".64") || strings.Contains(op, ".64") || strings.Contains(op, ".WIDE") || base == "STG" && strings.Contains(op, ".128") {
			for _, w := range expandRegWords(m, 4) {
				used[w] = true
			}
		}
	}
}

func expandRegWords(reg string, width int) []string {
	if width <= 1 {
		return []string{reg}
	}
	prefix := ""
	switch {
	case strings.HasPrefix(reg, "UR"):
		prefix = "UR"
	case strings.HasPrefix(reg, "R"):
		prefix = "R"
	default:
		return []string{reg}
	}
	n, err := strconv.Atoi(reg[len(prefix):])
	if err != nil {
		return []string{reg}
	}
	out := make([]string, 0, width)
	for k := range width {
		out = append(out, fmt.Sprintf("%s%d", prefix, n+k))
	}
	return out
}

func killedBeforeReadInBlock(fn *Function, idx int, reg string, branchTargets map[uint64]bool) bool {
	for j := idx + 1; j < len(fn.Instructions); j++ {
		in := fn.Instructions[j]
		if branchTargets[in.Address] {
			return false
		}
		if strings.Contains(in.Predicate, reg) {
			return false
		}
		base := BaseOpcode(in.Opcode)
		ops := splitOperands(in.Operands)
		dsts, srcs := destinations(base, ops)
		for _, s := range srcs {
			for _, m := range mutRegTokenRE.FindAllString(s, -1) {
				for _, exp := range expandRegWords(m, 4) {
					if exp == reg {
						return false
					}
				}
			}
		}
		if in.Predicate == "" || in.Predicate == "@PT" || in.Predicate == "@UPT" {
			w := max(1, dstWidth(in.Opcode, base))
			for _, d := range dsts {
				cw := 1
				if !isPred(d.core) {
					cw = w
				}
				for _, exp := range expandRegWords(d.core, cw) {
					if exp == reg {
						return true
					}
				}
			}
		}
		if base == "BRA" || base == "RET" || base == "EXIT" || base == "JMP" || base == "BRX" {
			return false
		}
	}
	return false
}
