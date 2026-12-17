package sass_test

import (
	"bufio"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// wideFixtures are nvdisasm --print-life-ranges --life-range-mode wide
// listings, each with the number of instructions whose DefsUses
// TestDefsUsesAgreesWithWideLifeRanges compares, so that a parse that lost
// some cannot pass by comparing fewer.
var wideFixtures = []struct {
	path     string
	compared int
}{
	// testdata/liverange/defsuses.cu, recorded by gen.sh with nvdisasm 13.5.
	{"testdata/liverange/defsuses.sm_90.wide.sass", 861},
	{"testdata/liverange/defsuses.sm_121a.wide.sass", 814},
	// BatchArgmax from a Llama-3.2-1B serving capture; see testdata/README.md.
	{"testdata/liverange/batchargmax.sm_121a.wide.sass", 94},
	// testdata/liverange/convert.cu, recorded by gen.sh with nvdisasm 13.5,
	// the last with -ftz=true.
	{"testdata/liverange/convert.sm_90.wide.sass", 890},
	{"testdata/liverange/convert.sm_121a.wide.sass", 994},
	{"testdata/liverange/convert.sm_121a.ftz.wide.sass", 997},
	// testdata/liverange/f2i64.cu, recorded the same way.
	{"testdata/liverange/f2i64.sm_90.wide.sass", 38},
	{"testdata/liverange/f2i64.sm_121a.wide.sass", 35},
	// testdata/tcgen05.cta1.sm_100a.ptx assembled by ptxas
	// 13.5; see testdata/README.md. It holds R2UR and WARPSYNC.ALL.
	{"testdata/liverange/tcgen05.cta1.sm_100a.wide.sass", 107},
	// testdata/liverange/mma.cu, recorded by gen.sh with nvdisasm 13.5:
	// a TMA load, mbarrier waits, ldmatrix and mma.sync.
	{"testdata/liverange/mma.sm_121a.wide.sass", 199},
	// Signed-byte MMA, a packed half product and a uniform conversion.
	{"testdata/liverange/bytes.sm_121a.wide.sass", 69},
}

// TestDefsUsesAgreesWithWideLifeRanges checks DefsUses instruction by
// instruction against nvdisasm's wide life ranges, which mark, for each
// register an instruction touches, whether it reads it (v), writes it (^)
// or both (x). Every instruction DefsUses covers must define and use
// exactly the registers nvdisasm marks, except CALL, whose marks follow
// the calling convention rather than the callee: nvdisasm marks every
// caller-saved register as written.
//
// Each opcode added to the covered subset with this witness, and each
// form of an older opcode corrected by it, must be compared at least
// once, so that a fixture that stops exercising it fails instead of
// passing vacuously.
func TestDefsUsesAgreesWithWideLifeRanges(t *testing.T) {
	seen := map[string]int{}
	for _, fx := range wideFixtures {
		t.Run(fx.path[strings.LastIndexByte(fx.path, '/')+1:], func(t *testing.T) {
			data, err := os.ReadFile(fx.path)
			if err != nil {
				t.Fatal(err)
			}
			d, err := sass.ParseString(string(data))
			if err != nil {
				t.Fatal(err)
			}
			marks, err := parseWideLifeRanges(string(data))
			if err != nil {
				t.Fatal(err)
			}
			compared := 0
			for _, fn := range d.Functions {
				for _, inst := range fn.Instructions {
					base := sass.BaseOpcode(inst.Opcode)
					defs, uses, ok := sass.DefsUses(inst)
					if !ok || base == "CALL" {
						continue
					}
					m, ok := marks[wideKey{fn.Name, inst.Address}]
					if !ok {
						t.Errorf("%s %#x %s: no life-range row", fn.Name, inst.Address, inst.Opcode)
						continue
					}
					compared++
					seen[base]++
					for _, f := range wideForms {
						if f.re.MatchString(inst.Opcode + " " + inst.Operands) {
							seen[f.name]++
						}
					}
					if base == "P2R" {
						// nvdisasm omits PR reads too. Check the use named
						// by this fixture's single-bit mask separately.
						if inst.Predicate != "" || !strings.HasSuffix(inst.Operands, ", PR, RZ, 0x1") || !slices.Equal(registerNames(uses), []string{"P0"}) {
							t.Fatalf("%s %s: got uses %v, want P0", inst.Opcode, inst.Operands, uses)
						}
						uses = nil
					}
					if base == "R2P" {
						// nvdisasm marks no write through PR; see
						// TestR2PDefinesItsMaskPredicates.
						defs = nil
					}
					if got, want := registerNames(defs), m.defs; !slices.Equal(got, want) {
						t.Errorf("%s %#x %s %s %s: defs %v, nvdisasm %v", fn.Name, inst.Address, inst.Predicate, inst.Opcode, inst.Operands, got, want)
					}
					if got, want := registerNames(uses), m.uses; !slices.Equal(got, want) {
						t.Errorf("%s %#x %s %s %s: uses %v, nvdisasm %v", fn.Name, inst.Address, inst.Predicate, inst.Opcode, inst.Operands, got, want)
					}
				}
			}
			if compared != fx.compared {
				t.Errorf("compared %d instructions, want %d", compared, fx.compared)
			}
		})
	}
	for _, op := range []string{"LEA", "ULEA", "FSETP", "FSEL", "FMNMX", "MUFU", "FCHK", "HADD2", "VIMNMX", "IMNMX", "USHF", "R2UR", "WARPSYNC", "BREAK", "RET", "USEL", "F2FP", "F2F", "F2I", "I2F", "I2FP", "FRND", "IABS", "FLO", "BREV", "UFLO", "IDP4A", "VOTE", "MATCH", "REDUX", "ATOMS", "LDGSTS", "LDGDEPBAR", "DEPBAR", "ENDCOLLECTIVE", "P2R", "R2P", "IMMA", "HMUL2", "UI2FP", "CGAERRBAR", "VOTEU", "UPOPC", "HMMA", "OMMA", "LDSM", "UTMALDG", "UTMACCTL", "SYNCS", "FENCE", "ACQBULK", "PREEXIT", "ELECT"} {
		if seen[op] == 0 {
			t.Errorf("no fixture compares %s", op)
		}
	}
	for _, f := range wideForms {
		if seen[f.name] == 0 {
			t.Errorf("no fixture compares %s", f.name)
		}
	}
}

// wideForms are instruction forms whose operand widths or carry-outs
// DefsUses once got wrong, each matched against "opcode operands".
var wideForms = []struct {
	name string
	re   *regexp.Regexp
}{
	{"IADD with a carry-out", regexp.MustCompile(`^IADD R\d+, P\d,`)},
	{"IMAD.WIDE.U32 with a carry-out", regexp.MustCompile(`^IMAD\.WIDE\.U32 R\d+, P\d,`)},
	{"IMAD.HI.U32 with a carry-out", regexp.MustCompile(`^IMAD\.HI\.U32 R\d+, P\d,`)},
	{"IMAD.HI.U32 without a carry-out", regexp.MustCompile(`^IMAD\.HI\.U32 R\d+, R\d+, R\d+, R\d+$`)},
	{"SEL.64", regexp.MustCompile(`^SEL\.64 `)},
	{"USEL.64", regexp.MustCompile(`^USEL\.64 `)},
	{"WARPSYNC.COLLECTIVE", regexp.MustCompile(`^WARPSYNC\.COLLECTIVE `)},
	{"I2F.F64.S64", regexp.MustCompile(`^I2F\.F64\.S64 `)},
	{"F2I.U64.TRUNC", regexp.MustCompile(`^F2I\.U64\.TRUNC `)},
	{"F2I.S64.TRUNC", regexp.MustCompile(`^F2I\.S64\.TRUNC `)},
	{"HMMA.1688.F32.TF32", regexp.MustCompile(`^HMMA\.1688\.F32\.TF32 `)},
	{"UTMALDG.2D", regexp.MustCompile(`^UTMALDG\.2D `)},
	{"UTMALDG.3D", regexp.MustCompile(`^UTMALDG\.3D `)},
	{"LDSM.16.MT88.4", regexp.MustCompile(`^LDSM\.16\.MT88\.4 `)},
	{"SYNCS.PHASECHK.TRANS64.TRYWAIT", regexp.MustCompile(`^SYNCS\.PHASECHK\.TRANS64\.TRYWAIT `)},
	{"SYNCS.EXCH.64", regexp.MustCompile(`^SYNCS\.EXCH\.64 `)},
	{"LDGSTS.E.LTC128B.64", regexp.MustCompile(`^LDGSTS\.E\.LTC128B\.64 `)},
}

type wideKey struct {
	fn   string
	addr uint64
}

type wideMarks struct{ defs, uses []string }

var (
	wideSection = regexp.MustCompile(`^\s*\.section\s+\.text\.([^,]+),`)
	wideInst    = regexp.MustCompile(`^\s+/\*([0-9a-f]+)\*/`)
	wideNumber  = regexp.MustCompile(`\d+`)
)

// parseWideLifeRanges returns the registers nvdisasm marks as defined and
// used at each instruction of a wide life-range listing. Each function's
// table opens with a header naming one column per register, in four
// cells: GPR, PRED, UGPR and UPRED; a register's column is that of the
// last digit of its number.
func parseWideLifeRanges(listing string) (map[wideKey]wideMarks, error) {
	out := make(map[wideKey]wideMarks)
	var fn string
	var cols map[int]string
	var headerClasses []string
	sc := bufio.NewScanner(strings.NewReader(listing))
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if m := wideSection.FindStringSubmatch(line); m != nil {
			fn, cols, headerClasses = m[1], nil, nil
			continue
		}
		at := strings.Index(line, "//")
		if at < 0 {
			continue
		}
		table := line[at:]
		if cols == nil && (strings.Contains(table, "GPR") || strings.Contains(table, "PRED")) {
			headerClasses = nil
			for _, cell := range strings.Split(table, "|") {
				switch strings.TrimSpace(cell) {
				case "GPR":
					headerClasses = append(headerClasses, "R")
				case "PRED":
					headerClasses = append(headerClasses, "P")
				case "UGPR":
					headerClasses = append(headerClasses, "UR")
				case "UPRED":
					headerClasses = append(headerClasses, "UP")
				}
			}
			continue
		}
		if strings.Contains(table, "#") && wideNumber.MatchString(table) && !strings.Contains(table, "GPR") && cols == nil {
			cols = make(map[int]string)
			classes := headerClasses
			if len(classes) == 0 {
				classes = []string{"R", "P", "UR", "UP"}
			}
			pos := at
			for _, cell := range strings.Split(table, "|") {
				if strings.Contains(cell, "#") && len(classes) > 0 {
					for _, loc := range wideNumber.FindAllStringIndex(cell, -1) {
						cols[pos+loc[1]-1] = classes[0] + cell[loc[0]:loc[1]]
					}
					classes = classes[1:]
				}
				pos += len(cell) + 1
			}
			continue
		}
		m := wideInst.FindStringSubmatch(line[:at])
		if m == nil || cols == nil {
			continue
		}
		addr, err := strconv.ParseUint(m[1], 16, 64)
		if err != nil {
			return nil, err
		}
		var w wideMarks
		for c, reg := range cols {
			if c >= len(line) {
				continue
			}
			switch line[c] {
			case '^':
				w.defs = append(w.defs, reg)
			case 'v':
				w.uses = append(w.uses, reg)
			case 'x':
				w.defs = append(w.defs, reg)
				w.uses = append(w.uses, reg)
			}
		}
		slices.Sort(w.defs)
		slices.Sort(w.uses)
		out[wideKey{fn, addr}] = w
	}
	return out, sc.Err()
}

// registerNames returns the sorted, distinct names of regs, as nvdisasm's
// table heads its columns.
func registerNames(regs []sass.Register) []string {
	var out []string
	for _, r := range regs {
		out = append(out, r.String())
	}
	slices.Sort(out)
	return slices.Compact(out)
}

// TestR2PDefinesItsMaskPredicates checks R2P PR, Ra, mask, whose writes
// nvdisasm's wide life ranges do not mark, against how ptxas uses it in
// convert.cu's bits_probe: each predicate DefsUses says it defines is read
// later in the block before anything else defines it, and each predicate it
// does not define is defined again before it is read, or not read.
func TestR2PDefinesItsMaskPredicates(t *testing.T) {
	seen := 0
	for _, path := range []string{"testdata/liverange/convert.sm_90.wide.sass", "testdata/liverange/convert.sm_121a.wide.sass"} {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		d, err := sass.ParseString(string(data))
		if err != nil {
			t.Fatal(err)
		}
		for _, b := range sass.BasicBlocks(d.Function("bits_probe")) {
			for n, inst := range b.Instructions {
				if sass.BaseOpcode(inst.Opcode) != "R2P" {
					continue
				}
				seen++
				defs, _, ok := sass.DefsUses(inst)
				if !ok {
					t.Fatalf("%s %#x: R2P outside the covered subset", path, inst.Address)
				}
				for k := range 7 {
					p := sass.Register{Class: sass.Pred, Num: k}
					read := readBeforeDefined(b.Instructions[n+1:], p)
					if want := slices.Contains(defs, p); read != want {
						t.Errorf("%s %#x %s %s: P%d read before redefined = %v, DefsUses defines it = %v", path, inst.Address, inst.Opcode, inst.Operands, k, read, want)
					}
				}
			}
		}
	}
	if seen != 2 {
		t.Errorf("checked %d R2P instructions, want 2", seen)
	}
}

// readBeforeDefined reports whether insts read r before one defines it.
func readBeforeDefined(insts []sass.Instruction, r sass.Register) bool {
	for _, inst := range insts {
		defs, uses, ok := sass.DefsUses(inst)
		if !ok {
			return false
		}
		if slices.Contains(uses, r) {
			return true
		}
		if slices.Contains(defs, r) {
			return false
		}
	}
	return false
}

// TestCGAERRBAROrdersMemory checks that CGAERRBAR, which __threadfence
// lowers to after MEMBAR.SC.GPU and ERRBAR, keeps a fence edge from every
// load or store before it in its block and to every one after, in
// convert.cu's fence_probe, so that no reordering moves memory across it.
func TestCGAERRBAROrdersMemory(t *testing.T) {
	data, err := os.ReadFile("testdata/liverange/convert.sm_121a.wide.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(data))
	if err != nil {
		t.Fatal(err)
	}
	seen, edges := 0, 0
	for _, b := range sass.BasicBlocks(d.Function("fence_probe")) {
		deps, err := sass.Dependencies(b, sass.SM121a)
		if err != nil {
			continue
		}
		for n, inst := range b.Instructions {
			if inst.Opcode != "CGAERRBAR" {
				continue
			}
			seen++
			for m, other := range b.Instructions {
				c, ok := sass.Classify(other.Opcode)
				if m == n || !ok || !(c.Loads || c.Stores) {
					continue
				}
				from, to := min(m, n), max(m, n)
				if !slices.ContainsFunc(deps, func(e sass.Edge) bool {
					return e.From == from && e.To == to && e.Kind == sass.Fence
				}) {
					t.Errorf("%#x %s %s: no fence edge with CGAERRBAR at %#x", other.Address, other.Opcode, other.Operands, inst.Address)
				}
				edges++
			}
		}
	}
	if seen == 0 || edges == 0 {
		t.Errorf("checked %d CGAERRBAR against %d memory instructions, want both nonzero", seen, edges)
	}
}
