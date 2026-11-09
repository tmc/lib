package cudaptx

import (
	"bufio"
	"os"
	"strings"
	"testing"
)

// These examples conflict with the same section's syntax, rather than missing
// a qualifier in the vocabulary. Keep the exact opcode and reason visible.
var specExampleErrata = map[string]string{
	"add.lo.s32":                     "add syntax has no .lo modifier; loc_intermediate example uses a multiply-only qualifier",
	"atom.global.v4.b16x2.min.noftz": "packed_type permits .f16x2/.bf16x2, not .b16x2",
	"red.global.acquire.sys.add.u32": "red permits .relaxed/.release, not .acquire",
	"tcgen05.mma.cta_group.kind":     "sync prose example leaves .cta_group/.kind grammar variables unexpanded",
	"vset4.u32.u32.ne.max":           "vset4 syntax and semantics support merge or .add, not .max",

	"bfe.b32":                       "bfe syntax permits .s32/.u32/.s64/.u64, not .b32",
	"cvt.rz.relu.satfinite.bf16.f3": "source example truncates .f32 to .f3",
	"tcgen05.mma.sp.cta_group::1.kind::mxf8f6f4.collector::a:fill": "collector fields use ::fill, not :fill",
}

func TestSpecExampleVocabulary(t *testing.T) {
	f, err := os.Open("testdata/ptx95-examples.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	seen := make(map[string]bool)
	qualified := 0
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "#") || line == "" {
			continue
		}
		anchor, op, ok := strings.Cut(line, "\t")
		if !ok {
			t.Fatalf("malformed oracle row %q", line)
		}
		if seen[op] {
			t.Fatalf("duplicate example opcode %s", op)
		}
		seen[op] = true
		if strings.Contains(op, ".") {
			qualified++
		}
		mnemonic, _, _ := strings.Cut(op, ".")
		err := auditInstruction(Instruction{Mnemonic: mnemonic, Opcode: op})
		if reason, skip := specExampleErrata[op]; skip {
			if err == nil {
				t.Errorf("obsolete erratum %s: %s", op, reason)
			}
			t.Logf("source erratum %s#%s: %s", op, anchor, reason)
			continue
		}
		if err != nil {
			t.Errorf("spec Examples #%s: %v", anchor, err)
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if qualified != 832 || len(seen) != 840 {
		t.Errorf("oracle covers %d qualified/%d total opcodes, want 832/840", qualified, len(seen))
	}
	for op := range specExampleErrata {
		if !seen[op] {
			t.Errorf("erratum not in oracle: %s", op)
		}
	}
}
