package hotcold_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/hotcold"
)

// harness reads the recorded cubin and its listing.
func harness(t testing.TB) ([]byte, *sass.Disassembly) {
	t.Helper()
	h, err := os.ReadFile("testdata/hotcold.sm_121a.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(h)), ""))
	if err != nil {
		t.Fatal(err)
	}
	l, err := os.ReadFile("testdata/hotcold.sm_121a.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(l))
	if err != nil {
		t.Fatal(err)
	}
	return cubin, d
}

// target returns the instruction under test in kernel: the only one with
// opcode op.
func target(t testing.TB, d *sass.Disassembly, kernel, op string) sass.Instruction {
	t.Helper()
	fn := d.Function(kernel)
	if fn == nil {
		t.Fatalf("no function %s", kernel)
	}
	var found []sass.Instruction
	for _, in := range fn.Instructions {
		if in.Opcode == op {
			found = append(found, in)
		}
	}
	if len(found) != 1 {
		t.Fatalf("%s: %d instructions %s, want 1", kernel, len(found), op)
	}
	return found[0]
}

var experiments = []struct{ kernel, op string }{
	{"hotcold_rsq", "MUFU.RSQ"},
	{"hotcold_imad", "IMAD"},
}

// TestHarnessPlacement requires every harness kernel's timer reads to bracket
// their work, by the rules of sass.CheckTimers.
func TestHarnessPlacement(t *testing.T) {
	_, d := harness(t)
	for _, name := range []string{"hotcold_rsq", "hotcold_imad", "rsq_chain1", "rsq_chain33"} {
		r := sass.CheckTimers(d.Function(name), sass.SM121a)
		if !r.Checked() || len(r.Violations) > 0 || r.ClockReads != 2 {
			t.Errorf("%s: checked=%v clock reads=%d unchecked=%q violations=%+v", name, r.Checked(), r.ClockReads, r.Unchecked, r.Violations)
		}
	}
}

// TestCanaryInPlace requires the instruction under test to write the
// register it reads first, so the cold kernel's output is a known input.
func TestCanaryInPlace(t *testing.T) {
	_, d := harness(t)
	for _, e := range experiments {
		x := target(t, d, e.kernel, e.op)
		ops := strings.Split(x.Operands, ",")
		dst := strings.TrimSpace(ops[0])
		i := 1 // MUFU.RSQ Rd, Ra
		if e.op == "IMAD" {
			i = 2 // IMAD Rd, Ra, Rb, Rc: the cold output is Rb ^ c
		}
		if src := strings.TrimSpace(ops[i]); src != dst {
			t.Errorf("%s: %s %s writes %s, not its canary source %s", e.kernel, x.Opcode, x.Operands, dst, src)
		}
	}
}

func TestColdPlan(t *testing.T) {
	_, d := harness(t)
	for _, e := range experiments {
		x := target(t, d, e.kernel, e.op)
		before, err := sass.DecodeControl(x.Encoding, sass.SM121a)
		if err != nil {
			t.Fatal(err)
		}
		for _, stall := range []int{hotcold.KeepStall, 1} {
			p, err := hotcold.ColdPlan(d.Function(e.kernel), x.Address, stall)
			if err != nil {
				t.Fatalf("%s stall %d: %v", e.kernel, stall, err)
			}
			c, err := sass.DecodeControl(p.After, sass.SM121a)
			if err != nil {
				t.Fatal(err)
			}
			want := before
			want.WriteBarrier, want.ReadBarrier, want.Reuse = sass.NoBarrier, sass.NoBarrier, 0
			if stall != hotcold.KeepStall {
				want.Stall = uint8(stall)
			}
			if c != want || p.Before != x.Encoding || p.FormTo != "NOP" {
				t.Errorf("%s stall %d: control %v, want %v (before %v)", e.kernel, stall, c, want, before)
			}
		}
	}
}

func TestColdPlanRefuses(t *testing.T) {
	_, d := harness(t)
	fn := d.Function("hotcold_rsq")
	for _, op := range []string{"BAR.SYNC.DEFER_BLOCKING", "STG.E", "CS2R", "CS2UR", "EXIT", "BSYNC.RECONVERGENT"} {
		for _, in := range fn.Instructions {
			if in.Opcode != op {
				continue
			}
			if _, err := hotcold.ColdPlan(fn, in.Address, hotcold.KeepStall); err == nil {
				t.Errorf("ColdPlan accepted %s %s at %#x", in.Opcode, in.Operands, in.Address)
			}
			break
		}
	}
	if _, err := hotcold.ColdPlan(fn, 0x8, hotcold.KeepStall); err == nil {
		t.Error("ColdPlan accepted an address with no instruction")
	}
}

// TestCheckMutationRefuses records why ColdPlan exists: the semantic patch
// gate refuses the replacement. On this fixture it stops at its first gate,
// since MUFU is outside the forms it can re-encode; were it covered, the
// dropped definition of a register the FADD reads would stop it later.
func TestCheckMutationRefuses(t *testing.T) {
	_, d := harness(t)
	fn := d.Function("hotcold_rsq")
	x := target(t, d, "hotcold_rsq", "MUFU.RSQ")
	for i, in := range fn.Instructions {
		if in.Address != x.Address {
			continue
		}
		_, err := sass.CheckMutation(fn, sass.SM121a, sass.Mutation{Index: i, Replacement: sass.Instruction{Opcode: "NOP"}}, sass.LiveSet{})
		if err == nil {
			t.Fatal("CheckMutation accepted replacing the consumed MUFU.RSQ with a NOP")
		}
		t.Logf("refused: %v", err)
	}
}

func TestVariants(t *testing.T) {
	cubin, d := harness(t)
	if secs, err := elfinspect.DetectCapmerc(bytes.NewReader(cubin)); err != nil || len(secs) == 0 {
		t.Fatalf("recorded cubin has %d capmerc sections (%v); the strip is untested", len(secs), err)
	}
	for _, e := range experiments {
		x := target(t, d, e.kernel, e.op)
		p, err := hotcold.ColdPlan(d.Function(e.kernel), x.Address, hotcold.KeepStall)
		if err != nil {
			t.Fatal(err)
		}
		hot, cold, err := hotcold.Variants(cubin, p)
		if err != nil {
			t.Fatalf("%s: %v", e.kernel, err)
		}
		if secs, _ := elfinspect.DetectCapmerc(bytes.NewReader(hot)); len(secs) != 0 {
			t.Errorf("%s: hot image keeps %d capmerc sections", e.kernel, len(secs))
		}
		n := 0
		for i := range hot {
			if hot[i] != cold.Bytes[i] {
				n++
			}
		}
		if n == 0 || n > 16 {
			t.Errorf("%s: hot and cold differ in %d bytes", e.kernel, n)
		}

		// Without the strip, the cold image keeps a stale mirror and the
		// load gate refuses it.
		im, err := sass.OpenCubin(cubin)
		if err != nil {
			t.Fatal(err)
		}
		unstripped, err := im.Apply(p.Function, []sass.MutationPlan{p})
		if err != nil {
			t.Fatal(err)
		}
		if err := unstripped.Loadable(); !errors.Is(err, sass.ErrMirroredText) {
			t.Errorf("%s: unstripped Loadable = %v, want ErrMirroredText", e.kernel, err)
		}
	}
}
