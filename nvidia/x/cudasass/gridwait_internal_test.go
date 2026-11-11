package cudasass

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// checkControl checks spellings m against the disassembly of the control
// kernel testdata/mnemonics/probe.cu: each spelling must match an
// instruction of mnemonic_probe, and LoadsBeforeWait must find exactly the
// probe's one load before the wait, which is not the non-coherent load.
func checkControl(listing string, m Mnemonics) error {
	d, err := ParseString(listing)
	if err != nil {
		return err
	}
	fn := d.Function("mnemonic_probe")
	if fn == nil {
		return fmt.Errorf("no mnemonic_probe function")
	}
	for _, sp := range []struct{ what, spelling string }{
		{"wait", m.Wait}, {"trigger", m.Trigger}, {"non-coherent load", m.NCLoad},
	} {
		n := 0
		for _, inst := range fn.Instructions {
			if Matches(inst.Opcode, sp.spelling) {
				n++
			}
		}
		if n == 0 {
			return fmt.Errorf("%s spelling %q matches no instruction", sp.what, sp.spelling)
		}
	}
	g, err := NewCFG(fn)
	if err != nil {
		return err
	}
	loads, err := g.LoadsBeforeWait(m)
	if err != nil {
		return err
	}
	if len(loads) != 1 || Matches(loads[0].Opcode, m.NCLoad) {
		return fmt.Errorf("loads before the wait = %v, want the one coherent load of meta", loads)
	}
	return nil
}

// TestMnemonicControls checks every table entry against its recorded
// control, and requires a table entry for every recorded control.
func TestMnemonicControls(t *testing.T) {
	files, err := filepath.Glob("testdata/mnemonics/*.sass")
	if err != nil {
		t.Fatal(err)
	}
	recorded := map[Arch]bool{}
	for _, f := range files {
		arch := Arch(strings.TrimSuffix(filepath.Base(f), ".sass"))
		recorded[arch] = true
		m, ok := mnemonics[arch]
		if !ok {
			t.Errorf("%s: control recorded but no table entry", arch)
			continue
		}
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if err := checkControl(string(b), m); err != nil {
			t.Errorf("%s: %v", arch, err)
		}
	}
	for arch := range mnemonics {
		if !recorded[arch] {
			t.Errorf("%s: table entry without a recorded control", arch)
		}
		if _, err := MnemonicsFor(arch); err != nil {
			t.Errorf("MnemonicsFor(%s): %v", arch, err)
		}
	}
	if len(recorded) == 0 {
		t.Error("no mnemonic controls recorded")
	}
	for _, arch := range []Arch{"sm_80", "sm_90", "sm_100a", "sm_103a", "sm_120a", SM121a} {
		if _, err := MnemonicsFor(arch); recorded[arch] != (err == nil) {
			t.Errorf("MnemonicsFor(%s): err = %v with a control recorded: %v", arch, err, recorded[arch])
		}
	}
	t.Logf("%d architectures have recorded controls", len(recorded))
}

// probeListing is the shape of mnemonic_probe compiled for a made-up
// architecture whose wait is WAITX, trigger TRIGX and non-coherent load
// LDG.E.NCX. It is the positive control for checkControl itself.
const probeListing = `.section .text.mnemonic_probe,"ax",@progbits
.text.mnemonic_probe:
        /*0000*/ S2R R0, SR_TID.X ;
        /*0010*/ LDG.E R2, desc[UR4][R2.64] ;
        /*0020*/ WAITX ;
        /*0030*/ LDG.E.NCX R5, desc[UR4][R4.64] ;
        /*0040*/ STG.E desc[UR4][R6.64], R5 ;
        /*0050*/ TRIGX ;
        /*0060*/ EXIT ;
`

func TestMnemonicControlCheck(t *testing.T) {
	good := Mnemonics{Arch: "test", Wait: "WAITX", Trigger: "TRIGX", NCLoad: "LDG.E.NCX"}
	if err := checkControl(probeListing, good); err != nil {
		t.Fatalf("correct spellings: %v", err)
	}
	for _, bad := range []Mnemonics{
		{Wait: "GRIDDEPCONTROL", Trigger: "TRIGX", NCLoad: "LDG.E.NCX"},
		{Wait: "WAITX", Trigger: "PREEXIT", NCLoad: "LDG.E.NCX"},
		{Wait: "WAITX", Trigger: "TRIGX", NCLoad: "LDG.E.CONSTANT"},
	} {
		if err := checkControl(probeListing, bad); err == nil {
			t.Errorf("spellings %+v passed a control they do not match", bad)
		}
	}
	// A probe whose non-coherent load ran before the wait fails too.
	early := strings.NewReplacer(
		"/*0020*/ WAITX", "/*0020*/ NOP",
		"/*0040*/ STG.E", "/*0040*/ WAITX ;\n        /*0050*/ STG.E",
		"/*0050*/ TRIGX", "/*0060*/ TRIGX",
		"/*0060*/ EXIT", "/*0070*/ EXIT",
	).Replace(probeListing)
	if err := checkControl(early, good); err == nil {
		t.Errorf("a probe with its non-coherent load before the wait passed:\n%s", early)
	}
}
