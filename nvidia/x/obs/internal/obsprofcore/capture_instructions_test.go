package obsprofcore_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const tableSASS = `
	code for sm_90
		Function : kept
	.headerflags	@"EF_CUDA_SM90 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM90)"
	//## File "k.cu", line 3
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "k.cu", line 4
        /*0010*/              @P0  FFMA R5, R4, R6, R7 ;
        /*0020*/                   EXIT ;
		..........

		Function : dropped
	.headerflags	@"EF_CUDA_SM90 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM90)"
        /*0000*/                   EXIT ;
		..........
`

const imageSHA = "6a09e667bb67ae853c6ef372a54ff53a510e527f9b05688c1f83d9ab5be0cd19"

func tableCapture(t *testing.T, tableSHA, moduleSHA string) *obsprofcore.Capture {
	t.Helper()
	dis, err := sass.ParseString(tableSASS)
	if err != nil {
		t.Fatal(err)
	}
	table := obsprofcore.NewInstructionTable(tableSHA, dis, func(name string) bool { return name == "kept" })
	data, err := json.Marshal(table)
	if err != nil {
		t.Fatal(err)
	}
	c := &obsprofcore.Capture{
		Profile:         &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}}},
		Files:           map[string][]byte{"m.instructions.json": data},
		Modules:         []obsprofcore.Module{{ID: "m", ImageSHA256: moduleSHA, Code: obsprofcore.CodeFiles{Instructions: "m.instructions.json"}}},
		CodeUnavailable: map[string]string{"source": "per module", "ptx": "per module", "cubin": "per module", "sass": "per module"},
	}
	var b bytes.Buffer
	if err := obsprofcore.Write(&b, c); err != nil {
		t.Fatal(err)
	}
	got, err := obsprofcore.Read(&b)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

// TestInstructionTableRoundTrip writes a table through a capture and reads
// it back: the functions it was asked to keep, every instruction of each, at
// the same positions and offsets the disassembly gave them.
func TestInstructionTableRoundTrip(t *testing.T) {
	c := tableCapture(t, imageSHA, imageSHA)
	if c.Modules[0].ImageSHA256 != imageSHA {
		t.Errorf("module image_sha256 = %q after a round trip, want %q", c.Modules[0].ImageSHA256, imageSHA)
	}
	table, err := obsprofcore.ModuleInstructions(c, c.Modules[0])
	if err != nil {
		t.Fatal(err)
	}
	dis := table.Disassembly()
	if dis.Function("dropped") != nil {
		t.Error("table holds a function it was not asked to keep")
	}
	fn := dis.Function("kept")
	if fn == nil {
		t.Fatal("table lost the function it was asked to keep")
	}
	want := []sass.Instruction{
		{Address: 0x00, Opcode: "LDC", Operands: "R1, c[0x0][0x37c]", SourceFile: "k.cu", SourceLine: 3},
		{Address: 0x10, Predicate: "@P0", Opcode: "FFMA", Operands: "R5, R4, R6, R7", SourceFile: "k.cu", SourceLine: 4},
		{Address: 0x20, Opcode: "EXIT", SourceFile: "k.cu", SourceLine: 4},
	}
	if len(fn.Instructions) != len(want) {
		t.Fatalf("kept has %d instructions, want %d", len(fn.Instructions), len(want))
	}
	for i, w := range want {
		g := fn.Instructions[i]
		if g.Address != w.Address || g.Predicate != w.Predicate || g.Opcode != w.Opcode || g.Operands != w.Operands || g.SourceFile != w.SourceFile || g.SourceLine != w.SourceLine {
			t.Errorf("instruction %d = %#x %q %q %q %s:%d, want %#x %q %q %q %s:%d", i,
				g.Address, g.Predicate, g.Opcode, g.Operands, g.SourceFile, g.SourceLine,
				w.Address, w.Predicate, w.Opcode, w.Operands, w.SourceFile, w.SourceLine)
		}
	}
}

// TestInstructionTableNamesItsImage refuses a table made from an image other
// than the one the module loaded, and a table that names no image at all.
func TestInstructionTableNamesItsImage(t *testing.T) {
	other := strings.Repeat("0", 64)
	tests := []struct {
		name, table, module string
	}{
		{"other image", other, imageSHA},
		{"table names none", "", imageSHA},
		{"module names none", imageSHA, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := tableCapture(t, tt.table, tt.module)
			if _, err := obsprofcore.ModuleInstructions(c, c.Modules[0]); err == nil {
				t.Errorf("table for image %q accepted for a module that loaded %q", tt.table, tt.module)
			}
		})
	}
}

// TestInstructionsRoleMustResolve rejects a capture whose module names an
// instruction table the capture does not carry.
func TestInstructionsRoleMustResolve(t *testing.T) {
	var b bytes.Buffer
	err := obsprofcore.Write(&b, &obsprofcore.Capture{
		Profile:         &profile.Profile{SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}}},
		Files:           map[string][]byte{"present.json": []byte("{}")},
		Modules:         []obsprofcore.Module{{ID: "m", Code: obsprofcore.CodeFiles{Instructions: "absent.json"}}},
		CodeUnavailable: map[string]string{"source": "per module", "ptx": "per module", "cubin": "per module", "sass": "per module"},
	})
	if err == nil || !strings.Contains(err.Error(), "instructions") {
		t.Errorf("Write = %v, want an error naming the instructions role", err)
	}
}

func ExampleNewInstructionTable() {
	dis, err := sass.ParseString(tableSASS)
	if err != nil {
		panic(err)
	}
	table := obsprofcore.NewInstructionTable(imageSHA, dis, func(name string) bool { return name == "kept" })
	for _, in := range table.Disassembly().Function("kept").Instructions {
		fmt.Printf("%#04x %s %s:%d\n", in.Address, in.Opcode, in.SourceFile, in.SourceLine)
	}
	// Output:
	// 0x0000 LDC k.cu:3
	// 0x0010 FFMA k.cu:4
	// 0x0020 EXIT k.cu:4
}
