package cudasass

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/internal/cudatool"
)

// This is only an ELF header fixture, not executable GPU code.
func testCUBIN() []byte { return testCUBINVersion(1) }

// testCUBINVersion writes version into e_version, which nvcc uses for its own
// toolkit version rather than EV_CURRENT: a 12.6 cubin carries 126.
func testCUBINVersion(version uint32) []byte {
	b := make([]byte, 64)
	copy(b, "\x7fELF\x02\x01\x01")
	binary.LittleEndian.PutUint16(b[16:], 2)
	binary.LittleEndian.PutUint16(b[18:], 190)
	binary.LittleEndian.PutUint32(b[20:], version)
	binary.LittleEndian.PutUint16(b[52:], 64)
	return b
}

func TestCheckCUBIN(t *testing.T) {
	elf32 := func() []byte {
		b := testCUBINVersion(126)[:52]
		b[4] = 1 // ELFCLASS32
		return b
	}
	tests := []struct {
		name  string
		cubin []byte
		want  string
	}{
		{"current version", testCUBIN(), ""},
		{"toolkit 12.6 version", testCUBINVersion(126), ""},
		{"toolkit 12.0 version", testCUBINVersion(120), ""},
		{"32-bit", elf32(), ""},
		{"nil", nil, "not an ELF image"},
		{"short", testCUBIN()[:51], "not an ELF image"},
		{"not ELF", append([]byte("not elf"), make([]byte, 57)...), "not an ELF image"},
		{"truncated 64-bit", testCUBIN()[:63], "truncated 64-bit ELF header"},
		{"bad class", func() []byte { b := testCUBIN(); b[4] = 9; return b }(), "ELF class is ELFCLASS64+7"},
		{"big endian", func() []byte { b := testCUBIN(); b[5] = 2; return b }(), "ELF data encoding is ELFDATA2MSB"},
		{"x86 machine", func() []byte { b := testCUBIN(); b[18] = 62; return b }(), "cubin machine is EM_X86_64"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := checkCUBIN(tt.cubin)
			switch {
			case tt.want == "" && err != nil:
				t.Fatalf("rejected: %v", err)
			case tt.want != "" && err == nil:
				t.Fatal("accepted")
			case tt.want != "" && !strings.Contains(err.Error(), tt.want):
				t.Fatalf("error %v, want %q", err, tt.want)
			}
		})
	}
}

func fakeTool(t *testing.T, body string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("POSIX subprocess fixture")
	}
	p := filepath.Join(t.TempDir(), "fake tool")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0700); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestDisassembler(t *testing.T) {
	dir := t.TempDir()
	p := fakeTool(t, `for arg do last="$arg"; done
test -f "$last" || exit 7
printf 'Function : kernel\n/*0000*/ EXIT;\n'
printf 'diagnostic' >&2`)
	d := Disassembler{Path: p, TempDir: dir}
	r, err := d.Disassemble(context.Background(), testCUBIN(), Options{})
	if err != nil {
		t.Fatal(err)
	}
	if r.Path != p || string(r.Stderr) != "diagnostic" {
		t.Fatalf("output: %+v", r)
	}
	if len(r.Args) != 1 || r.Args[0] == "-" {
		t.Fatalf("args: %q", r.Args)
	}
	if _, err := os.Stat(r.Args[0]); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("scratch input survived: %v", err)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 0 {
		t.Fatalf("scratch leaked: %v", entries)
	}
	parsed, err := ParseString(string(r.Stdout))
	if err != nil || parsed.Function("kernel") == nil {
		t.Fatalf("parse: %v, %v", parsed, err)
	}
}

func TestDisassemblerErrors(t *testing.T) {
	for _, b := range [][]byte{nil, []byte("not elf"), append([]byte(nil), testCUBIN()...)} {
		if len(b) == 64 {
			b[18] = 62
		}
		if _, err := (Disassembler{}).Disassemble(context.Background(), b, Options{}); err == nil {
			t.Fatal("accepted non-CUDA ELF")
		}
	}
	p := fakeTool(t, `printf partial; printf broken >&2; exit 4`)
	d := Disassembler{Path: p, TempDir: t.TempDir()}
	r, err := d.Disassemble(context.Background(), testCUBIN(), Options{})
	if err == nil || string(r.Stdout) != "partial" || string(r.Stderr) != "broken" {
		t.Fatalf("%+v, %v", r, err)
	}
	entries, _ := os.ReadDir(d.TempDir)
	if len(entries) != 0 {
		t.Fatal("failed command leaked input")
	}
	d.Path = filepath.Join(t.TempDir(), "missing")
	if _, err = d.Version(context.Background()); err == nil {
		t.Fatal("missing tool succeeded")
	}
}

func TestCancellation(t *testing.T) {
	p := fakeTool(t, `exec sleep 30`)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := (Disassembler{Path: p}).Version(ctx)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("deadline: %v", err)
	}
}

func TestModes(t *testing.T) {
	for _, tt := range []struct {
		o    Options
		want []string
	}{
		{Options{}, nil},
		{Options{Mode: JSON}, []string{"--emit-json"}},
		{Options{Mode: ControlFlow}, []string{"--output-control-flow-graph"}},
		{Options{Mode: BasicBlockFlow}, []string{"--output-control-flow-graph-with-basic-blocks"}},
		{Options{Mode: RegisterLife}, []string{"--print-life-ranges"}},
		{Options{SourceLines: true, PTXLines: true}, []string{"--print-line-info", "--print-line-info-ptx"}},
		{Options{InlineLines: true}, []string{"--print-line-info-inline"}},
		{Options{PrintCode: true}, []string{"--print-code"}},
		{Options{PrintHex: true}, []string{"--print-instruction-encoding"}},
		{Options{Mode: ControlFlow, PrintInstructionOffsetsCFG: true}, []string{"--output-control-flow-graph", "--print-instr-offsets-cfg"}},
		{Options{Mode: BasicBlockFlow, PrintInstructionOffsetsCFG: true}, []string{"--output-control-flow-graph-with-basic-blocks", "--print-instr-offsets-cfg"}},
		{Options{PrintCode: true, InlineLines: true, PTXLines: true}, []string{"--print-code", "--print-line-info-inline", "--print-line-info-ptx"}},
		{Options{PrintRaw: true}, []string{"--print-raw"}},
		{Options{SortSections: true}, []string{"--sort-sections"}},
		{Options{NoDataflow: true}, []string{"--no-dataflow"}},
		{Options{NoVLIW: true}, []string{"--no-vliw"}},
		{Options{Functions: []int{7}}, []string{"--cuda-function-index", "7"}},
		{Options{Functions: []int{3, 1, 4}}, []string{"--cuda-function-index", "3,1,4"}},
		{Options{Functions: []int{}}, nil},
		{Options{Functions: []int{2}, NoDataflow: true, NoVLIW: true, SortSections: true}, []string{"--cuda-function-index", "2", "--sort-sections", "--no-dataflow", "--no-vliw"}},
	} {
		flags, err := tt.o.flags()
		if got := cudatool.Args(flags...); err != nil || !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%+v = %v, %v", tt.o, got, err)
		}
	}
	for _, o := range []Options{{Mode: 99}, {Mode: JSON, SourceLines: true}, {Mode: RegisterLife, PTXLines: true}, {Mode: Text, PrintInstructionOffsetsCFG: true}} {
		if _, err := o.flags(); err == nil {
			t.Errorf("accepted %+v", o)
		}
	}
}

// TestFlagsAreAccepted holds the names this package emits to the option sets
// recorded for nvdisasm. TestModes asserts the command line's text; this
// asserts the tool would take it, so a name that drifts from the corpus fails
// here rather than on a host that has nvdisasm.
func TestFlagsAreAccepted(t *testing.T) {
	flags, err := Options{
		Mode:          RegisterLife,
		LifeRangeMode: "narrow",
		Functions:     []int{1, 2},
		PrintCode:     true,
		PrintHex:      true,
		PrintRaw:      true,
		SortSections:  true,
		NoDataflow:    true,
		NoVLIW:        true,
	}.flags()
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range []cudatool.Version{cudatool.V(12, 6), cudatool.V(13, 0), cudatool.V(13, 4)} {
		opts, src, ok := cudatool.KnownOptions(ToolName, v)
		if !ok {
			t.Fatalf("%v: no recorded option set", v)
		}
		caps := cudatool.Caps{Tool: ToolName, Version: v, Source: src, Options: opts}
		if err := caps.Check(flags...); err != nil {
			t.Errorf("%v: %v", v, err)
		}
		if err := caps.Check(cudatool.Flag{Name: "--not-an-nvdisasm-option"}); err == nil {
			t.Errorf("%v: accepted an option nvdisasm does not have", v)
		}
	}
}

func TestControlFlowGraphHelper(t *testing.T) {
	p := fakeTool(t, `printf 'digraph kernel { bb0; }\n'`)
	d := Disassembler{Path: p, TempDir: t.TempDir()}
	out, err := d.ControlFlowGraph(context.Background(), testCUBIN(), false)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out.Stdout), "digraph kernel") {
		t.Fatalf("unexpected stdout: %s", out.Stdout)
	}
	if !reflect.DeepEqual(out.Args[:2], []string{"--output-control-flow-graph", "--print-instr-offsets-cfg"}) {
		t.Fatalf("unexpected args: %v", out.Args)
	}

	outBB, err := d.ControlFlowGraph(context.Background(), testCUBIN(), true)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(outBB.Args[:2], []string{"--output-control-flow-graph-with-basic-blocks", "--print-instr-offsets-cfg"}) {
		t.Fatalf("unexpected args: %v", outBB.Args)
	}
}

func TestDemangle(t *testing.T) {
	p := fakeTool(t, `test "$#" = 0 || exit 2
exec cat`)
	r, err := (Demangler{Path: p}).Demangle(context.Background(), []string{"-not-an-option", "_Z3foov"})
	if err != nil || string(r.Stdout) != "-not-an-option\n_Z3foov\n" {
		t.Fatalf("%+v, %v", r, err)
	}
	if _, err := (Demangler{Path: p}).Demangle(context.Background(), []string{"bad\nname"}); err == nil {
		t.Fatal("accepted separator")
	}
}

const jsonFixture = `[{"ELF":{},"SM":{"version":{"major":12,"minor":1}},"SchemaVersion":{"major":13,"minor":0,"revision":0},"Producer":"test fixture","Description":""},[{"function-name":"kernel","start":32,"length":48,"sass-instructions":[{"opcode":"MOV","operands":"R0,R1"},{"opcode":""},{"opcode":"EXIT","other-attributes":{"control-flow":"True"}}]}]]`

func TestParseJSON(t *testing.T) {
	d, err := ParseJSON(strings.NewReader(jsonFixture))
	if err != nil {
		t.Fatal(err)
	}
	if len(d.Functions) != 1 || len(d.Functions[0].Instructions) != 3 || d.Functions[0].Instructions[1].Opcode != "" {
		t.Fatalf("lost gap: %+v", d)
	}
	for _, s := range []string{"null", "[]", "[{},[]]", jsonFixture + " {}", strings.Replace(jsonFixture, `"opcode":"MOV"`, `"oops":"MOV"`, 1), strings.Replace(jsonFixture, `"start":32`, `"start":-1`, 1)} {
		if _, err := ParseJSON(strings.NewReader(s)); err == nil {
			t.Errorf("accepted %s", s)
		}
	}
}

func TestNVDisasmText(t *testing.T) {
	d, err := ParseString(".section .text.kernel,\"ax\",@progbits\n/*0000*/ MOV R0, R1; /* 0x123 */\n/*0010*/ EXIT;\n")
	if err != nil {
		t.Fatal(err)
	}
	f := d.Function("kernel")
	if f == nil || f.BaseAddress != 0 || len(f.Instructions) != 2 || f.Instructions[0].Operands != "R0, R1" {
		t.Fatalf("parse: %+v", f)
	}
}

func ExampleParseJSON() {
	d, err := ParseJSON(strings.NewReader(jsonFixture))
	if err != nil {
		panic(err)
	}
	fmt.Println(d.Functions[0].Name, len(d.Functions[0].Instructions))
	// Output: kernel 3
}

// Real-tool gates are explicit opt-in: no synthesized ELF is a real cubin.
func TestInstalledTools(t *testing.T) {
	p := os.Getenv("CUDASASS_TEST_CUBIN")
	if p == "" {
		t.Skip("set CUDASASS_TEST_CUBIN to a real compiled cubin")
	}
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	d := Disassembler{Path: os.Getenv("NVDISASM"), TempDir: t.TempDir()}
	v, err := d.Version(ctx)
	if err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	t.Logf("version %s: %s%s", v.Path, v.Stdout, v.Stderr)
	for _, mode := range []Mode{Text, JSON, ControlFlow, BasicBlockFlow, RegisterLife} {
		r, err := d.Disassemble(ctx, b, Options{Mode: mode})
		t.Logf("args %q stderr %s", r.Args, r.Stderr)
		if errors.Is(err, cudatool.ErrUnsupportedOption) {
			// The resolved nvdisasm is older than the option this mode
			// needs, which the capability check reports before running it:
			// 12.6 has no --emit-json.
			t.Logf("mode %d: %v", mode, err)
			continue
		}
		if err != nil {
			t.Fatal(testdeadline.Err(ctx, err))
		}
		if len(r.Stdout) == 0 {
			t.Fatal("empty disassembly")
		}
		if mode == Text {
			parsed, err := ParseString(string(r.Stdout))
			if err != nil || len(parsed.Functions) == 0 {
				t.Fatalf("text: %v %v", parsed, err)
			}
		}
		if mode == JSON {
			j, err := ParseJSON(strings.NewReader(string(r.Stdout)))
			if err != nil || len(j.Functions) == 0 {
				t.Fatalf("JSON: %v, %v", j, err)
			}
		}
	}
	demangler := Demangler{Path: os.Getenv("CUFILT")}
	v, err = demangler.Version(ctx)
	if err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	t.Logf("demangler %s: %s%s", v.Path, v.Stdout, v.Stderr)
	r, err := demangler.Demangle(ctx, []string{"_Z3foov"})
	if err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	if strings.TrimSpace(string(r.Stdout)) != "foo()" {
		t.Fatalf("demangle: %s", r.Stdout)
	}
}

func TestParseNativeJSON(t *testing.T) {
	f, err := os.Open("testdata/nvdisasm-13.0-sm121.json")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	d, err := ParseJSON(f)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.Functions) != 1 {
		t.Fatalf("functions = %d, want 1", len(d.Functions))
	}
	fn := d.Functions[0]
	if fn.Name != "addone" || fn.Start != 0 || fn.Length != 384 {
		t.Fatalf("function: %+v", fn)
	}
	if len(fn.Instructions) != 24 {
		t.Fatalf("instructions = %d, want 24", len(fn.Instructions))
	}
	for i, want := range []string{"LDC", "S2R", "LDC.64", "LDCU.64", "IMAD.WIDE.U32", "LDG.E", "FADD", "STG.E", "EXIT", "BRA"} {
		if got := fn.Instructions[i].Opcode; got != want {
			t.Errorf("instruction %d = %q, want %q", i, got, want)
		}
	}
	if fn.Instructions[8].Attributes["control-flow"] != "True" {
		t.Error("lost EXIT control-flow attribute")
	}
	if fn.Instructions[6].Operands != "R5,R0,1" {
		t.Errorf("FADD operands = %q", fn.Instructions[6].Operands)
	}
}
