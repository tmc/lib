package kernelfuzz

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestVerifyNVRTCInstructions(t *testing.T) {
	const entry = "BatchArgmax"
	const arch = "sm_121a"
	makeEntry := func() *sass.Function {
		return &sass.Function{Name: entry, Instructions: []sass.Instruction{
			{Address: 0, Opcode: "EXIT", Encoding: sass.Encoding{Lo: 1, Hi: 2}},
			{Address: 16, Opcode: "NOP", Encoding: sass.Encoding{Lo: 3, Hi: 4}},
		}}
	}
	fn := makeEntry()
	var code []byte
	for _, inst := range fn.Instructions {
		word := inst.Encoding.Bytes()
		code = append(code, word[:]...)
	}
	for _, tc := range []struct {
		name   string
		mutate func(*sass.Disassembly)
	}{
		{"wrong architecture", func(d *sass.Disassembly) { d.Target = "sm_100a" }},
		{"wrong entry", func(d *sass.Disassembly) { d.Functions[0].Name = "Other" }},
		{"duplicate entry", func(d *sass.Disassembly) { d.Functions = append(d.Functions, makeEntry()) }},
		{"partial entry", func(d *sass.Disassembly) { d.Functions[0].Instructions = d.Functions[0].Instructions[:1] }},
		{"wrong offset", func(d *sass.Disassembly) { d.Functions[0].Instructions[1].Address = 32 }},
		{"wrong encoding", func(d *sass.Disassembly) { d.Functions[0].Instructions[0].Encoding.Hi++ }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &sass.Disassembly{Target: arch, Functions: []*sass.Function{makeEntry()}}
			tc.mutate(d)
			if _, err := verifyNVRTCInstructions(d, arch, entry, code); err == nil {
				t.Fatal("accepted disassembly that does not prove this entry")
			}
		})
	}
	d := &sass.Disassembly{Target: arch, Functions: []*sass.Function{fn, {Name: "unrelated"}}}
	got, err := verifyNVRTCInstructions(d, arch, entry, code)
	if err != nil || len(got.Functions) != 1 || got.Functions[0] != fn {
		t.Fatalf("selected exact entry = %+v, %v", got, err)
	}
}

func TestStageNVDisasmPinsExactSnapshot(t *testing.T) {
	dir := t.TempDir()
	original, staged := filepath.Join(dir, "source"), filepath.Join(dir, "staged")
	data := []byte("reviewed tool bytes")
	if err := os.WriteFile(original, data, 0700); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	if err := stageNVDisasm(original, hex.EncodeToString(sum[:]), staged); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(original, []byte("different tool bytes"), 0700); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(staged)
	if err != nil || string(got) != string(data) {
		t.Fatalf("staged bytes = %q, %v", got, err)
	}
	if err := stageNVDisasm(original, hex.EncodeToString(sum[:]), filepath.Join(dir, "wrong")); err == nil {
		t.Fatal("accepted substituted executable bytes")
	}
}
