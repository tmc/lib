package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/cmdwork"
)

func TestParameterWitnessRetainsReadback(t *testing.T) {
	g := new(gen)
	m := &module{kernels: []*kernel{{name: "sentinel", params: []param{{cName: "value", typ: "uint32", cType: "unsigned int", width: 4, abiAlignment: 4}}}}}
	if err := g.parameterWitness(&config{typeName: "fixture"}, m, "compileFixture", "newFixture"); err != nil {
		t.Fatal(err)
	}
	s := g.String()
	read := strings.Index(s, "out.CopyToHost(got)")
	receipt := strings.Index(s, `"parameter-abi", name, got, want`)
	check := strings.Index(s, "if err := fixtureCheckParameters(")
	if !strings.Contains(s, `fixtureRunParameterTest(t, dev, "sentinel", "cudabind_parameter_0"`) {
		t.Fatal("lost parameter witness identity")
	}
	if read < 0 || receipt <= read || check <= receipt {
		t.Fatalf("readback, receipt and comparison order: %d, %d, %d", read, receipt, check)
	}
	if !strings.Contains(s, "Observed, Expected []uint64") || !strings.Contains(s, "if err != nil { t.Fatal(err) }; t.Logf") {
		t.Fatal("receipt loses raw arrays or ignores serialization error")
	}
}

func TestParameterReceiptPadding(t *testing.T) {
	m := &module{
		records: []*record{{goName: "Pair", size: 4, fields: []field{
			{cName: "x", typ: "uint8", size: 1},
			{cName: "y", typ: "uint16", off: 2, size: 2},
		}}},
		kernels: []*kernel{{name: "padded", params: []param{
			{typ: "uint32", cType: "unsigned", width: 4},
			{typ: "[2]Pair", cType: "Pairs", width: 8},
		}}},
	}
	g := new(gen)
	if err := g.parameterWitness(&config{typeName: "fixture"}, m, "compileFixture", "newFixture"); err != nil {
		t.Fatal(err)
	}
	s := g.String()
	if !strings.Contains(s, "Padding []int") || !strings.Contains(s, "padding := []int{7, 11}") {
		t.Fatal("missing array padding positions in readback")
	}
	if !strings.Contains(s, "fixtureParameterValues(args, padding)") || !strings.Contains(s, "schema, got, want, padding") {
		t.Fatal("setup and comparison must use the recorded padding")
	}
}

func TestParameterWitnessCompact(t *testing.T) {
	m := &module{kernels: []*kernel{{name: "wide", params: []param{
		{typ: "[64][64]bool", cType: "Wide", width: 4096},
	}}}}
	g := new(gen)
	if err := g.parameterWitness(&config{typeName: "fixture"}, m, "compileFixture", "newFixture"); err != nil {
		t.Fatal(err)
	}
	if g.Len() > 8192 {
		t.Errorf("4096-byte parameter emitted %d bytes of code", g.Len())
	}
	for _, want := range []string{"#pragma unroll 1", "arg0[i0][i1] = true"} {
		if !strings.Contains(g.String(), want) {
			t.Errorf("missing %s", want)
		}
	}
}

func TestParameterComparison(t *testing.T) {
	dir := t.TempDir()
	g := new(gen)
	g.header(&config{pkg: "fixture"})
	g.parameterHelpers("fixture")
	g.WriteString(`
func TestReadback(t *testing.T) {
	schema,err := kernel.NewSchema(
		kernel.Param{Name:"a", Type:"u8", ByteWidth:1, Alignment:1},
		kernel.Param{Name:"b", Type:"Pair", ByteWidth:4, Alignment:2},
	)
	if err != nil {t.Fatal(err)}
	var a uint8
	var b [4]byte
	args := [][]byte{fixtureParameterBytes(&a,33), fixtureParameterBytes(&b,34)}
	b[2]=99
	padding:=[]int{4}
	want:=fixtureParameterValues(args,padding)
	if fmt.Sprint(want)!="[1 33 4 34 0 99 34]" {t.Fatalf("want = %v",want)}
	got:=append([]uint64(nil),want...)
	got[4]=222
	if err:=fixtureCheckParameters("k",schema,got,want,padding);err!=nil{t.Fatal(err)}
	for _,tc:=range []struct{index int; msg string}{
		{1,"k argument a byte 0 = 0; Go has 33"},
		{2,"k argument b size = 0; Go has 4"},
		{5,"k argument b byte 2 = 0; Go has 99"},
		{6,"k argument b byte 3 = 0; Go has 34"},
	}{
		got[tc.index]=0
		if err:=fixtureCheckParameters("k",schema,got,want,padding);err==nil || err.Error()!=tc.msg{t.Errorf("word %d: got %v, want %s",tc.index,err,tc.msg)}
		got[tc.index]=want[tc.index]
	}
}`)
	src, err := format("fixture_test.go", g.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "fixture_test.go"), src, 0600); err != nil {
		t.Fatal(err)
	}
	compileAndTestGenerated(t, cmdwork.WorkspaceFile(t), dir)
}
