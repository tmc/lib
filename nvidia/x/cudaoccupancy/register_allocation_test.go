package cudaoccupancy

import (
	"debug/elf"
	"fmt"
	"testing"
)

func TestPresenceAndCallerCompatibility(t *testing.T) {
	for _, name := range []string{"plain", "$helper-shaped"} {
		for _, n := range []int{0, 80} {
			for _, state := range []RegisterAllocation{RegisterAllocationCallerSupplied, RegisterAllocationPresent} {
				k := KernelResource{Name: name, Registers: n, RegisterAllocation: state}
				if r, err := k.Calculate("sm_90a", 128, 0); err != nil || !r.Available {
					t.Fatalf("explicit input rejected %v", err)
				}
				info := KernelResourceInfo{Name: name, Registers: n, RegisterAllocation: state}
				if _, err := info.Calculate("sm_90a", 128); err != nil {
					t.Fatal(err)
				}
			}
		}
		for _, state := range []RegisterAllocation{RegisterAllocationAbsent, "invalid"} {
			k := KernelResource{Name: name, Registers: 80, RegisterAllocation: state}
			if _, err := k.Calculate("sm_90a", 128, 0); err == nil {
				t.Fatal("unknown state accepted despite number")
			}
			if k.CalculateDevice(SM90, 128, 0).Available {
				t.Fatal("invalid state acquired numeric report")
			}
		}
	}
}

func TestRegisterAttributeFormatAndMissingness(t *testing.T) {
	for _, name := range []string{"plain", "$helper-shaped"} {
		for _, v := range []byte{0, 80} {
			data := []byte{4, AttrRegCount, 4, 0, v, 0, 0, 0}
			a := &KernelResourceInfo{Name: name, RegisterAllocation: RegisterAllocationAbsent}
			b := &KernelResource{Name: name, RegisterAllocation: RegisterAllocationAbsent}
			parseNVInfoPerKernelInfo(data, a)
			parseNVInfoPerKernel(data, b)
			if a.RegisterAllocation != RegisterAllocationPresent || b.RegisterAllocation != RegisterAllocationPresent || a.Registers != int(v) || b.Registers != int(v) {
				t.Fatal("present zero/positive lost")
			}
		}
		for _, data := range [][]byte{nil, {4, AttrRegCount, 4, 0, 1}, {3, AttrRegCount, 4, 0, 80, 0, 0, 0}, {4, 0xff, 4, 0, 80, 0, 0, 0}} {
			a := &KernelResourceInfo{Name: name, RegisterAllocation: RegisterAllocationAbsent}
			b := &KernelResource{Name: name, RegisterAllocation: RegisterAllocationAbsent}
			parseNVInfoPerKernelInfo(data, a)
			parseNVInfoPerKernel(data, b)
			if a.RegisterAllocation.available() || b.RegisterAllocation.available() {
				t.Fatal("malformed/unsupported became allocation")
			}
		}
	}
	for _, value := range []string{"n/a", "-1", "0garbage", ""} {
		rows, err := ParseCuobjdumpResUsage("Function x:\n REG:" + value + " STACK:0 SHARED:0\n")
		if err != nil {
			t.Fatal(err)
		}
		if rows["x"].RegisterAllocation != RegisterAllocationAbsent {
			t.Fatal("bad raw number became known zero")
		}
	}
	rows, err := ParseCuobjdumpResUsage("Function x:\n REG:0 STACK:0 SHARED:0\n")
	if err != nil || rows["x"].RegisterAllocation != RegisterAllocationPresent {
		t.Fatal("raw explicit zero lost")
	}
}

func ExampleRegisterAllocation() {
	caller := KernelResource{Registers: 0}
	parsedMissing := KernelResource{RegisterAllocation: RegisterAllocationAbsent}
	explicitZero := KernelResource{RegisterAllocation: RegisterAllocationPresent}
	fmt.Println(caller.CalculateDevice(SM90, 128, 0).Available)
	fmt.Println(parsedMissing.CalculateDevice(SM90, 128, 0).Available)
	fmt.Println(explicitZero.CalculateDevice(SM90, 128, 0).Available)
	// Output:
	// true
	// false
	// true
}

// This regression also runs against exact old parser function bodies in a
// separately labeled CPU control overlay. It must fail there, not at compile.

func TestRegisterRecordExtensionsConflictsAndBadNumbers(t *testing.T) {
	// The existing supported prefix rule accepts extra payload bytes. This is
	// not a claim that every extension has known CUDA ABI semantics.
	record := func(v byte, extra bool) []byte {
		p := []byte{4, AttrRegCount, 4, 0, v, 0, 0, 0}
		if extra {
			p[2] = 8
			p = append(p, 0, 0, 0, 0)
		}
		return p
	}
	for _, data := range [][]byte{record(80, true), append(record(80, false), record(80, false)...)} {
		a := &KernelResourceInfo{RegisterAllocation: RegisterAllocationAbsent}
		b := &KernelResource{RegisterAllocation: RegisterAllocationAbsent}
		parseNVInfoPerKernelInfo(data, a)
		parseNVInfoPerKernel(data, b)
		if a.RegisterAllocation != RegisterAllocationPresent || b.RegisterAllocation != RegisterAllocationPresent || a.Registers != 80 || b.Registers != 80 {
			t.Fatal("supported prefix/redundant value changed")
		}
	}
	bad := append(append(record(80, false), record(81, false)...), record(80, false)...)
	a := &KernelResourceInfo{RegisterAllocation: RegisterAllocationAbsent}
	b := &KernelResource{RegisterAllocation: RegisterAllocationAbsent}
	parseNVInfoPerKernelInfo(bad, a)
	parseNVInfoPerKernel(bad, b)
	if a.RegisterAllocation != RegisterAllocationInvalid || b.RegisterAllocation != RegisterAllocationInvalid {
		t.Fatal("conflict cleared by later record")
	}
	for _, n := range []int{-1, -255} {
		for _, state := range []RegisterAllocation{RegisterAllocationCallerSupplied, RegisterAllocationPresent} {
			k := KernelResource{Registers: n, RegisterAllocation: state}
			if _, err := k.Calculate("sm_90a", 128, 0); err == nil {
				t.Fatal("negative register count reached model")
			}
			if k.CalculateDevice(SM90, 128, 0).Available {
				t.Fatal("negative register count acquired report")
			}
			info := KernelResourceInfo{Registers: n, RegisterAllocation: state}
			if _, err := info.Calculate("sm_90a", 128); err == nil {
				t.Fatal("negative info count reached model")
			}
		}
	}
	for _, tc := range []struct{ static, dynamic int }{{-1, 0}, {0, -1}} {
		k := KernelResource{Registers: 32, StaticSharedMem: tc.static}
		if _, err := k.Calculate("sm_90a", 128, tc.dynamic); err == nil {
			t.Fatal("negative shared allocation reached model")
		}
	}
}

func TestGlobalRegisterPresenceIsSymbolBound(t *testing.T) {
	record := func(v byte, extra bool) []byte {
		p := []byte{4, AttrRegCount, 8, 0, 1, 0, 0, 0, v, 0, 0, 0}
		if extra {
			p[2] = 12
			p = append(p, 0, 0, 0, 0)
		}
		return p
	}
	syms := []elf.Symbol{{Name: "plain"}}
	for _, data := range [][]byte{record(0, false), record(80, false), record(80, true), append(record(80, false), record(80, false)...)} {
		a := &KernelResourceInfo{RegisterAllocation: RegisterAllocationAbsent}
		b := &KernelResource{RegisterAllocation: RegisterAllocationAbsent}
		parseNVInfoGlobalInfo(data, syms, map[string]*KernelResourceInfo{"plain": a})
		parseNVInfoGlobal(data, syms, map[string]*KernelResource{"plain": b})
		if a.RegisterAllocation != RegisterAllocationPresent || b.RegisterAllocation != RegisterAllocationPresent {
			t.Fatal("global presence lost")
		}
	}
	data := append(record(80, false), record(81, false)...)
	a := &KernelResourceInfo{RegisterAllocation: RegisterAllocationAbsent}
	b := &KernelResource{RegisterAllocation: RegisterAllocationAbsent}
	parseNVInfoGlobalInfo(data, syms, map[string]*KernelResourceInfo{"plain": a})
	parseNVInfoGlobal(data, syms, map[string]*KernelResource{"plain": b})
	if a.RegisterAllocation != RegisterAllocationInvalid || b.RegisterAllocation != RegisterAllocationInvalid {
		t.Fatal("global conflict not retained")
	}
	for _, data := range [][]byte{{3, AttrRegCount, 8, 0, 1, 0, 0, 0, 80, 0, 0, 0}, {4, AttrRegCount, 8, 0, 1, 0}, {4, AttrRegCount, 4, 0, 1, 0, 0, 0}} {
		a := &KernelResourceInfo{RegisterAllocation: RegisterAllocationAbsent}
		b := &KernelResource{RegisterAllocation: RegisterAllocationAbsent}
		parseNVInfoGlobalInfo(data, syms, map[string]*KernelResourceInfo{"plain": a})
		parseNVInfoGlobal(data, syms, map[string]*KernelResource{"plain": b})
		if a.RegisterAllocation.available() || b.RegisterAllocation.available() {
			t.Fatal("malformed global allocation guessed")
		}
	}
}
