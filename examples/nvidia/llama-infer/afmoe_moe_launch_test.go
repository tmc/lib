package main

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func TestAFMoEMemoryRanges(t *testing.T) {
	for _, test := range []struct {
		name string
		ptr  driver.DevicePtr
		size uintptr
	}{
		{"null", 0, 4},
		{"empty", 4, 0},
		{"overflow", driver.DevicePtr(^uint64(0) - 2), 4},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := afmoeMemory(test.name, test.ptr, test.size); err == nil {
				t.Fatal("accepted invalid range")
			}
		})
	}
	a, err := afmoeMemory("a", 100, 20)
	if err != nil {
		t.Fatal(err)
	}
	b, err := afmoeMemory("b", 120, 20)
	if err != nil {
		t.Fatal(err)
	}
	if err := afmoeDisjointMemory([]afmoeMemoryRange{a, b}); err != nil {
		t.Fatalf("adjacent ranges overlap: %v", err)
	}
	for _, overlap := range []afmoeMemoryRange{
		{name: "partial", start: 119, end: 140},
		{name: "contained", start: 101, end: 110},
		{name: "contains", start: 99, end: 121},
		{name: "identical", start: 100, end: 120},
	} {
		if err := afmoeDisjointMemory([]afmoeMemoryRange{a, overlap}); err == nil {
			t.Errorf("accepted %s alias", overlap.name)
		}
	}
}

func TestAFMoEMoERejectsUnpreparedLaunch(t *testing.T) {
	dev := new(cuda.Device)
	m := &afmoeMoEKernels{mod: 1, dev: dev, routerLinearFn: 1, routeFn: 2, gateUpFn: 3, downFn: 4, selectedGateFn: 5, selectedDownFn: 6, combineFn: 7, clearFaultFn: 8}
	emitted := false
	err := m.emitMoE(&afmoeExpertTables{dev: dev, hidden: 2048, intermediate: 1024}, deviceWeight{}, cudamem.Slice[float32]{}, deviceWeight{}, deviceWeight{}, deviceWeight{}, &afmoeMoEBuffers{}, 8, true, 1e-20, 2.826, false,
		func(*cudalaunch.Launcher, ...any) error { emitted = true; return nil })
	if err == nil || emitted {
		t.Fatal("unprepared layer emitted a kernel")
	}
	if _, err := newAFMoEExpertTables(nil, nil, nil, nil, 2048, 1024); err == nil {
		t.Error("accepted missing allocation device")
	}
	if _, err := newAFMoEExpertTables(dev, make([]deviceWeight, 32), make([]deviceWeight, 32), make([]deviceWeight, 32), 2048, 1024); err == nil {
		t.Error("silently accepted 32 experts for 128-expert tables")
	}
	if err := afmoeCheckFaults(cudamem.Slice[int32]{}, 2); err == nil {
		t.Error("accepted missing fault result")
	}
}

func TestAFMoELayerFault(t *testing.T) {
	for _, test := range []struct {
		name  string
		words []int32
		want  string
	}{
		{"clean", []int32{0, 0, 0}, ""},
		{"first layer", []int32{1, 0, 0}, "afmoe layer 2: moe device fault 1"},
		{"earliest of several", []int32{0, 2, 6}, "afmoe layer 3: moe device fault 2"},
		{"last layer", []int32{0, 0, 4}, "afmoe layer 4: moe device fault 4"},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := afmoeLayerFault(test.words, 2)
			if got := fmt.Sprint(err); test.want == "" && err != nil || test.want != "" && got != test.want {
				t.Errorf("afmoeLayerFault(%v) = %v, want %q", test.words, err, test.want)
			}
		})
	}
}

func TestAFMoEDenseMLPRejectsUnpreparedLaunch(t *testing.T) {
	emitted := false
	emit := func(*cudalaunch.Launcher, ...any) error { emitted = true; return nil }
	for _, test := range []struct {
		name string
		m    *afmoeMoEKernels
		h, i int
	}{
		{"missing module", nil, 2048, 6144},
		{"negative dimensions", &afmoeMoEKernels{mod: 1, dev: new(cuda.Device), gateUpFn: 1, downFn: 2}, -1, 6144},
		{"missing matrices", &afmoeMoEKernels{mod: 1, dev: new(cuda.Device), gateUpFn: 1, downFn: 2}, 2048, 6144},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := test.m.emitDenseMLP(deviceWeight{}, deviceWeight{}, deviceWeight{}, cudamem.Slice[float32]{}, cudamem.Slice[float32]{}, cudamem.Slice[float32]{}, test.h, test.i, emit)
			if err == nil || emitted {
				t.Fatal("unprepared dense layer emitted a kernel")
			}
		})
	}
}

func TestAFMoEExpertTablesVariableCountsAndMMACapability(t *testing.T) {
	dev := new(cuda.Device)
	for _, tc := range []struct {
		name              string
		experts           int
		nGate, nUp, nDown int
	}{
		{"zero experts", 0, 0, 0, 0},
		{"negative experts", -1, 0, 0, 0},
		{"too many experts", afmoeMaxExperts + 1, afmoeMaxExperts + 1, afmoeMaxExperts + 1, afmoeMaxExperts + 1},
		{"mismatched gate count", 16, 8, 16, 16},
		{"mismatched up count", 64, 64, 32, 64},
		{"mismatched down count", 256, 256, 256, 128},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := newAFMoEExpertTablesForExperts(dev, make([]deviceWeight, tc.nGate), make([]deviceWeight, tc.nUp), make([]deviceWeight, tc.nDown), 2048, 1024, tc.experts); err == nil {
				t.Fatalf("accepted invalid expert table spec %+v", tc)
			}
		})
	}
	if got := (&afmoeExpertTables{experts: 64}).numExperts(); got != 64 {
		t.Fatalf("numExperts() = %d, want 64", got)
	}
	if got := (&afmoeExpertTables{}).numExperts(); got != 128 {
		t.Fatalf("default numExperts() = %d, want 128", got)
	}

	for _, tc := range []struct {
		name                                  string
		experts, hidden, intermediate, tokens int
		topK                                  int
		want                                  bool
	}{
		{"trinity mini 128e", 128, 2048, 1024, 32, 8, true},
		{"small 4e tail dims", 4, 20, 12, 5, 2, true},
		{"max 256e", 256, 4096, 1536, 128, 8, true},
		{"zero experts", 0, 2048, 1024, 32, 1, false},
		{"over max experts", 257, 2048, 1024, 32, 8, false},
		{"hidden below 16", 16, 8, 64, 16, 2, false},
		{"intermediate below 8", 16, 64, 4, 16, 2, false},
		{"topK exceeds experts", 8, 64, 64, 16, 9, false},
		{"zero tokens", 16, 64, 64, 0, 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := afmoeCanUsePrefillMMA(tc.experts, tc.hidden, tc.intermediate, tc.tokens, tc.topK); got != tc.want {
				t.Fatalf("afmoeCanUsePrefillMMA(%d, %d, %d, %d, %d) = %v, want %v",
					tc.experts, tc.hidden, tc.intermediate, tc.tokens, tc.topK, got, tc.want)
			}
		})
	}
}
