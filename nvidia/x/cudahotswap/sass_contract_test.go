package cudahotswap

import (
	"encoding/hex"
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudasass"
)

// fixtureContract reads the SASS contract of kernel from cudasass's sm_90
// effects fixture, a cubin and its nvdisasm listing.
func fixtureContract(t *testing.T, kernel string) *cudasass.Contract {
	t.Helper()
	text, err := os.ReadFile("../cudasass/testdata/effects-sm90.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	im, err := cudasass.OpenCubin(b)
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile("../cudasass/testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := cudasass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	c, err := im.Contract(d.Function(kernel), kernel)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestSASSContract(t *testing.T) {
	// scale(float *out, const float *in, float k): out[i] = in[i] * k.
	c, err := SASSContract(fixtureContract(t, "_Z5scalePfPKff"))
	if err != nil {
		t.Fatal(err)
	}
	want := Contract{
		Kernel:    "_Z5scalePfPKff",
		Alignment: []AlignmentClause{{Param: 0, Bytes: 4, Derived: true}, {Param: 1, Bytes: 4, Derived: true}},
		Access:    []AccessClause{{Param: 0, Write: true, Derived: true}, {Param: 1, Read: true, Derived: true}},
	}
	if !reflect.DeepEqual(c, want) {
		t.Fatalf("SASSContract = %+v\nwant %+v", c, want)
	}
	in := contractSlice{allocation, 1024}
	for _, tt := range []struct {
		name string
		args []any
		kind string // refusal kind, "" to accept
	}{
		{"separate allocations", []any{contractSlice{output, 1024}, in, float32(2)}, ""},
		{"aligned sub-slice", []any{contractSlice{output + 4, 512}, in, float32(2)}, ""},
		{"misaligned sub-slice", []any{contractSlice{output + 2, 512}, in, float32(2)}, "alignment"},
		{"output is the input", []any{in, in, float32(2)}, "alias"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckContract(c, tt.args)
			var r *cudaadmit.Refusal
			switch {
			case tt.kind == "" && err != nil:
				t.Fatalf("CheckContract = %v, want accepted", err)
			case tt.kind != "" && (!errors.As(err, &r) || r.Kind != tt.kind):
				t.Fatalf("CheckContract = %v, want a %s refusal", err, tt.kind)
			}
		})
	}
}

func TestSASSContractNotDerived(t *testing.T) {
	c := fixtureContract(t, "fill")
	c.Effects.Unresolved = []uint64{0x40}
	if _, err := SASSContract(c); err == nil || !strings.Contains(err.Error(), "alignment clause not derived") {
		t.Fatalf("SASSContract with an unresolved access = %v, want refused", err)
	}
	c = fixtureContract(t, "fill")
	c.Effects, c.Err = nil, &cudasass.MissingWaitError{Function: "fill", Copy: 0x10, Use: 0x20}
	if _, err := SASSContract(c); err == nil {
		t.Fatal("SASSContract of a kernel with a missing wait succeeded")
	}
}

func TestCheckTarget(t *testing.T) {
	for _, tt := range []struct {
		cubin        string
		major, minor int
		ok           bool
	}{
		{"sm_90", 9, 0, true},
		{"sm_90", 10, 0, false},
		{"sm_120", 12, 1, true},
		{"sm_120f", 12, 1, true},
		{"sm_121", 12, 0, false},
		{"sm_121a", 12, 1, true},
		{"sm_120a", 12, 1, false},
		{"sm_100", 10, 3, true},
		{"sm_100a", 10, 3, false},
		{"sm_89", 9, 0, false},
	} {
		target, err := cudasass.ParseTarget(tt.cubin)
		if err != nil {
			t.Fatal(err)
		}
		err = CheckTarget(&cudasass.Contract{Kernel: "k", Target: target, Registers: 1}, tt.major, tt.minor)
		var r *cudaadmit.Refusal
		if tt.ok && err != nil || !tt.ok && (!errors.As(err, &r) || r.Kind != "target") {
			t.Errorf("CheckTarget(%s on %d.%d) = %v, want ok=%v", tt.cubin, tt.major, tt.minor, err, tt.ok)
		}
	}
	if err := CheckTarget(&cudasass.Contract{Kernel: "k"}, 9, 0); err == nil || !strings.Contains(err.Error(), "not derived") {
		t.Errorf("CheckTarget with no target = %v, want a not-derived error", err)
	}
}

func TestCheckWaits(t *testing.T) {
	for _, tt := range []struct {
		name  string
		waits []cudasass.Wait
		ok    bool
	}{
		{"no waits", nil, true},
		{"bounded and counted", []cudasass.Wait{{Class: cudasass.WaitBounded}, {Class: cudasass.WaitCounted}, {Class: cudasass.WaitBoundedNoCause}}, true},
		{"planted unbounded", []cudasass.Wait{{Class: cudasass.WaitBounded}, {Function: "k", Address: 0x30, Class: cudasass.WaitUnbounded, Reason: "no deadline"}}, false},
		{"unclassified", []cudasass.Wait{{Function: "k", Address: 0x30, Class: cudasass.WaitUnclassified, Reason: "mbarrier"}}, false},
	} {
		err := CheckWaits(&cudasass.Contract{Kernel: "k", Waits: tt.waits})
		var r *cudaadmit.Refusal
		if tt.ok && err != nil || !tt.ok && (!errors.As(err, &r) || r.Kind != "waits" || !strings.Contains(r.Reason, "k 0x30")) {
			t.Errorf("%s: CheckWaits = %v, want ok=%v", tt.name, err, tt.ok)
		}
	}
}

// A kernel that tests a pointer's alignment and falls back to a scalar
// path accepts a misaligned sub-slice; its contract must too.
func TestSASSContractCheckedAlignment(t *testing.T) {
	c := &cudasass.Contract{
		Kernel: "StoreKVCache", Target: cudasass.Target{SM: 121}, Registers: 32,
		Layout: cudasass.ParamLayout{Base: 0x380, Size: 16, Params: []cudasass.Param{{Ordinal: 0, Offset: 0, Size: 8}, {Ordinal: 1, Offset: 8, Size: 8}}},
		Effects: &cudasass.Effects{Params: []cudasass.ParamAccess{
			{Offset: 0, Read: true, Align: 16, MinAlign: 4, Checked: 16, Extent: -1},
			{Offset: 8, Write: true, Align: 16, MinAlign: 4, Extent: -1},
		}},
	}
	k, err := SASSContract(c)
	if err != nil {
		t.Fatal(err)
	}
	want := []AlignmentClause{{Param: 0, Bytes: 4, Derived: true}, {Param: 1, Bytes: 16, Derived: true}}
	if !reflect.DeepEqual(k.Alignment, want) {
		t.Fatalf("Alignment = %+v, want %+v", k.Alignment, want)
	}
	if err := CheckContract(k, []any{contractSlice{allocation + 4, 64}, contractSlice{output, 64}}); err != nil {
		t.Errorf("checked parameter refused a 4-byte aligned sub-slice: %v", err)
	}
	if err := CheckContract(k, []any{contractSlice{allocation, 64}, contractSlice{output + 4, 64}}); err == nil {
		t.Error("unchecked parameter accepted a 4-byte aligned sub-slice")
	}
}
