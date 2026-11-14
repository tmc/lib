package cudasass_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

func TestCubinContract(t *testing.T) {
	im := readCubin(t, "testdata/effects-sm90.cubin.hex")
	listing, err := os.ReadFile("testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := cudasass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	for _, kernel := range []string{"fill", "_Z5scalePfPKff"} {
		c, err := im.Contract(d.Function(kernel), kernel)
		if err != nil {
			t.Fatalf("Contract(%s): %v", kernel, err)
		}
		if c.Target != (cudasass.Target{SM: 90}) || c.CubinSHA256 != im.SHA256() {
			t.Errorf("%s: target %q, hash %x; want sm_90 and the cubin's", kernel, c.Target, c.CubinSHA256[:4])
		}
		if c.Registers == 0 || c.MaxGPR < 0 || c.MaxGPR >= c.Registers {
			t.Errorf("%s: %d registers, instructions name up to R%d", kernel, c.Registers, c.MaxGPR)
		}
		for _, cl := range cudasass.Clauses {
			if ok, why := c.Derived(cl); !ok {
				t.Errorf("%s: %s not derived: %s", kernel, cl, why)
			}
		}
		if !c.Complete() {
			t.Errorf("%s: contract not complete", kernel)
		}
	}
	if _, err := im.Contract(nil, "fill"); err == nil {
		t.Error("Contract with no disassembly succeeded")
	}
	if _, err := im.Contract(d.Function("fill"), "missing"); err == nil {
		t.Error("Contract of a kernel the cubin lacks succeeded")
	}
}

func TestContractDerived(t *testing.T) {
	full := func() *cudasass.Contract {
		return &cudasass.Contract{Target: cudasass.Target{SM: 121}, Registers: 32, MaxGPR: 30, Effects: &cudasass.Effects{}}
	}
	missing := &cudasass.MissingWaitError{Function: "k", Copy: 0x10, Use: 0x40}
	for _, tt := range []struct {
		name  string
		edit  func(*cudasass.Contract)
		unmet []cudasass.Clause
	}{
		{"complete", func(*cudasass.Contract) {}, nil},
		{"no target", func(c *cudasass.Contract) { c.Target = cudasass.Target{} }, []cudasass.Clause{cudasass.ClauseTarget}},
		{"no regcount", func(c *cudasass.Contract) { c.Registers = 0 }, []cudasass.Clause{cudasass.ClauseResources}},
		{"register past the count", func(c *cudasass.Contract) { c.MaxGPR = 32 }, []cudasass.Clause{cudasass.ClauseResources}},
		{"unresolved access", func(c *cudasass.Contract) { c.Effects.Unresolved = []uint64{0x80} },
			[]cudasass.Clause{cudasass.ClauseAlignment, cudasass.ClauseAccess}},
		{"missing wait", func(c *cudasass.Contract) { c.Effects, c.Err = nil, missing },
			[]cudasass.Clause{cudasass.ClauseAlignment, cudasass.ClauseAccess, cudasass.ClauseAsync}},
		{"indirect branch", func(c *cudasass.Contract) { c.Effects, c.Err = nil, errors.New("indirect branch") },
			[]cudasass.Clause{cudasass.ClauseAlignment, cudasass.ClauseAccess, cudasass.ClauseAsync}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := full()
			tt.edit(c)
			var unmet []cudasass.Clause
			for _, cl := range cudasass.Clauses {
				ok, why := c.Derived(cl)
				if ok != (why == "") {
					t.Errorf("Derived(%s) = %v, %q: a reason must come with false and only then", cl, ok, why)
				}
				if !ok {
					unmet = append(unmet, cl)
				}
			}
			if !equalClauses(unmet, tt.unmet) {
				t.Errorf("clauses not derived = %v, want %v", unmet, tt.unmet)
			}
			if c.Complete() != (len(tt.unmet) == 0) {
				t.Errorf("Complete() = %v with %d clauses not derived", c.Complete(), len(tt.unmet))
			}
			if ok, why := c.Derived(cudasass.ClauseAsync); tt.name == "missing wait" && (ok || !strings.HasPrefix(why, "missing wait")) {
				t.Errorf("async = %v, %q; want a missing wait", ok, why)
			}
		})
	}
}

func equalClauses(a, b []cudasass.Clause) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// A bulk or tensor copy reads global memory through an address the
// dataflow does not follow, so the access is unresolved and the kernel's
// access clause is not derived.
func TestExtractEffectsBulkCopyUnresolved(t *testing.T) {
	const sass = `
.section .text.tma,"ax",@progbits
.text.tma:
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   UTMALDG.2D [UR8], [UR4] ;
        /*0020*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR8+0x100], R0 ;
        /*0030*/                   LDS R4, [UR8] ;
        /*0040*/                   STG.E desc[UR6][R2.64], R4 ;
        /*0050*/                   EXIT ;
`
	d, err := cudasass.ParseString(sass)
	if err != nil {
		t.Fatal(err)
	}
	e, err := cudasass.ExtractEffects(d.Function("tma"), cudasass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)})
	if err != nil {
		t.Fatal(err)
	}
	if len(e.Unresolved) != 1 || e.Unresolved[0] != 0x10 {
		t.Errorf("Unresolved = %#x, want [0x10], the UTMALDG", e.Unresolved)
	}
	if len(e.Params) != 1 || !e.Params[0].Write {
		t.Errorf("Params = %+v, want the STG through parameter 0", e.Params)
	}
}

// A cubin whose .note.nv.tkinfo records no -arch option has an unknown
// feature-set suffix, so its target clause is not derived.
func TestCubinContractNoTargetOption(t *testing.T) {
	text, err := os.ReadFile("testdata/effects-sm90.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	if i := bytes.Index(b, []byte("-arch sm_90")); i < 0 {
		t.Fatal("fixture records no -arch option")
	} else {
		copy(b[i:], "-zzzz")
	}
	im, err := cudasass.OpenCubin(b)
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile("testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := cudasass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	c, err := im.Contract(d.Function("fill"), "fill")
	if err != nil {
		t.Fatal(err)
	}
	ok, why := c.Derived(cudasass.ClauseTarget)
	if ok || !strings.Contains(why, "no -arch option") {
		t.Errorf("Derived(target) = %v, %q; want not derived, no -arch option", ok, why)
	}
	if ok, why := c.Derived(cudasass.ClauseAccess); !ok {
		t.Errorf("Derived(access) = false, %q; want derived", why)
	}
}
