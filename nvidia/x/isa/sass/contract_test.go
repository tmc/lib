package sass_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestCubinContract(t *testing.T) {
	im := readCubin(t, "testdata/effects-sm90.cubin.hex")
	listing, err := os.ReadFile("testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	for _, kernel := range []string{"fill", "_Z5scalePfPKff"} {
		c, err := im.Contract(d.Function(kernel), kernel)
		if err != nil {
			t.Fatalf("Contract(%s): %v", kernel, err)
		}
		if c.Target != (sass.Target{SM: 90}) || c.CubinSHA256 != im.SHA256() {
			t.Errorf("%s: target %q, hash %x; want sm_90 and the cubin's", kernel, c.Target, c.CubinSHA256[:4])
		}
		if c.Registers == 0 || c.MaxGPR < 0 || c.MaxGPR >= c.Registers {
			t.Errorf("%s: %d registers, instructions name up to R%d", kernel, c.Registers, c.MaxGPR)
		}
		for _, cl := range sass.Clauses {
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
	full := func() *sass.Contract {
		return &sass.Contract{Target: sass.Target{SM: 121}, Registers: 32, MaxGPR: 30, Effects: &sass.Effects{}}
	}
	missing := &sass.MissingWaitError{Function: "k", Copy: 0x10, Use: 0x40}
	unproved := &sass.UnprovedWaitError{Function: "k", Copy: 0x10, Use: 0x40}
	for _, tt := range []struct {
		name  string
		edit  func(*sass.Contract)
		unmet []sass.Clause
	}{
		{"complete", func(*sass.Contract) {}, nil},
		{"no target", func(c *sass.Contract) { c.Target = sass.Target{} }, []sass.Clause{sass.ClauseTarget}},
		{"no regcount", func(c *sass.Contract) { c.Registers = 0 }, []sass.Clause{sass.ClauseResources}},
		{"register past the count", func(c *sass.Contract) { c.MaxGPR = 32 }, []sass.Clause{sass.ClauseResources}},
		{"unresolved access", func(c *sass.Contract) { c.Effects.Unresolved = []uint64{0x80} },
			[]sass.Clause{sass.ClauseAlignment, sass.ClauseAccess}},
		{"missing wait", func(c *sass.Contract) { c.Effects, c.Err = nil, missing },
			[]sass.Clause{sass.ClauseAlignment, sass.ClauseAccess, sass.ClauseAsync}},
		// An unproved wait is not a race, but the contract is not derived.
		{"unproved wait", func(c *sass.Contract) { c.Effects, c.Err = nil, unproved },
			[]sass.Clause{sass.ClauseAlignment, sass.ClauseAccess, sass.ClauseAsync}},
		{"indirect branch", func(c *sass.Contract) { c.Effects, c.Err = nil, errors.New("indirect branch") },
			[]sass.Clause{sass.ClauseAlignment, sass.ClauseAccess, sass.ClauseAsync}},
		{"bounded and counted waits", func(c *sass.Contract) {
			c.Waits = []sass.Wait{{Class: sass.WaitBounded}, {Class: sass.WaitBoundedNoCause}, {Class: sass.WaitCounted}}
		}, nil},
		{"unbounded wait", func(c *sass.Contract) {
			c.Waits = []sass.Wait{{Class: sass.WaitBounded}, {Function: "k", Address: 0x30, Class: sass.WaitUnbounded, Reason: "no deadline"}}
		}, []sass.Clause{sass.ClauseWaits}},
		{"unclassified wait", func(c *sass.Contract) {
			c.Waits = []sass.Wait{{Function: "k", Address: 0x30, Class: sass.WaitUnclassified, Reason: "mbarrier"}}
		}, []sass.Clause{sass.ClauseWaits}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := full()
			tt.edit(c)
			var unmet []sass.Clause
			for _, cl := range sass.Clauses {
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
			ok, why := c.Derived(sass.ClauseAsync)
			if tt.name == "missing wait" && (ok || !strings.HasPrefix(why, "missing wait")) {
				t.Errorf("async = %v, %q; want a missing wait", ok, why)
			}
			if tt.name == "unproved wait" && (ok || !strings.HasPrefix(why, "async wait unproved: ") || strings.Contains(why, "missing")) {
				t.Errorf("async = %v, %q; want an unproved wait, not a missing one", ok, why)
			}
		})
	}
}

// TestContractWaits reads the waits clause from bounded.cu's cubin, as
// nvcc compiled it, and from its mutant, whose bounded kernel lost its
// deadline compare (see testdata/README.md).
func TestContractWaits(t *testing.T) {
	for _, tt := range []struct {
		cubin, listing string
		kernel         string
		derived        bool
	}{
		{"bounded.sm_121a.cubin.hex", "bounded.sm_121a.sass", "bounded", true},
		{"bounded.sm_121a.cubin.hex", "bounded.sm_121a.sass", "bounded_nocause", true},
		{"bounded.sm_121a.cubin.hex", "bounded.sm_121a.sass", "counted", true},
		{"bounded.sm_121a.cubin.hex", "bounded.sm_121a.sass", "cta_barrier", true},
		{"bounded.sm_121a.cubin.hex", "bounded.sm_121a.sass", "unbounded", false},
		{"bounded.mutant.sm_121a.cubin.hex", "bounded.mutant.sm_121a.sass", "bounded", false},
	} {
		t.Run(tt.cubin+"/"+tt.kernel, func(t *testing.T) {
			im := readCubin(t, "testdata/waits/"+tt.cubin)
			listing, err := os.ReadFile("testdata/waits/" + tt.listing)
			if err != nil {
				t.Fatal(err)
			}
			d, err := sass.ParseString(string(listing))
			if err != nil {
				t.Fatal(err)
			}
			c, err := im.Contract(d.Function(tt.kernel), tt.kernel)
			if err != nil {
				t.Fatal(err)
			}
			ok, why := c.Derived(sass.ClauseWaits)
			if ok != tt.derived {
				t.Errorf("waits derived = %v (%s), want %v; waits %+v", ok, why, tt.derived, c.Waits)
			}
			if !ok && !strings.Contains(why, tt.kernel+" 0x70 unbounded") && !strings.Contains(why, tt.kernel+" 0xb0 unbounded") {
				t.Errorf("waits reason %q does not name the unbounded wait", why)
			}
		})
	}
}

func equalClauses(a, b []sass.Clause) bool {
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
	const listing = `
.section .text.tma,"ax",@progbits
.text.tma:
        /*0000*/                   LDC.64 R2, c[0x0][0x210] ;
        /*0010*/                   UTMALDG.2D [UR8], [UR4] ;
        /*0020*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR8+0x100], R0 ;
        /*0030*/                   LDS R4, [UR8] ;
        /*0040*/                   STG.E desc[UR6][R2.64], R4 ;
        /*0050*/                   EXIT ;
`
	d, err := sass.ParseString(listing)
	if err != nil {
		t.Fatal(err)
	}
	e, err := sass.ExtractEffects(d.Function("tma"), sass.ParamLayout{Base: 0x210, Size: 8, Params: ptrs(1)})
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
	im, err := sass.OpenCubin(b)
	if err != nil {
		t.Fatal(err)
	}
	listing, err := os.ReadFile("testdata/effects-sm90.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	c, err := im.Contract(d.Function("fill"), "fill")
	if err != nil {
		t.Fatal(err)
	}
	ok, why := c.Derived(sass.ClauseTarget)
	if ok || !strings.Contains(why, "no -arch option") {
		t.Errorf("Derived(target) = %v, %q; want not derived, no -arch option", ok, why)
	}
	if ok, why := c.Derived(sass.ClauseAccess); !ok {
		t.Errorf("Derived(access) = false, %q; want derived", why)
	}
}
