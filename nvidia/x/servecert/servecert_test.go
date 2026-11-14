package servecert_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"io"
	"log"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/servecert"
)

// fixture returns cudasass's sm_90 effects cubin and its listing.
// A nil t, as from an example, makes a failure fatal through log.
func fixture(t testing.TB) ([]byte, *cudasass.Disassembly) {
	fatal := log.Fatal
	if t != nil {
		t.Helper()
		fatal = func(v ...any) { t.Fatal(v...) }
	}
	text, err := os.ReadFile("../cudasass/testdata/effects-sm90.cubin.hex")
	if err != nil {
		fatal(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		fatal(err)
	}
	listing, err := os.ReadFile("../cudasass/testdata/effects-sm90.sass")
	if err != nil {
		fatal(err)
	}
	dis, err := cudasass.ParseString(string(listing))
	if err != nil {
		fatal(err)
	}
	return cubin, dis
}

var (
	model    = []byte(`{"hidden_size":2048}`)
	settings = []byte(`{"serve.pdl":false}`)
)

func testManifest(t testing.TB) (*servecert.Manifest, servecert.Image) {
	t.Helper()
	cubin, dis := fixture(t)
	m := &servecert.Manifest{
		Version:  servecert.Version,
		Model:    servecert.Bind(model, nil, servecert.Tested),
		Settings: servecert.Bind(settings, nil, servecert.Tested),
		Receipts: map[string]servecert.Binding{"parity": servecert.Bind([]byte("tokens"), []byte("receipt"), servecert.NotRun)},
	}
	for _, name := range []string{"fill", "_Z5scalePfPKff"} {
		k, err := servecert.NewKernel(cubin, dis, name)
		if err != nil {
			t.Fatal(err)
		}
		m.Kernels = append(m.Kernels, k)
	}
	m.Sort()
	m.Data = []string{servecert.Bind([]byte("a cubin with no code"), nil, servecert.Tested).Covers}
	img := servecert.Image{Model: model, Settings: settings, Modules: []servecert.Module{{Cubin: cubin, Kernels: []string{"fill", "_Z5scalePfPKff"}}}}
	return m, img
}

func TestNewKernel(t *testing.T) {
	cubin, dis := fixture(t)
	k, err := servecert.NewKernel(cubin, dis, "_Z5scalePfPKff")
	if err != nil {
		t.Fatal(err)
	}
	if k.Target != "sm_90" || k.Label != servecert.Tested || len(k.Cubin) != 64 {
		t.Errorf("kernel = %+v", k)
	}
	for cl, why := range k.Clauses {
		if why != "" {
			t.Errorf("%s not derived: %s", cl, why)
		}
	}
	want := []servecert.Param{{Ordinal: 0, Align: 4, Write: true}, {Ordinal: 1, Align: 4, Read: true}}
	if !reflect.DeepEqual(k.Params, want) {
		t.Errorf("Params = %+v, want %+v", k.Params, want)
	}
	if err := k.Check(); err != nil {
		t.Errorf("Check: %v", err)
	}
	if _, err := servecert.NewKernel(cubin, dis, "missing"); err == nil {
		t.Error("NewKernel of a kernel not in the disassembly succeeded")
	}
}

func TestNewModule(t *testing.T) {
	cubin, dis := fixture(t)
	ks, err := servecert.NewModule(cubin, dis)
	if err != nil {
		t.Fatal(err)
	}
	if len(ks) != 2 {
		t.Fatalf("NewModule read %d entries, want 2", len(ks))
	}
	for _, k := range ks {
		if err := k.Check(); err != nil {
			t.Errorf("%s: %v", k.Name, err)
		}
	}

	// A function with no entry in the cubin is recorded, not left out.
	dis.Functions = append(dis.Functions, &cudasass.Function{Name: "helper"})
	ks, err = servecert.NewModule(cubin, dis)
	if err != nil {
		t.Fatal(err)
	}
	if len(ks) != 3 || ks[2].Name != "helper" || ks[2].Label != servecert.NotRun || ks[2].Check() == nil {
		t.Fatalf("entry for a function with no contract = %+v, want NOT_RUN and refused", ks[len(ks)-1])
	}
	if _, err := servecert.NewModule(cubin, &cudasass.Disassembly{}); err == nil {
		t.Error("NewModule of an empty disassembly succeeded")
	}
	if _, err := servecert.NewModule(cubin[:16], dis); err == nil {
		t.Error("NewModule of a truncated cubin succeeded")
	}
}

func TestRoundTrip(t *testing.T) {
	m, _ := testManifest(t)
	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	id, err := m.ID()
	if err != nil {
		t.Fatal(err)
	}
	got, err := servecert.Load(bytes.NewReader(buf.Bytes()), id)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, m) {
		t.Errorf("round trip changed the manifest:\n%+v\n%+v", got, m)
	}
	if _, err := servecert.Load(bytes.NewReader(buf.Bytes()), strings.Repeat("0", 64)); err == nil {
		t.Error("Load accepted a manifest with another ID")
	}
}

func TestDecodeRefuses(t *testing.T) {
	m, _ := testManifest(t)
	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	good := buf.String()
	k0, k1 := m.Kernels[0].Name, m.Kernels[1].Name
	for _, tt := range []struct{ name, old, new string }{
		{"unknown field", `"version": 1,`, `"version": 1, "extra": 0,`},
		{"other version", `"version": 1,`, `"version": 2,`},
		{"short hash", m.Model.Covers, m.Model.Covers[:63]},
		{"upper-case hash", m.Settings.Covers, strings.ToUpper(m.Settings.Covers)},
		{"unknown label", `"label": "NOT_RUN"`, `"label": "PASSED"`},
		{"kernels out of order", `"name": "` + k0 + `"`, `"name": "~` + k1 + `"`},
		{"missing clause", `"async": "",`, ``},
		{"trailing data", "}\n", "}\n{}"},
		{"data modules out of order", `"data": [`, `"data": ["ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",`},
		{"malformed data hash", `"data": [`, `"data": ["00",`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bad := strings.Replace(good, tt.old, tt.new, 1)
			if bad == good {
				t.Fatalf("edit %q does not apply", tt.old)
			}
			if _, err := servecert.Decode(strings.NewReader(bad)); err == nil {
				t.Errorf("Decode accepted %s", tt.name)
			}
		})
	}
	// A repeated entry would let a lookup find either copy.
	rep := *m
	rep.Kernels = append([]servecert.Kernel{m.Kernels[0]}, m.Kernels...)
	if err := rep.Encode(io.Discard); err == nil {
		t.Error("Encode accepted a repeated kernel")
	}
}

// TestCheckRefuses changes one covered artifact or one manifest field at a
// time; each change must make the image refused. A field the check does
// not read is caught by the pinned ID.
func TestCheckRefuses(t *testing.T) {
	m, img := testManifest(t)
	if err := m.Check(img); err != nil {
		t.Fatalf("Check of the certified image: %v", err)
	}
	flip := func(b []byte) []byte {
		c := bytes.Clone(b)
		c[len(c)/2] ^= 1
		return c
	}
	for _, tt := range []struct {
		name string
		img  func(*servecert.Image)
		man  func(*servecert.Manifest)
	}{
		{"model changed", func(i *servecert.Image) { i.Model = []byte(`{"hidden_size":4096}`) }, nil},
		{"settings changed", func(i *servecert.Image) { i.Settings = flip(i.Settings) }, nil},
		{"cubin changed", func(i *servecert.Image) { i.Modules[0].Cubin = flip(i.Modules[0].Cubin) }, nil},
		{"kernel not certified", func(i *servecert.Image) { i.Modules[0].Kernels = append(i.Modules[0].Kernels, "other") }, nil},
		{"model binding", nil, func(m *servecert.Manifest) { m.Model.Covers = m.Settings.Covers }},
		{"settings binding", nil, func(m *servecert.Manifest) { m.Settings.Covers = m.Model.Covers }},
		{"kernel cubin", nil, func(m *servecert.Manifest) { m.Kernels[0].Cubin = strings.Repeat("a", 64) }},
		{"kernel name", nil, func(m *servecert.Manifest) { m.Kernels[0].Name += "x" }},
		{"clause not derived", nil, func(m *servecert.Manifest) {
			m.Kernels[1].Clauses["access"] = "3 global accesses resolve to no parameter"
		}},
		{"clause missing", nil, func(m *servecert.Manifest) { delete(m.Kernels[1].Clauses, "target") }},
		{"unbounded wait", nil, func(m *servecert.Manifest) { m.Kernels[0].Waits = map[string]int{"unbounded": 1} }},
		{"unclassified wait", nil, func(m *servecert.Manifest) { m.Kernels[1].Waits = map[string]int{"unclassified": 2} }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, img := testManifest(t)
			if tt.img != nil {
				tt.img(&img)
			}
			if tt.man != nil {
				tt.man(m)
			}
			err := m.Check(img)
			var r *cudaadmit.Refusal
			if !errors.As(err, &r) || r.Kind != "certificate" {
				t.Fatalf("Check = %v, want a certificate refusal", err)
			}
		})
	}
}

// TestLoadRefusesEveryField edits each field Check does not read; the
// pinned ID refuses the edited manifest.
func TestLoadRefusesEveryField(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*servecert.Manifest)
	}{
		{"target", func(m *servecert.Manifest) { m.Kernels[0].Target = "sm_100" }},
		{"param align", func(m *servecert.Manifest) { m.Kernels[0].Params[0].Align = 16 }},
		{"kernel label", func(m *servecert.Manifest) { m.Kernels[0].Label = servecert.Proved }},
		{"model label", func(m *servecert.Manifest) { m.Model.Label = servecert.Proved }},
		{"receipt evidence", func(m *servecert.Manifest) {
			m.Receipts["parity"] = servecert.Bind([]byte("tokens"), []byte("other"), servecert.NotRun)
		}},
		{"receipt dropped", func(m *servecert.Manifest) { m.Receipts = nil }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, _ := testManifest(t)
			id, err := m.ID()
			if err != nil {
				t.Fatal(err)
			}
			tt.edit(m)
			var buf bytes.Buffer
			if err := m.Encode(&buf); err != nil {
				t.Fatal(err)
			}
			if _, err := servecert.Load(&buf, id); err == nil {
				t.Errorf("Load accepted a manifest with %s edited", tt.name)
			}
		})
	}
}

func TestClause(t *testing.T) {
	m, img := testManifest(t)
	cubin := img.Modules[0].Cubin
	other := bytes.Clone(cubin)
	other[len(other)/2] ^= 1
	c := m.Clause()
	for _, tt := range []struct {
		name    string
		s       cudaadmit.Subject
		refused bool
		err     bool
	}{
		{"certified kernel", cudaadmit.Subject{Point: cudaadmit.Load, Kernel: "fill", Native: cubin}, false, false},
		{"certified module", cudaadmit.Subject{Point: cudaadmit.Swap, Native: cubin}, false, false},
		{"other cubin", cudaadmit.Subject{Point: cudaadmit.Load, Kernel: "fill", Native: other}, true, true},
		{"other module", cudaadmit.Subject{Point: cudaadmit.Swap, Native: other}, true, true},
		{"kernel not in the cubin's entries", cudaadmit.Subject{Point: cudaadmit.Swap, Kernel: "other", Native: cubin}, true, true},
		{"no native image", cudaadmit.Subject{Point: cudaadmit.Load, Kernel: "fill"}, false, true},
		{"bind", cudaadmit.Subject{Point: cudaadmit.Bind, Kernel: "fill"}, false, false},
		{"swap of bindings", cudaadmit.Subject{Point: cudaadmit.Swap, Kernel: "fill", Args: []any{1}}, false, false},
		{"bind with another image", cudaadmit.Subject{Point: cudaadmit.Bind, Kernel: "fill", Native: other}, true, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := c.Check(tt.s)
			var r *cudaadmit.Refusal
			if (err != nil) != tt.err || errors.As(err, &r) != tt.refused {
				t.Errorf("Check = %v, want error %v, refusal %v", err, tt.err, tt.refused)
			}
		})
	}
	if c.Kind() != "certificate" {
		t.Errorf("Kind = %q", c.Kind())
	}

	// A module that holds no code is admitted as a data module only.
	data := []byte("a cubin with no code")
	var r *cudaadmit.Refusal
	for _, tt := range []struct {
		m  *servecert.Manifest
		s  cudaadmit.Subject
		ok bool
	}{
		{m, cudaadmit.Subject{Point: cudaadmit.Load, Native: data}, true},
		{m, cudaadmit.Subject{Point: cudaadmit.Load, Kernel: "fill", Native: data}, false},
	} {
		if err := tt.m.Clause().Check(tt.s); (err == nil) != tt.ok || err != nil && !errors.As(err, &r) {
			t.Errorf("data module %+v: Check = %v, want ok=%v", tt.s, err, tt.ok)
		}
	}

	// A module is refused if any of its certified kernels fails the check.
	bad := *m
	bad.Kernels = slices.Clone(m.Kernels)
	bad.Kernels[1].Waits = map[string]int{cudasass.WaitUnbounded.String(): 1}
	if err := bad.Clause().Check(cudaadmit.Subject{Point: cudaadmit.Load, Native: cubin}); !errors.As(err, &r) {
		t.Errorf("module with an unbounded wait in one kernel: Check = %v, want refused", err)
	}
}

func FuzzDecode(f *testing.F) {
	m, _ := testManifest(f)
	var buf bytes.Buffer
	if err := m.Encode(&buf); err != nil {
		f.Fatal(err)
	}
	f.Add(buf.Bytes())
	f.Add([]byte(`{"version":1}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		m, err := servecert.Decode(bytes.NewReader(data))
		if err != nil {
			return
		}
		var out bytes.Buffer
		if err := m.Encode(&out); err != nil {
			t.Fatalf("decoded manifest does not encode: %v", err)
		}
		m2, err := servecert.Decode(&out)
		if err != nil {
			t.Fatalf("re-encoded manifest does not decode: %v", err)
		}
		if !reflect.DeepEqual(m, m2) {
			t.Fatalf("round trip changed the manifest")
		}
	})
}

// TestTargetSuffix pins that a certificate entry certifies only the
// target it records, suffix included: an entry for sm_90 does not
// certify sm_90a code, which runs only on compute capability 9.0, and
// an entry for sm_90a does not certify plain sm_90 code.
func TestTargetSuffix(t *testing.T) {
	plain, dis := fixture(t)
	i := bytes.Index(plain, []byte("-arch sm_90 \x00"))
	if i < 0 {
		t.Fatal("fixture records no -arch sm_90 option")
	}
	arch := bytes.Clone(plain)
	copy(arch[i:], "-arch sm_90a\x00")
	for _, tt := range []struct {
		name   string
		cubin  []byte
		target string // recorded in the entry; "" keeps what NewKernel read
		ok     bool
	}{
		{"sm_90 entry, sm_90 code", plain, "", true},
		{"sm_90a entry, sm_90a code", arch, "", true},
		{"sm_90 entry, sm_90a code", arch, "sm_90", false},
		{"sm_90a entry, sm_90 code", plain, "sm_90a", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			k, err := servecert.NewKernel(tt.cubin, dis, "fill")
			if err != nil {
				t.Fatal(err)
			}
			if tt.target != "" {
				k.Target = tt.target
			}
			m := &servecert.Manifest{
				Version:  servecert.Version,
				Model:    servecert.Bind(model, nil, servecert.Tested),
				Settings: servecert.Bind(settings, nil, servecert.Tested),
				Kernels:  []servecert.Kernel{k},
			}
			img := servecert.Image{Model: model, Settings: settings, Modules: []servecert.Module{{Cubin: tt.cubin, Kernels: []string{"fill"}}}}
			var r *cudaadmit.Refusal
			if err := m.Check(img); (err == nil) != tt.ok || err != nil && !errors.As(err, &r) {
				t.Errorf("Check = %v, want ok=%v", err, tt.ok)
			}
			for _, s := range []cudaadmit.Subject{
				{Point: cudaadmit.Load, Kernel: "fill", Native: tt.cubin},
				{Point: cudaadmit.Load, Native: tt.cubin},
			} {
				if err := m.Clause().Check(s); (err == nil) != tt.ok || err != nil && !errors.As(err, &r) {
					t.Errorf("Clause().Check(kernel %q) = %v, want ok=%v", s.Kernel, err, tt.ok)
				}
			}
		})
	}
	k, err := servecert.NewKernel(arch, dis, "fill")
	if err != nil {
		t.Fatal(err)
	}
	if k.Target != "sm_90a" {
		t.Errorf("NewKernel target = %q, want sm_90a", k.Target)
	}
}
