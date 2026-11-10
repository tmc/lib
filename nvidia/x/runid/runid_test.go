package runid

import (
	"reflect"
	"slices"
	"strings"
	"testing"
)

func full() ID {
	return ID{
		Commit:   strings.Repeat("a", 40),
		TreeHash: strings.Repeat("b", 40),
		Weights:  strings.Repeat("c", 64),
		Config:   strings.Repeat("d", 64),
		Settings: strings.Repeat("e", 64),
		Plan:     strings.Repeat("f", 64),
		Modules:  []string{strings.Repeat("1", 64), strings.Repeat("2", 64)},
		Arch:     "sm_89",
		Driver:   "580.173.02",
		Host:     Host{OS: "linux", Arch: "amd64", CPUs: 16},
	}
}

// leaves returns a pointer to every leaf field of v, by Go field path.
func leaves(v reflect.Value, prefix string) map[string]reflect.Value {
	out := map[string]reflect.Value{}
	for i := 0; i < v.NumField(); i++ {
		f, name := v.Field(i), prefix+v.Type().Field(i).Name
		if f.Kind() == reflect.Struct {
			for k, x := range leaves(f, name+".") {
				out[k] = x
			}
			continue
		}
		out[name] = f
	}
	return out
}

// TestEveryFieldChangesDigest mutates each struct field, found by
// reflection so that a field added without being hashed fails here, and
// requires the digest to change and Diff to name exactly one field.
func TestEveryFieldChangesDigest(t *testing.T) {
	base := full()
	n := 0
	for name := range leaves(reflect.ValueOf(&base).Elem(), "") {
		t.Run(name, func(t *testing.T) {
			id := full()
			id.Modules = slices.Clone(id.Modules)
			f := leaves(reflect.ValueOf(&id).Elem(), "")[name]
			switch f.Kind() {
			case reflect.String:
				f.SetString(strings.Repeat("9", len(f.String())))
			case reflect.Int:
				f.SetInt(f.Int() + 1)
			case reflect.Slice:
				f.Index(0).SetString(strings.Repeat("9", 64))
			default:
				t.Fatalf("unhandled kind %s", f.Kind())
			}
			if id.Digest() == base.Digest() {
				t.Fatal("digest did not change")
			}
			if d := Diff(base, id); len(d) != 1 {
				t.Fatalf("Diff = %v, want one change", d)
			}
		})
		n++
	}
	if n != len(base.fields()) {
		t.Fatalf("%d struct fields, %d hashed fields", n, len(base.fields()))
	}
}

func TestDiff(t *testing.T) {
	a, b := full(), full()
	if d := Diff(a, b); d != nil {
		t.Fatalf("Diff of equal IDs = %v", d)
	}
	b.Plan, b.Driver = strings.Repeat("0", 64), "590.1"
	want := []Change{{"plan", a.Plan, b.Plan}, {"driver", a.Driver, b.Driver}}
	if d := Diff(a, b); !reflect.DeepEqual(d, want) {
		t.Fatalf("Diff = %v, want %v", d, want)
	}
}

func TestModulesOrder(t *testing.T) {
	a, b := full(), full()
	b.Modules = []string{a.Modules[1], a.Modules[0]}
	if a.Digest() != b.Digest() || Diff(a, b) != nil {
		t.Fatal("module order changed the identity")
	}
	b.Modules = b.Modules[:1]
	if a.Digest() == b.Digest() {
		t.Fatal("dropped module kept the digest")
	}
}

// TestDigestStable pins the encoding: changing it silently would make
// recorded digests incomparable with new ones. The value was computed
// outside the package, with printf and shasum -a 256 over the documented
// "runid v1" line encoding.
func TestDigestStable(t *testing.T) {
	if got, want := full().Digest(), "8400f383fd56d71d3a05daa5cb20fccdefb9dae48ef9b6d80fb3c324f9b2a770"; got != want {
		t.Fatalf("Digest = %s, want %s", got, want)
	}
}

func TestMissing(t *testing.T) {
	if m := full().Missing(); m != nil {
		t.Fatalf("Missing = %v", m)
	}
	id := full()
	id.Weights, id.Host.CPUs, id.Modules = "", 0, nil
	if m, want := id.Missing(), []string{"weights", "modules", "host.cpus"}; !reflect.DeepEqual(m, want) {
		t.Fatalf("Missing = %v, want %v", m, want)
	}
	if (ID{}).Digest() == full().Digest() {
		t.Fatal("empty ID digest matches full")
	}
}

func TestValidate(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*ID)
		ok   bool
	}{
		{"full", func(*ID) {}, true},
		{"empty", func(id *ID) { *id = ID{} }, true},
		{"sha256 commit", func(id *ID) { id.Commit = strings.Repeat("a", 64) }, true},
		{"short commit", func(id *ID) { id.Commit = "abc123" }, false},
		{"upper weights", func(id *ID) { id.Weights = strings.Repeat("C", 64) }, false},
		{"40-digit plan", func(id *ID) { id.Plan = strings.Repeat("f", 40) }, false},
		{"non-hex config", func(id *ID) { id.Config = strings.Repeat("g", 64) }, false},
		{"bad module", func(id *ID) { id.Modules = []string{"x"} }, false},
		{"negative cpus", func(id *ID) { id.Host.CPUs = -1 }, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			id := full()
			tt.edit(&id)
			if err := id.Validate(); (err == nil) != tt.ok {
				t.Fatalf("Validate = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestSumJSON(t *testing.T) {
	a, err := SumJSON(map[string]any{"chunk": 512, "mode": "pd"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := SumJSON(map[string]any{"mode": "pd", "chunk": 512})
	c, _ := SumJSON(map[string]any{"mode": "pd", "chunk": 1024})
	if a != b || a == c || !isHex(a, []int{64}) {
		t.Fatalf("SumJSON: %s %s %s", a, b, c)
	}
}

func TestSum(t *testing.T) {
	got, err := Sum(strings.NewReader("abc"))
	if want := "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"; err != nil || got != want {
		t.Fatalf("Sum = %s, %v", got, err)
	}
}
