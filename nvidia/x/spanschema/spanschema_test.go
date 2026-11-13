package spanschema

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"go/build"
	"slices"
	"strings"
	"testing"
)

// digests records the digest of each vocabulary version (see digest). A
// change to a vocabulary must come with a new version and a new entry.
var digests = map[string]map[string]string{
	"core": {
		"1.21.0": "1c327aec96dec6b4610095535430a0a6058faf0cd3e74c079c5ed68e4f502e44",
		"1.22.0": "5fd2e1fa6422d08849ff34f785be32cb1fdf194b9e220c27b6fcb647c88d5e54",
		"1.23.0": "a17334f964de1eabf9e8b602dc3e280ba30c6c454c4fca7452e816a68433f85b",
	},
	"serve": {
		"1.0.0": "d5f6b6016a49b58ffa55344c0296429c1cf994799eff7f12ce15009effdc1ef7",
	},
}

// digest returns the SHA-256 of the named lists, each in order.
func digest(lists ...[]string) string {
	h := sha256.New()
	for _, list := range lists {
		fmt.Fprintf(h, "%d\n", len(list))
		for _, k := range list {
			fmt.Fprintf(h, "%s\n", k)
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func TestVersionsPinVocabulary(t *testing.T) {
	for _, tt := range []struct {
		part, version, got string
	}{
		{"core", Version, digest(Kinds(), KernelRoles(), core, coreFloats)},
		{"serve", ServeVersion, digest(serve, serveFloats)},
	} {
		want, ok := digests[tt.part][tt.version]
		if !ok {
			t.Errorf("%s version %s has no recorded digest; record %q", tt.part, tt.version, tt.got)
			continue
		}
		if tt.got != want {
			t.Errorf("%s vocabulary changed without a version bump: digest %s, %s records %s", tt.part, tt.got, tt.version, want)
		}
	}
}

func TestInventory(t *testing.T) {
	for _, tt := range []struct {
		name string
		list []string
	}{
		{"kinds", Kinds()}, {"kernel roles", KernelRoles()},
		{"core", core}, {"serve", serve}, {"core floats", coreFloats}, {"serve floats", serveFloats},
		{"keys", keys}, {"floats", floats},
	} {
		if !slices.IsSorted(tt.list) || len(slices.Compact(slices.Clone(tt.list))) != len(tt.list) {
			t.Errorf("%s are not sorted and unique", tt.name)
		}
	}
	for _, k := range core {
		if strings.HasPrefix(k, "serve.") {
			t.Errorf("serve key %q in the core vocabulary", k)
		}
	}
	for _, k := range coreFloats {
		if strings.HasPrefix(k, "serve.") || !contains(core, k) {
			t.Errorf("core float key %q is not a core key", k)
		}
	}
	for _, k := range serve {
		if !strings.HasPrefix(k, "serve.") {
			t.Errorf("non-serve key %q in the serve vocabulary", k)
		}
	}
	for _, k := range serveFloats {
		if !contains(serve, k) {
			t.Errorf("serve float key %q is not a serve key", k)
		}
	}
	if len(keys) != len(core)+len(serve) {
		t.Errorf("Keys has %d keys, want %d core + %d serve", len(keys), len(core), len(serve))
	}
}

func TestListsAreCopies(t *testing.T) {
	for _, f := range []func() []string{Keys, ServeKeys, FloatKeys, Kinds, KernelRoles} {
		l := f()
		first := l[0]
		l[0] = "mutated"
		if f()[0] != first {
			t.Fatal("registry is mutable through a returned list")
		}
	}
}

func TestValid(t *testing.T) {
	for _, tt := range []struct {
		key  string
		want bool
	}{
		{"iket.bogus", false}, {"op_gemm_ms", true}, {"op__ms", false},
		{"stall_memory_dependency_pct", true}, {"iket.matmul.p99_ns", true},
		{"iket.a.b.p99_ns", false}, {"iket..max_ns", false},
		{"request.id", true}, {"batch.row", true}, {"trace.step_id", false},
		{"payload_value", true}, {"iket.rmsnorm.payload_p50", true},
		{"iket.rmsnorm.block_reduce.payload_min", true}, {"iket.a.b.payload_max", true},
		{"iket.payload_p50", false}, {"iket.a..b.payload_p50", false},
		{"iket.a-b.payload_p50", false}, {"iket.a.payload_p99", false},
		{"serve.decode_rows", true}, {"serve.bogus", false}, {"CUDARuntimeVersion", true},
	} {
		if got := Valid(tt.key); got != tt.want {
			t.Errorf("Valid(%q) = %v, want %v", tt.key, got, tt.want)
		}
	}
}

func TestIsFloat(t *testing.T) {
	for _, tt := range []struct {
		key  string
		want bool
	}{
		{"wall_ms", true}, {"serve.request.e2e_ms", true}, {"serve.decode_rows", false},
		{"op_gemm_ms", true}, {"stall_wait_pct", true}, {"pcsamp.stall_wait_pct", true},
		{"iket.rmsnorm.payload_max", true}, {"iket.matmul.p99_ns", false},
		{"CUDARuntimeVersion", false}, {"bogus", false},
	} {
		if got := IsFloat(tt.key); got != tt.want {
			t.Errorf("IsFloat(%q) = %v, want %v", tt.key, got, tt.want)
		}
	}
}

// TestImportsOnlyStandardLibrary keeps the package a leaf: if its own
// imports are all standard, so is everything it depends on.
func TestImportsOnlyStandardLibrary(t *testing.T) {
	pkg, err := build.ImportDir(".", 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(pkg.Imports) == 0 {
		t.Fatal("found no imports; the check is not reading the package")
	}
	for _, path := range pkg.Imports {
		if !standard(path) {
			t.Errorf("imports %s, which is outside the standard library", path)
		}
	}
}

// standard reports whether path names a standard library package: its
// first element has no dot.
func standard(path string) bool {
	first, _, _ := strings.Cut(path, "/")
	return !strings.Contains(first, ".")
}

func TestStandard(t *testing.T) {
	for _, tt := range []struct {
		path string
		want bool
	}{
		{"strings", true}, {"crypto/sha256", true},
		{"github.com/tmc/lib/nvidia/x/cudaotlp", false}, {"golang.org/x/text", false},
	} {
		if got := standard(tt.path); got != tt.want {
			t.Errorf("standard(%q) = %v, want %v", tt.path, got, tt.want)
		}
	}
}
