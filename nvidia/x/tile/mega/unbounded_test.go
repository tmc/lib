package mega

import (
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

func TestWaits(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want []Wait
	}{
		{"volatile do-while", `__device__ void w(const unsigned long long* p, unsigned long long want) {
    unsigned long long v;
    do { v = *(const volatile unsigned long long*)p; } while (v < want);
}`, []Wait{{3, "w", false}}},
		{"acquire while", `__device__ __forceinline__ void w(unsigned* p) {
    unsigned v = 0;
    while (v == 0) { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); }
}`, []Wait{{3, "w", false}}},
		{"volatile variable", `extern "C" __global__ void k(unsigned* p) {
    volatile unsigned* vp = p;
    while (*vp == 0u) {}
}`, []Wait{{3, "k", false}}},
		{"forever for", `__device__ void w(unsigned* p) {
    for (;;) { if (ld_acquire(p) != 0u) break; }
}`, []Wait{{2, "w", false}}},
		{"globaltimer bound", `__device__ void w(volatile unsigned* p, unsigned long long t0) {
    while (*p == 0u) { if (now() - t0 > 5) break; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); }
}`, []Wait{{2, "w", true}}},
		{"spin count bound", `__device__ void w(const unsigned* p) {
    for (unsigned spins = 0; ; ++spins) {}
    unsigned spins = 0;
    while (*(const volatile unsigned*)p == 0u && ++spins < 100u) {}
}`, []Wait{{4, "w", true}}},
		{"comment does not bound", `__device__ void w(const unsigned* p) {
    // waits until the deadline
    while (*(const volatile unsigned*)p == 0u) { /* no deadline here */ }
}`, []Wait{{3, "w", false}}},
		{"commented-out loop", `__device__ void w() {
    // while (*(volatile unsigned*)p == 0u) {}
}`, nil},
		{"counted for", `__device__ void w(volatile unsigned* p, int n) {
    for (int i = 0; i < n; ++i) { p[i] = 0u; }
}`, nil},
		{"polling for condition", `__device__ void w(const unsigned* p, unsigned long long deadline) {
    volatile const unsigned* vp = p;
    for (unsigned n = 1u; *vp == 0u; ++n) { if ((n & 63u) == 0u && now() > deadline) break; }
    for (int i = 0; *vp == 0u; ++i) {}
}`, []Wait{{3, "w", true}, {4, "w", false}}},
		{"poll count gates the abort word only", `__device__ bool w(unsigned long long* ready, volatile unsigned* vabort, unsigned cur) {
    volatile unsigned long long* vready = (volatile unsigned long long*)ready;
    unsigned stop = 0u;
    for (unsigned int spins = 1u; (unsigned int)(*vready >> 32) == cur; ++spins) {
        if ((spins & 63u) == 0u && (stop = *vabort) != 0u) break;
    }
    for (unsigned int n = 1u; (unsigned int)(*vready >> 32) == cur; ++n) {
        if ((n & 63u) == 0u && (stop = *vabort) != 0u) break;
    }
    return stop != 0u;
}`, []Wait{{4, "w", false}, {7, "w", false}}},
		{"poll count compared to a limit", `__device__ unsigned w(volatile unsigned* p, unsigned long long limit) {
    for (unsigned long long spins = 1ull;; ++spins) { if (*p != 0u) return 0u; if (spins == limit) return 1u; }
    for (unsigned long long n = 1ull;; ++n) { if (*p != 0u) return 0u; if (n == limit) return 1u; }
    for (unsigned left = 100u; *p == 0u; left--) { if (left == 0u) return 1u; }
}`, []Wait{{2, "w", true}, {3, "w", true}, {4, "w", true}}},
		{"CAS retry", `__device__ void w(unsigned long long* p, unsigned long long x) {
    unsigned long long old = *p;
    while (true) {
        unsigned long long a = atomicCAS(p, old, old ^ x);
        if (a == old) break;
        old = a;
    }
}`, nil},
		{"mbarrier wait", `__device__ void w(unsigned s) {
    unsigned done = 0;
    while (!done) { asm volatile("mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;" : "=r"(done) : "r"(s)); }
}`, nil},
		{"second volatile declarator", `__device__ void w(unsigned long long* mail) {
    volatile unsigned long long *ping = mail + f(1, 2), *pong = ping + 1;
    while (*pong == 0ull) {}
}`, []Wait{{3, "w", false}}},
		{"only starred declarators are volatile pointers", `__device__ void w(volatile unsigned* a, unsigned* b, unsigned* c) {
    volatile unsigned *x = g(a, *c), y = 0u;
    while (*b == 0u) {}
    while (*c == 0u) {}
}`, nil},
		{"clock helper bound", `__device__ __forceinline__ unsigned long long clk() {
    unsigned long long c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c));
    return c;
}
__device__ unsigned w(volatile unsigned* p) {
    unsigned long long c0 = clk();
    while (*p == 0u) { if (clk() - c0 > 100ull) return 1u; }
    return 0u;
}`, []Wait{{8, "w", true}}},
		{"helper reading no clock", `__device__ unsigned long long clk() { return 0ull; }
__device__ unsigned w(volatile unsigned* p) {
    unsigned long long c0 = clk();
    while (*p == 0u) { if (clk() - c0 > 100ull) return 1u; }
    return 0u;
}`, []Wait{{4, "w", false}}},
		{"clock variable compared", `__device__ void w(volatile unsigned* p, unsigned long long t0) {
    unsigned long long t;
    while (*p == 0u) { t = clock64(); if (t - t0 > 99ull) break; }
}`, []Wait{{3, "w", true}}},
		{"clock read but never compared", `__device__ void w(volatile unsigned* p, unsigned long long* t) {
    while (*p == 0u) { *t = clock64(); }
    while (*p == 0u) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*t)); }
    unsigned long long budget = 0ull;
    while (*p == 0u) { budget += 1ull; }
}`, []Wait{{2, "w", false}, {3, "w", false}, {5, "w", false}}},
	}
	for _, tt := range tests {
		got := Waits(tt.src)
		if len(got) != len(tt.want) {
			t.Errorf("%s: %+v, want %+v", tt.name, got, tt.want)
			continue
		}
		for i := range got {
			if got[i] != tt.want[i] {
				t.Errorf("%s: %+v, want %+v", tt.name, got, tt.want)
				break
			}
		}
	}
}

// unboundedWaits lists the device waits that have no deadline yet, by
// file and function, with how many each holds. TestNoUnboundedWaits fails
// on any wait not listed, and on a listed one that is gone or has moved,
// so the list only shrinks: migrate a wait to eg_wait_ge or
// eg_grid_barrier and delete its line.
var unboundedWaits = map[string]int{
	"nvidia/x/nn/moe/tbo_megakernel.go:%[1]s_tbo_megakernel":          2,
	"nvidia/x/nvl72/ep_megakernel.go:%[1]s":                           2,
	"nvidia/x/nvl72/ep_megakernel.go:eg_rack_ep_c2c_doorbell_handoff": 1,
	"nvidia/x/nvl72/wide_ep.go:eg_nvl72_multicast_barrier":            1,
}

// sources calls f with each production CUDA source unit under root/dir:
// .cu, .cuh and .h files, and the string literals of .go files that hold
// device code. It skips tests, testdata and cudahostemu, whose waits are
// the emulator's own and have their own backstop.
func sources(t *testing.T, root, dir string, f func(rel string, line int, src string)) {
	err := filepath.WalkDir(filepath.Join(root, dir), func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case "testdata", "cudahostemu", "hostemu", ".git":
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		ext := filepath.Ext(name)
		if strings.HasSuffix(name, "_test.go") || (ext != ".go" && ext != ".cu" && ext != ".cuh" && ext != ".h") {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if !qualifier.Match(data) {
			return nil
		}
		rel, _ := filepath.Rel(root, path)
		rel = filepath.ToSlash(rel)
		if ext != ".go" {
			f(rel, 1, string(data))
			return nil
		}
		fset := token.NewFileSet()
		file, err := parser.ParseFile(fset, path, data, parser.SkipObjectResolution)
		if err != nil {
			return err
		}
		ast.Inspect(file, func(n ast.Node) bool {
			lit, ok := n.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			s, err := strconv.Unquote(lit.Value)
			if err == nil && qualifier.MatchString(s) {
				f(rel, fset.Position(lit.Pos()).Line, s)
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// TestNoUnboundedWaits scans the kernels in nvidia and examples for
// polling loops with no clock or poll-count bound.
func TestNoUnboundedWaits(t *testing.T) {
	root, err := filepath.Abs("../../../..")
	if err != nil {
		t.Fatal(err)
	}
	found := map[string]int{}
	where := map[string][]string{}
	seen := map[string]bool{}
	total := 0
	for _, dir := range []string{"nvidia", "examples"} {
		sources(t, root, dir, func(rel string, line int, src string) {
			for _, w := range Waits(src) {
				key := rel + ":" + w.Func
				seen[key] = true
				total++
				if !w.Bounded {
					found[key]++
					where[key] = append(where[key], fmt.Sprintf("%s:%d", rel, line+w.Line-1))
				}
			}
		})
	}
	wantUnbounded := make(map[string]int, len(unboundedWaits))
	nvl72Moved := false
	if _, err := os.Stat(filepath.Join(root, "nvidia/x/fabric/nvl72")); err == nil {
		nvl72Moved = true
	}
	for k, v := range unboundedWaits {
		if nvl72Moved && strings.HasPrefix(k, "nvidia/x/nvl72/") {
			k = "nvidia/x/fabric/nvl72/" + strings.TrimPrefix(k, "nvidia/x/nvl72/")
		}
		wantUnbounded[k] = v
	}
	for _, k := range diffWaits(found, wantUnbounded) {
		t.Errorf("%s: %d unbounded waits %v, unboundedWaits lists %d; bound new waits with eg_wait_ge or eg_grid_barrier from stepwait.Header, and delete migrated ones from the list",
			k, found[k], where[k], wantUnbounded[k])
	}
	// The scan must see the bounded waits it is meant to accept, or a
	// broken walk or parser would pass every tree. The background role's
	// block loop is one: it polls a yield word and is bounded by its
	// budget, and a loop that stopped reading the word would not yield.
	for _, k := range []string{
		"nvidia/x/tile/mega/stepwait.go:eg_wait_ge",
		"examples/llama-infer/megakernel_decode_source.go:serve_mega_grid_sync",
		"nvidia/x/tile/mega/background.go:cudamega_background_role",
	} {
		if !seen[k] {
			t.Errorf("scan did not find the bounded wait in %s", k)
		}
	}
	unbounded := 0
	for _, n := range found {
		unbounded += n
	}
	t.Logf("%d polling loops, %d unbounded in %d functions", total, unbounded, len(found))
}

// diffWaits returns, sorted, the keys whose count in found differs from
// the one in listed, where a missing key counts zero.
func diffWaits(found, listed map[string]int) []string {
	var keys []string
	for k, n := range found {
		if listed[k] != n {
			keys = append(keys, k)
		}
	}
	for k, n := range listed {
		if found[k] != n && found[k] == 0 {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	return keys
}

func TestDiffWaits(t *testing.T) {
	tests := []struct {
		name          string
		found, listed map[string]int
		want          []string
	}{
		{"equal", map[string]int{"a": 1, "b": 2}, map[string]int{"a": 1, "b": 2}, nil},
		{"new wait", map[string]int{"a": 1, "c": 1}, map[string]int{"a": 1}, []string{"c"}},
		{"one more", map[string]int{"a": 2}, map[string]int{"a": 1}, []string{"a"}},
		{"one fewer", map[string]int{"a": 1}, map[string]int{"a": 2}, []string{"a"}},
		{"migrated", map[string]int{}, map[string]int{"a": 1, "b": 1}, []string{"a", "b"}},
	}
	for _, tt := range tests {
		got := diffWaits(tt.found, tt.listed)
		if strings.Join(got, ",") != strings.Join(tt.want, ",") {
			t.Errorf("%s: diffWaits = %q, want %q", tt.name, got, tt.want)
		}
	}
}

func TestCheckWaits(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want string // "" if accepted
	}{
		{"header waits", StepWaitHeader(), ""},
		{"bounded kernel", StepWaitHeader() + `
extern "C" __global__ void step(unsigned long long* ready, unsigned* abort, unsigned long long budget_ns) {
    if (eg_wait_ge(ready, 1ull, eg_now_ns() + budget_ns, abort, 0ull) != 0u) return;
}`, ""},
		{"no waits", `extern "C" __global__ void k(float* x) { x[threadIdx.x] = 0.f; }`, ""},
		{"unbounded spin", `extern "C" __global__ void k(const unsigned* flag) {
    while (*(const volatile unsigned*)flag == 0u) {}
}`, "k at line 2 polls"},
		{"two unbounded", `__device__ void a(const unsigned* p) {
    do {} while (*(const volatile unsigned*)p == 0u);
}
__device__ void b(unsigned* p) {
    for (;;) { if (ld_acquire(p)) break; }
}`, "a at line 2, b at line 5 polls"},
	}
	for _, tt := range tests {
		err := CheckWaits(tt.src)
		switch {
		case tt.want == "" && err != nil:
			t.Errorf("%s: CheckWaits = %v, want nil", tt.name, err)
		case tt.want != "" && (!errors.Is(err, ErrUnboundedWait) || !strings.Contains(err.Error(), tt.want)):
			t.Errorf("%s: CheckWaits = %v, want ErrUnboundedWait containing %q", tt.name, err, tt.want)
		}
	}
	// Header must hold the bounded waits CheckWaits accepts, or the
	// header case above passes on an empty scan.
	n := 0
	for _, w := range Waits(StepWaitHeader()) {
		if !w.Bounded {
			t.Errorf("Header: unbounded wait %+v", w)
		}
		n++
	}
	if n == 0 {
		t.Error("Waits(Header()) found no waits")
	}
}
