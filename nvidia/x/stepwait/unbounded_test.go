package stepwait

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
	"nvidia/x/egraph/expertparallel/tbo_megakernel.go:%[1]s_tbo_megakernel": 2,
	"nvidia/x/nvl72/ep_megakernel.go:%[1]s":                                 2,
	"nvidia/x/nvl72/ep_megakernel.go:eg_rack_ep_c2c_doorbell_handoff":       1,
	"nvidia/x/nvl72/wide_ep.go:eg_nvl72_multicast_barrier":                  1,
}

// countBounds lists the polling loops, by file and function, that bound
// themselves with a poll count Waits does not recognize, with the bound
// each must keep. A litmus test's spin is what it measures, so it keeps
// its own bound rather than moving to eg_wait_ge. TestNoUnboundedWaits
// accepts a listed loop only while the loop's own lines hold its bound,
// and fails on a listed loop it does not find.
var countBounds = map[string]string{
	// gives up after 2^24 polls, setting timedout
	"nvidia/x/cudalitmus/litmus.cu:spin": "n > (1L << 24)",
}

// boundLines is how many lines from a loop's for or while countBound reads.
const boundLines = 8

// countBound reports whether the boundLines lines of src from line hold
// bound.
func countBound(src string, line int, bound string) bool {
	lines := strings.Split(src, "\n")
	if line < 1 || line > len(lines) {
		return false
	}
	end := min(line-1+boundLines, len(lines))
	return strings.Contains(strings.Join(lines[line-1:end], "\n"), bound)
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
			case "testdata", "cudahostemu", ".git":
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
	root, err := filepath.Abs("../../..")
	if err != nil {
		t.Fatal(err)
	}
	found := map[string]int{}
	where := map[string][]string{}
	seen := map[string]bool{}
	counted := map[string]int{}
	total := 0
	for _, dir := range []string{"nvidia", "examples"} {
		sources(t, root, dir, func(rel string, line int, src string) {
			for _, w := range Waits(src) {
				key := rel + ":" + w.Func
				seen[key] = true
				total++
				if bound, ok := countBounds[key]; ok && !w.Bounded {
					counted[key]++
					if countBound(src, w.Line, bound) {
						continue
					}
					t.Errorf("%s:%d: the loop countBounds lists no longer holds its bound %q", rel, line+w.Line-1, bound)
				}
				if !w.Bounded {
					found[key]++
					where[key] = append(where[key], fmt.Sprintf("%s:%d", rel, line+w.Line-1))
				}
			}
		})
	}
	for k, bound := range countBounds {
		if counted[k] == 0 {
			t.Errorf("%s: countBounds lists a loop bounded by %q that the scan did not find; delete its line", k, bound)
		}
	}
	for _, k := range diffWaits(found, unboundedWaits) {
		t.Errorf("%s: %d unbounded waits %v, unboundedWaits lists %d; bound new waits with eg_wait_ge or eg_grid_barrier from stepwait.Header, and delete migrated ones from the list",
			k, found[k], where[k], unboundedWaits[k])
	}
	// The scan must see the bounded waits it is meant to accept, or a
	// broken walk or parser would pass every tree. The background role's
	// block loop is one: it polls a yield word and is bounded by its
	// budget, and a loop that stopped reading the word would not yield.
	for _, k := range []string{
		"nvidia/x/stepwait/stepwait.go:eg_wait_ge",
		"examples/llama-infer/megakernel_decode_source.go:serve_mega_grid_sync",
		"nvidia/x/cudamega/background.go:cudamega_background_role",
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
		{"header waits", Header(), ""},
		{"bounded kernel", Header() + `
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
	for _, w := range Waits(Header()) {
		if !w.Bounded {
			t.Errorf("Header: unbounded wait %+v", w)
		}
		n++
	}
	if n == 0 {
		t.Error("Waits(Header()) found no waits")
	}
}
