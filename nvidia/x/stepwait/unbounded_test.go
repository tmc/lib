package stepwait

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// A spinLoop is a device loop that polls memory another thread, CTA or
// the host writes.
type spinLoop struct {
	line    int
	fn      string // the enclosing device function; a Go format verb stays in
	bounded bool   // the loop reads a clock or counts its polls
}

var (
	loopStart  = regexp.MustCompile(`\b(while|for)\s*\(`)
	foreverFor = regexp.MustCompile(`^\([^;]*;\s*;[^;]*\)$`)
	// poll matches a load that sees other agents' stores: a volatile
	// pointer, a PTX ld with acquire, relaxed or volatile semantics, or
	// an acquire-load helper.
	poll        = regexp.MustCompile(`volatile\s+[\w\s]*\*|\bld(\.\w+)*\.(acquire|relaxed|volatile)\b|ld_acquire|load_acquire`)
	volatileVar = regexp.MustCompile(`volatile\s+[\w\s]*\*\s*(?:const\s+|__restrict__\s+)*(\w+)\s*[=,)]`)
	// bound matches what a bounded wait checks besides the word it
	// waits for: a clock, a deadline or budget, or a poll count.
	bound = regexp.MustCompile(`globaltimer|now_ns|clock64|deadline|budget|spin|backstop`)
	// qualifier matches what declares a device function, including the
	// macros, such as EG_DEV, that expand to __device__.
	qualifier = regexp.MustCompile(`__(?:device|global)__|\b[A-Z][A-Z0-9_]*_DEV\b`)
	call      = regexp.MustCompile(`((?:%(?:\[\d+\])?)?\w+)\s*\(`)
)

// stripComments blanks C comments outside string literals, keeping
// newlines, so that a comment can neither hide a loop nor bound one.
func stripComments(s string) string {
	b := []byte(s)
	for i := 0; i < len(b); i++ {
		switch {
		case b[i] == '"':
			for i++; i < len(b) && b[i] != '"' && b[i] != '\n'; i++ {
				if b[i] == '\\' {
					i++
				}
			}
		case b[i] == '/' && i+1 < len(b) && b[i+1] == '/':
			for ; i < len(b) && b[i] != '\n'; i++ {
				b[i] = ' '
			}
		case b[i] == '/' && i+1 < len(b) && b[i+1] == '*':
			for ; i < len(b) && !(b[i] == '*' && i+1 < len(b) && b[i+1] == '/'); i++ {
				if b[i] != '\n' {
					b[i] = ' '
				}
			}
			if i+1 < len(b) {
				b[i], b[i+1] = ' ', ' '
				i++
			}
		}
	}
	return string(b)
}

// closing returns the index of the bracket closing the one at s[i], or -1.
func closing(s string, i int) int {
	open, shut := s[i], map[byte]byte{'(': ')', '{': '}'}[s[i]]
	depth := 0
	for j := i; j < len(s); j++ {
		switch s[j] {
		case open:
			depth++
		case shut:
			if depth--; depth == 0 {
				return j
			}
		}
	}
	return -1
}

// opening returns the index of the '{' matching the '}' at s[i], or -1.
func opening(s string, i int) int {
	depth := 0
	for j := i; j >= 0; j-- {
		switch s[j] {
		case '}':
			depth++
		case '{':
			if depth--; depth == 0 {
				return j
			}
		}
	}
	return -1
}

// statement returns the block or single statement starting at s[i:].
func statement(s string, i int) string {
	j := i
	for j < len(s) && strings.ContainsRune(" \t\r\n", rune(s[j])) {
		j++
	}
	if j < len(s) && s[j] == '{' {
		if k := closing(s, j); k >= 0 {
			return s[j : k+1]
		}
		return s[j:]
	}
	if k := strings.IndexByte(s[j:], ';'); k >= 0 {
		return s[j : j+k+1]
	}
	return s[j:]
}

// withoutLoops blanks the loops nested in a loop's text after its first
// character, so that an outer loop is judged by its own polls and
// bounds; the nested ones are judged on their own.
func withoutLoops(text string) string {
	b := []byte(text)
	for _, m := range loopStart.FindAllStringIndex(text[1:], -1) {
		start := m[0] + 1
		if b[start] == ' ' {
			continue // inside a loop already blanked
		}
		shut := closing(text, m[1])
		if shut < 0 {
			continue
		}
		end := shut + 1 + len(statement(text, shut+1))
		for i := start; i < end && i < len(b); i++ {
			if b[i] != '\n' {
				b[i] = ' '
			}
		}
	}
	return string(b)
}

// spinLoops returns the polling loops in CUDA source src, whose first
// line is line 1.
func spinLoops(src string) []spinLoop {
	src = stripComments(src)
	var deref *regexp.Regexp
	if m := volatileVar.FindAllStringSubmatch(src, -1); m != nil {
		var names []string
		for _, v := range m {
			names = append(names, regexp.QuoteMeta(v[1]))
		}
		alt := strings.Join(names, "|")
		deref = regexp.MustCompile(`\*\s*(?:` + alt + `)\b|\b(?:` + alt + `)\s*(?:\[|->)`)
	}
	var loops []spinLoop
	for _, m := range loopStart.FindAllStringSubmatchIndex(src, -1) {
		open := m[1] - 1
		shut := closing(src, open)
		if shut < 0 {
			continue
		}
		cond := src[open : shut+1]
		var text string
		switch rest := strings.TrimLeft(src[shut+1:], " \t\r\n"); {
		case src[m[2]:m[3]] == "for":
			if !foreverFor.MatchString(cond) {
				continue
			}
			text = statement(src, shut+1)
		case strings.HasPrefix(rest, ";"):
			// The tail of a do-while: the body is the block before it.
			end := strings.LastIndexByte(src[:m[0]], '}')
			start := opening(src, end)
			if start < 0 || !regexp.MustCompile(`\bdo\s*$`).MatchString(src[:start]) {
				continue
			}
			text = src[start:end+1] + cond
		default:
			text = cond + statement(src, shut+1)
		}
		text = withoutLoops(text)
		if !poll.MatchString(text) && (deref == nil || !deref.MatchString(text)) {
			continue
		}
		fn := ""
		if q := qualifier.FindAllStringIndex(src[:m[0]], -1); q != nil {
			for _, c := range call.FindAllStringSubmatch(src[q[len(q)-1][1]:m[0]], -1) {
				if !strings.HasPrefix(c[1], "__") {
					fn = c[1]
					break
				}
			}
		}
		loops = append(loops, spinLoop{
			line:    1 + strings.Count(src[:m[0]], "\n"),
			fn:      fn,
			bounded: bound.MatchString(text),
		})
	}
	return loops
}

func TestSpinLoops(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want []spinLoop
	}{
		{"volatile do-while", `__device__ void w(const unsigned long long* p, unsigned long long want) {
    unsigned long long v;
    do { v = *(const volatile unsigned long long*)p; } while (v < want);
}`, []spinLoop{{3, "w", false}}},
		{"acquire while", `__device__ __forceinline__ void w(unsigned* p) {
    unsigned v = 0;
    while (v == 0) { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); }
}`, []spinLoop{{3, "w", false}}},
		{"volatile variable", `extern "C" __global__ void k(unsigned* p) {
    volatile unsigned* vp = p;
    while (*vp == 0u) {}
}`, []spinLoop{{3, "k", false}}},
		{"forever for", `__device__ void w(unsigned* p) {
    for (;;) { if (ld_acquire(p) != 0u) break; }
}`, []spinLoop{{2, "w", false}}},
		{"globaltimer bound", `__device__ void w(volatile unsigned* p, unsigned long long t0) {
    while (*p == 0u) { if (now() - t0 > 5) break; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); }
}`, []spinLoop{{2, "w", true}}},
		{"spin count bound", `__device__ void w(const unsigned* p) {
    for (unsigned spins = 0; ; ++spins) {}
    unsigned spins = 0;
    while (*(const volatile unsigned*)p == 0u && ++spins < 100u) {}
}`, []spinLoop{{4, "w", true}}},
		{"comment does not bound", `__device__ void w(const unsigned* p) {
    // waits until the deadline
    while (*(const volatile unsigned*)p == 0u) { /* no deadline here */ }
}`, []spinLoop{{3, "w", false}}},
		{"commented-out loop", `__device__ void w() {
    // while (*(volatile unsigned*)p == 0u) {}
}`, nil},
		{"counted for", `__device__ void w(volatile unsigned* p, int n) {
    for (int i = 0; i < n; ++i) { p[i] = 0u; }
}`, nil},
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
		got := spinLoops(tt.src)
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
	"nvidia/x/cudalayer/llama1b_megakernel.go:mega_grid_sync":               1,
	"nvidia/x/cudamega/llama.go:cudamega_ready_wait":                        1,
	"nvidia/x/egraph/contextparallel/pipeline_3d.go:eg_pp3d_p2p_wait_sys":   1,
	"nvidia/x/egraph/cudalower/ready.go:eg_ready_wait":                      1,
	"nvidia/x/egraph/cudalower/ready_sys.go:eg_ready_wait_sys":              2,
	"nvidia/x/egraph/expertparallel/tbo_megakernel.go:%[1]s_tbo_megakernel": 2,
	"nvidia/x/nvl72/ep_megakernel.go:%[1]s":                                 2,
	"nvidia/x/nvl72/ep_megakernel.go:eg_rack_ep_c2c_doorbell_handoff":       1,
	"nvidia/x/nvl72/wide_ep.go:eg_nvl72_multicast_barrier":                  1,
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
	total := 0
	for _, dir := range []string{"nvidia", "examples"} {
		sources(t, root, dir, func(rel string, line int, src string) {
			for _, l := range spinLoops(src) {
				key := rel + ":" + l.fn
				seen[key] = true
				total++
				if !l.bounded {
					found[key]++
					where[key] = append(where[key], fmt.Sprintf("%s:%d", rel, line+l.line-1))
				}
			}
		})
	}
	for _, k := range diffWaits(found, unboundedWaits) {
		t.Errorf("%s: %d unbounded waits %v, unboundedWaits lists %d; bound new waits with eg_wait_ge or eg_grid_barrier from stepwait.Header, and delete migrated ones from the list",
			k, found[k], where[k], unboundedWaits[k])
	}
	// The scan must see the bounded waits it is meant to accept, or a
	// broken walk or parser would pass every tree.
	for _, k := range []string{
		"nvidia/x/stepwait/stepwait.go:eg_wait_ge",
		"examples/llama-infer/megakernel_decode_source.go:serve_mega_grid_sync",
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
