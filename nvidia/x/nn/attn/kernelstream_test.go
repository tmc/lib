package attn

import (
	"bytes"
	"flag"
	"fmt"
	"os"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite the golden files in testdata")

// The golden files hold egserve's output before the generator moved here
// (commit e8a675966): testdata/trajectory.cu is
// BuildCompilableSimpleTrajectoryCUDA of the simple trajectory, the same at
// every bucket M (1, 2, 4 and 8), and testdata/rewrite.txt is
// ApplySandboxRewriteKnobs for the cases in rewriteCases.

func TestTU(t *testing.T) {
	cands := KernelStreamCandidates()
	if len(cands) != 24 {
		t.Fatalf("len(KernelStreamCandidates()) = %d, want 24", len(cands))
	}
	for i, c := range cands {
		if c.Index != i {
			t.Errorf("candidate %d has Index %d", i, c.Index)
		}
		if len(c.Lines) != 30 {
			t.Errorf("candidate %d has %d lines, want 30", i, len(c.Lines))
		}
	}
	golden(t, "testdata/trajectory.cu", KernelStreamTU(cands))
}

func TestEntry(t *testing.T) {
	tu := KernelStreamTU(KernelStreamCandidates())
	entries := make(map[string]bool)
	for line := range strings.Lines(tu) {
		if !strings.HasPrefix(line, `extern "C" __global__ void __launch_bounds__(256, `) {
			continue
		}
		name, _, _ := strings.Cut(line[strings.Index(line, ") ")+2:], "(")
		entries[name] = true
	}
	for i := range 24 {
		if !entries[KernelStreamEntry(i)] {
			t.Errorf("KernelStreamTU declares no extern \"C\" entry %s", KernelStreamEntry(i))
		}
	}
	if got, want := strings.Count(tu, "__global__"), 24; got != want {
		t.Errorf("KernelStreamTU has %d __global__, want %d", got, want)
	}
}

// rewriteCases returns the inputs of testdata/rewrite.txt: base -1 is nil
// lines, which KernelStreamRewrite reads as the first candidate's.
func rewriteCases() (bases []int, combos [][]string) {
	rules := []string{"vec4_ldg128", "warp_shfl_bfly", "swizzle_128b", "reg_tile_2x4", "launch_bounds_4cta", "fast_math_mufu", "cp_async_2stage", "l2_evict_last"}
	combos = [][]string{nil, rules, {"bogus", "L2_EVICT_LAST", "l2_evict_last"}}
	for _, r := range rules {
		combos = append(combos, []string{r})
	}
	return []int{-1, 23}, combos
}

func TestRewrite(t *testing.T) {
	cands := KernelStreamCandidates()
	bases, combos := rewriteCases()
	var b strings.Builder
	for _, base := range bases {
		var lines []string
		if base >= 0 {
			lines = cands[base].Lines
		}
		before := strings.Join(lines, "\n")
		for _, c := range combos {
			out, applied := KernelStreamRewrite(lines, c)
			fmt.Fprintf(&b, "base=%d rules=%q applied=%q\n", base, c, applied)
			for _, l := range out {
				b.WriteString(l + "\n")
			}
		}
		if strings.Join(lines, "\n") != before {
			t.Errorf("KernelStreamRewrite modified candidate %d's lines", base)
		}
	}
	short := []string{"// x", "__device__ void y() {"}
	out, applied := KernelStreamRewrite(short, combos[1])
	fmt.Fprintf(&b, "short applied=%q\n", applied)
	for _, l := range out {
		b.WriteString(l + "\n")
	}
	golden(t, "testdata/rewrite.txt", b.String())
}

func golden(t *testing.T, path, got string) {
	t.Helper()
	if *update {
		if err := os.WriteFile(path, []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal([]byte(got), want) {
		t.Errorf("output differs from %s; if the change is intended, rerun with -update", path)
	}
}
