package servecert_test

import (
	"bufio"
	"fmt"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakv"
)

// TestKVModel ties the Lean model of the KV block allocator (lean/ServeCert/Kv.lean)
// to cudakv.BlockAllocator: it replays the model's traces through the Go
// allocator and compares each state with the one the model's kvtrace printed.
// Regenerate the golden file with
//
//	cd lean && lake exe kvtrace < testdata/kv.trace > testdata/kv.golden
func TestKVModel(t *testing.T) {
	trace, err := os.ReadFile("lean/testdata/kv.trace")
	if err != nil {
		t.Fatal(err)
	}
	golden, err := os.ReadFile("lean/testdata/kv.golden")
	if err != nil {
		t.Fatal(err)
	}
	got, err := replayKV(string(trace))
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Split(strings.TrimSuffix(string(golden), "\n"), "\n")
	if len(got) < 1000 {
		t.Fatalf("replayed %d ops; the trace should hold more than 1000", len(got))
	}
	for i := range max(len(got), len(want)) {
		var g, w string
		if i < len(got) {
			g = got[i]
		}
		if i < len(want) {
			w = want[i]
		}
		if g != w {
			t.Fatalf("op %d: Go and the Lean model differ\ngo:   %s\nlean: %s", i+1, g, w)
		}
	}
}

// replayKV runs trace through a cudakv.BlockAllocator and returns the
// state after each op in kvtrace's output format.
func replayKV(trace string) ([]string, error) {
	var (
		out  []string
		a    *cudakv.BlockAllocator
		seqs = make(map[int64]bool)
	)
	sc := bufio.NewScanner(strings.NewReader(trace))
	for line := 1; sc.Scan(); line++ {
		f := strings.Fields(sc.Text())
		if len(f) == 0 || strings.HasPrefix(f[0], "#") {
			continue
		}
		n := make([]int, len(f)-1)
		for i, s := range f[1:] {
			v, err := strconv.Atoi(s)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", line, err)
			}
			n[i] = v
		}
		if f[0] == "pool" {
			if len(n) != 2 {
				return nil, fmt.Errorf("line %d: pool takes 2 arguments", line)
			}
			a, seqs = cudakv.NewBlockAllocator(n[0], n[1]), make(map[int64]bool)
			continue
		}
		if a == nil {
			return nil, fmt.Errorf("line %d: op before pool", line)
		}
		var err error
		switch f[0] {
		case "alloc":
			if err = a.AllocSequence(int64(n[0]), n[2:], n[1]); err == nil {
				seqs[int64(n[0])] = true
			}
		case "append":
			err = a.AppendToken(int64(n[0]))
		case "free":
			a.FreeSequence(int64(n[0]))
			delete(seqs, int64(n[0]))
		case "retain":
			err = a.Retain(n)
		case "release":
			err = a.Release(n)
		default:
			return nil, fmt.Errorf("line %d: unknown op %q", line, f[0])
		}
		out = append(out, kvState(a, seqs, err))
	}
	return out, sc.Err()
}

func kvState(a *cudakv.BlockAllocator, seqs map[int64]bool, err error) string {
	var b strings.Builder
	if err != nil {
		b.WriteString("err")
	} else {
		b.WriteString("ok")
	}
	b.WriteString(" holders=")
	for i := range a.TotalBlocks() {
		h, _ := a.Holders(i)
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(h))
	}
	fmt.Fprintf(&b, " nfree=%d tables=", a.NumFreeBlocks())
	for i, s := range slices.Sorted(maps.Keys(seqs)) {
		if i > 0 {
			b.WriteByte(';')
		}
		fmt.Fprintf(&b, "%d:", s)
		for j, blk := range a.Table(s) {
			if j > 0 {
				b.WriteByte(',')
			}
			b.WriteString(strconv.Itoa(blk))
		}
	}
	return b.String()
}
