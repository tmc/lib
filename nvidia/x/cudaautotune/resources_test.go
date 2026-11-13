package cudaautotune

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

type fakeFn struct {
	name                           string
	regs, smem, stack, spillStores int
	spillLoads                     int
}

// ptxasReport renders fns as ptxas -v output for arch and parses it, so
// the gate sees what ptxasinfo makes of a real report.
func ptxasReport(t testing.TB, arch string, fns ...fakeFn) *ptxasinfo.Report {
	t.Helper()
	r, err := ptxasinfo.Parse(strings.NewReader(ptxasText(arch, fns...)))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func ptxasText(arch string, fns ...fakeFn) string {
	var b strings.Builder
	b.WriteString("ptxas info    : 0 bytes gmem\n")
	for _, f := range fns {
		fmt.Fprintf(&b, "ptxas info    : Compiling entry function '%s' for '%s'\n", f.name, arch)
		fmt.Fprintf(&b, "ptxas info    : Function properties for %s\n", f.name)
		fmt.Fprintf(&b, "    %d bytes stack frame, %d bytes spill stores, %d bytes spill loads\n", f.stack, f.spillStores, f.spillLoads)
		fmt.Fprintf(&b, "ptxas info    : Used %d registers, used 0 barriers", f.regs)
		if f.smem > 0 {
			fmt.Fprintf(&b, ", %d bytes smem", f.smem)
		}
		b.WriteString("\n")
	}
	return b.String()
}

func TestResourceGate(t *testing.T) {
	const arch = "sm_121a"
	base := fakeFn{name: "k", regs: 32}
	threads := map[string]int{"k": 512}
	tests := []struct {
		name    string
		cand    fakeFn
		changes []string
		refuse  bool
	}{
		{"unchanged", base, nil, false},
		{"fewer registers", fakeFn{name: "k", regs: 24}, []string{"k registers 32->24"}, false},
		{"fewer resident blocks is reported", fakeFn{name: "k", regs: 128},
			[]string{"k registers 32->128", "k resident_blocks 3->1"}, false},
		{"new spill stores", fakeFn{name: "k", regs: 32, spillStores: 8, stack: 8},
			[]string{"k stack 0->8", "k spill_stores 0->8"}, true},
		{"new spill loads", fakeFn{name: "k", regs: 32, spillLoads: 4},
			[]string{"k spill_loads 0->4"}, true},
		{"register file overflow", fakeFn{name: "k", regs: 255},
			[]string{"k registers 32->255", "k resident_blocks 3->0"}, true},
		{"shared memory overflow", fakeFn{name: "k", regs: 32, smem: 200 << 10},
			[]string{"k shared 0->204800", "k resident_blocks 3->0"}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			changes, err := ResourceGate(arch, Compiled{ptxasReport(t, arch, base), threads}, Compiled{ptxasReport(t, arch, tt.cand), threads})
			if tt.refuse != errors.Is(err, ErrResource) {
				t.Fatalf("ResourceGate error = %v, want refusal %v", err, tt.refuse)
			}
			if !tt.refuse && err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, c := range changes {
				got = append(got, c.String())
			}
			if strings.Join(got, "; ") != strings.Join(tt.changes, "; ") {
				t.Errorf("changes = %q, want %q", got, tt.changes)
			}
		})
	}
}

func TestResourceGateErrors(t *testing.T) {
	const arch = "sm_121a"
	k := ptxasReport(t, arch, fakeFn{name: "k", regs: 32})
	k2 := ptxasReport(t, arch, fakeFn{name: "k", regs: 32}, fakeFn{name: "k2", regs: 32})
	tests := []struct {
		name      string
		arch      string
		threads   map[string]int
		inc, cand *ptxasinfo.Report
	}{
		{"kernel set changed", arch, map[string]int{"k": 128, "k2": 128}, k, k2},
		{"no thread count", arch, map[string]int{}, k, k},
		{"other arch", "sm_90a", map[string]int{"k": 128}, k, k},
		{"nil report", arch, map[string]int{"k": 128}, k, nil},
	}
	for _, tt := range tests {
		_, err := ResourceGate(tt.arch, Compiled{tt.inc, tt.threads}, Compiled{tt.cand, tt.threads})
		if err == nil || errors.Is(err, ErrResource) {
			t.Errorf("%s: ResourceGate = %v, want a non-refusal error", tt.name, err)
		}
	}
}

// TestResourceGateThreads checks that each side's residency uses its own
// block size, since block size is itself a common knob.
func TestResourceGateThreads(t *testing.T) {
	const arch = "sm_121a"
	r := ptxasReport(t, arch, fakeFn{name: "k", regs: 32})
	changes, err := ResourceGate(arch, Compiled{r, map[string]int{"k": 512}}, Compiled{r, map[string]int{"k": 1024}})
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(changes); got != "[k threads 512->1024 k resident_blocks 3->1]" {
		t.Errorf("changes = %s", got)
	}
}
