package ptxsync

import (
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"testing"
)

const header = ".version 8.8\n.target sm_121a\n.address_size 64\n"

func kernel(body string) []byte {
	return []byte(header + ".visible .entry k() {\n" + body + "\n}\n")
}

func TestCheck(t *testing.T) {
	tests := []struct {
		name, body string
		want       []uint8
		reason     string
	}{
		{"straight", "bar.sync 0; bar.cta.sync 0; barrier.cta.sync.aligned 15; ret;", []uint8{0, 0, 15}, ""},
		{"branches", "bra target; skip: bar.sync 1; ret; target: bar.sync 2; bra.uni skip;", []uint8{2, 1}, ""},
		{"scope", ".reg .b32 %r; { mov.b32 %r, %tid.x; bar.sync 0; } exit;", []uint8{0}, ""},
		{"guarded", "@%p bar.sync 0; ret;", nil, "unpredicated"},
		{"counted", "bar.sync 0, 32; ret;", nil, "participant count"},
		{"register", "bar.sync %r; ret;", nil, "immediate"},
		{"range", "bar.sync 16; ret;", nil, "immediate"},
		{"divergent", "@%p bra.uni done; bar.sync 0; done: ret;", nil, "CTA-wide uniformity"},
		{"loop", "again: bar.sync 0; bra again;", nil, "cycle"},
		{"missing", "bar.sync 0; bra nowhere;", nil, "unresolved"},
		{"duplicate", "start: bar.sync 0; start: ret;", nil, "duplicate label"},
		{"early exit", "@%p exit; bar.sync 0; ret;", nil, "not unconditional"},
		{"fallthrough", "bar.sync 0;", nil, "implicit exit"},
		{"indirect", "brx.idx %r, list; bar.sync 0; ret;", nil, "unmodeled instruction"},
		{"call", "call callee, (); bar.sync 0; ret;", nil, "unmodeled instruction"},
		{"fault", "trap; bar.sync 0; ret;", nil, "unmodeled instruction"},
		{"mbarrier", "bar.sync 0; mbarrier.try_wait.parity.shared.b64 %p, [%r], 0; ret;", nil, "phase and arrival balance"},
		{"proxy", "bar.sync 0; fence.proxy.async.shared::cta; ret;", nil, "proxy completion"},
		{"proxy copy", "bar.sync 0; cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r], [%g], 32, [%b]; ret;", nil, "mbarrier object identity"},
		{"atomics", "bar.sync 0; atom.acq_rel.gpu.global.add.u32 %r, [%a], 1; ret;", nil, "scope pairing"},
		{"legacy atomics", "bar.sync 0; atom.global.add.u32 %r, [%a], 1; ret;", nil, "scope pairing"},
		{"poll", "bar.sync 0; ld.relaxed.gpu.global.u32 %r, [%a]; ret;", nil, "scope pairing"},
		{"absent", "ret;", nil, "no full-CTA barrier"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			reports, err := Check(kernel(tt.body))
			if err != nil {
				t.Fatal(err)
			}
			if len(reports) != 1 || reports[0].Entry != "k" {
				t.Fatalf("reports = %+v", reports)
			}
			r := reports[0]
			if tt.reason != "" {
				if r.Status != Unknown || len(r.Barriers) != 0 || len(r.Findings) == 0 ||
					!strings.Contains(r.Findings[0].Reason, tt.reason) || r.Findings[0].Line <= 0 {
					t.Fatalf("report = %+v, want UNKNOWN containing %q", r, tt.reason)
				}
				return
			}
			if r.Status != Checked || len(r.Findings) != 0 {
				t.Fatalf("report = %+v, want CHECKED", r)
			}
			var ids []uint8
			for _, b := range r.Barriers {
				ids = append(ids, b.ID)
			}
			if !slices.Equal(ids, tt.want) {
				t.Errorf("barriers = %v, want %v", ids, tt.want)
			}
		})
	}
}

func TestMultiEntry(t *testing.T) {
	const module = ".func helper() { ret; }\n.entry first() { bar.sync 2; ret; }\n.entry second() { bar.sync 16; ret; }\n"
	reports, err := Check([]byte(header + module))
	if err != nil {
		t.Fatal(err)
	}
	if len(reports) != 2 || reports[0].Entry != "first" || reports[1].Entry != "second" ||
		reports[0].Status != Checked || reports[1].Status != Unknown {
		t.Fatalf("reports = %+v", reports)
	}
}

// TestLeanSchedule ties the checker to the finite abstract phase model on
// shared examples. It only runs when given a freshly built Lean executable.
func TestLeanSchedule(t *testing.T) {
	oracle := os.Getenv("PTXSYNC_LEAN")
	if oracle == "" {
		t.Skip("set PTXSYNC_LEAN to the fresh ptxsyncmodel executable")
	}
	tests := []struct {
		ptx   string
		model []string
	}{
		{"mov.b32 %r, %tid.x; bar.sync 0; bar.sync 1; ret;", []string{"step", "0", "1"}},
		{"bra join; bar.sync 1; join: barrier.cta.sync 2; bar.sync 2; ret;", []string{"2", "2"}},
		{"bar.sync 0; @%p bra skip; bar.sync 1; skip: ret;", []string{"0", "opaque", "1"}},
		{"bar.sync 16; ret;", []string{"16"}},
		{"bar.sync 15; ret;", []string{"15"}},
		{"ret;", nil},
	}
	for _, tt := range tests {
		reports, err := Check(kernel(tt.ptx))
		if err != nil {
			t.Fatal(err)
		}
		r := reports[0]
		got := r.Status.String()
		for _, b := range r.Barriers {
			got += " " + strconv.Itoa(int(b.ID))
		}
		out, err := exec.Command(oracle, tt.model...).CombinedOutput()
		if err != nil {
			t.Fatalf("oracle %v: %v: %s", tt.model, err, out)
		}
		if want := strings.TrimSpace(string(out)); got != want {
			t.Errorf("PTX %q got %q, model %v gives %q", tt.ptx, got, tt.model, want)
		}
	}
}

func ExampleCheck() {
	reports, err := Check([]byte(header + ".entry k() { bar.sync 0; ret; }"))
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(reports[0].Status, reports[0].Barriers[0].ID)
	// Output: CHECKED 0
}
