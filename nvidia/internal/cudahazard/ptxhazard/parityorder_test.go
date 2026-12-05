package ptxhazard

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func TestParityOrder(t *testing.T) {
	checkFixtures(t, "testdata/parityorder", ruleParityOrder)
}

// TestParityOrderUpstream checks FA3 #3193 on real compiler output: flash-attention
// 68bd095 hopper/instantiations/flash_fwd_hdim128_bf16_sm90.cu compiled to PTX
// for sm_90a, as is (bug) and with the issue's __syncwarp() after the wait at
// mainloop_fwd_sm90_tma_gmma_ws.hpp:859 (fix). Set PARITY_3193 to the
// directory holding bug/sm90a.ptx and fix/sm90a.ptx.
//
// Of the ten kernels, the wait can miss its phase in the two with the static
// persistent scheduler. In the eight with a dynamic persistent scheduler,
// plain or varlen, the consumers sync on a named barrier before they arrive
// on O, and warp 0 arrives on it only after a warp-aligned bar.sync that
// follows the wait.
func TestParityOrderUpstream(t *testing.T) {
	dir := os.Getenv("PARITY_3193")
	if dir == "" {
		t.Skip("PARITY_3193 not set")
	}
	for _, tt := range []struct {
		side, sha string
		want      []int
	}{
		{"bug", "5c92fa39437499c6594dafccf46fea1f0559e670f2e55fd7f5a0eb8b2cbd048c", []int{118724, 126136}},
		{"fix", "e09dcb50dc6f745265a1c392dc92513e1444985cbd9b5f62f51d0249a51bb47a", nil},
	} {
		src, err := os.ReadFile(filepath.Join(dir, tt.side, "sm90a.ptx"))
		if err != nil {
			t.Fatal(err)
		}
		if sum := fmt.Sprintf("%x", sha256.Sum256(src)); sum != tt.sha {
			t.Fatalf("%s: sha256 %s, want %s", tt.side, sum, tt.sha)
		}
		if got := parityOrderLines(t, src); !slices.Equal(got, tt.want) {
			t.Errorf("%s: findings at lines %v, want %v", tt.side, got, tt.want)
		}
	}
}

// TestParityOrderFP8 checks that the rule stays silent on an FA3 fp8
// e4m3 forward kernel pair (hdim 128/224) and says why. Set PARITY_FP8
// to the path of its PTX; the test checks the file's sha256.
//
// In the static-scheduler kernel the chain from the elected lane's TMA
// to the arrive on O waits on the barrier of the transposed V tile,
// which every lane of the producer warp arrives on after its wait on O
// (line 15535). A lagging lane therefore holds the chain back. With
// those arrives deleted, the wait must be reported. The wait at line
// 8754, in the dynamic-scheduler kernel, is held by the same arrives and
// also by the scheduler's named barrier 5 (line 7810), as in
// TestParityOrderUpstream; with both deleted, it must be reported too.
func TestParityOrderFP8(t *testing.T) {
	path := os.Getenv("PARITY_FP8")
	if path == "" {
		t.Skip("PARITY_FP8 not set")
	}
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	const sha = "b24b0df3ffa9c5726ed878ebff98de439707f296356838fec7f909e631a44d8c"
	if sum := fmt.Sprintf("%x", sha256.Sum256(src)); sum != sha {
		t.Fatalf("sha256 %s, want %s", sum, sha)
	}
	if got := parityOrderLines(t, src); len(got) != 0 {
		t.Errorf("findings at lines %v, want none", got)
	}

	// Delete every lane's arrive on the transposed-V barrier, smem+190544.
	addr := regexp.MustCompile(`add\.s32\s+(%r\d+), %r\d+, 190544;`)
	arrive := regexp.MustCompile(`^\s*mbarrier\.arrive\.shared::cta\.b64 _, \[(%r\d+)\];`)
	lines := strings.Split(string(src), "\n")
	reg, n := "", 0
	for i, l := range lines {
		if m := addr.FindStringSubmatch(l); m != nil {
			reg = m[1]
		}
		if m := arrive.FindStringSubmatch(l); m != nil && m[1] == reg {
			lines[i] = ""
			n++
		}
	}
	if n != 4 {
		t.Fatalf("deleted %d arrives on smem+190544, want 4", n)
	}
	if got, want := parityOrderLines(t, []byte(strings.Join(lines, "\n"))), []int{15535}; !slices.Equal(got, want) {
		t.Errorf("without the lanes' arrives: findings at lines %v, want %v", got, want)
	}

	// Also delete the dynamic scheduler's bar.sync on named barrier 5.
	const sync = 7810
	if l := strings.TrimSpace(lines[sync-1]); l != "bar.sync %r1467, %r1470;" {
		t.Fatalf("line %d is %q, want the named barrier 5 sync", sync, l)
	}
	lines[sync-1] = ""
	if got, want := parityOrderLines(t, []byte(strings.Join(lines, "\n"))), []int{8754, 15535}; !slices.Equal(got, want) {
		t.Errorf("without the arrives and bar.sync 5: findings at lines %v, want %v", got, want)
	}
}

// parityOrderLines returns the sorted lines of the parity-order findings
// in src.
func parityOrderLines(t *testing.T, src []byte) []int {
	t.Helper()
	m, err := ptxast.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	var got []int
	for _, f := range m.Funcs() {
		if f.Body == nil {
			continue
		}
		c := newPTXCheck(m, f)
		checkParityOrder(c)
		for s := range c.findings {
			got = append(got, s.Line)
		}
	}
	slices.Sort(got)
	return got
}
