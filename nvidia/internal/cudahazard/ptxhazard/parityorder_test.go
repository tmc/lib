package ptxhazard

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"slices"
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
		if !slices.Equal(got, tt.want) {
			t.Errorf("%s: findings at lines %v, want %v", tt.side, got, tt.want)
		}
	}
}
