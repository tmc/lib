package cudasass

import (
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// TestSubroutineMatchesNvdisasm checks the body [CFG.Waits] follows for
// each call against nvdisasm's own: its -bbcfg output draws each
// subroutine as a cluster of its own, and the instructions of that
// cluster must be exactly those of the blocks the CALL enters, whether or
// not the analysis can then follow it.
func TestSubroutineMatchesNvdisasm(t *testing.T) {
	tests := []struct {
		listing, dot string
		calls        int
	}{
		{"testdata/waits/call.sm_121a.sass", "testdata/waits/call.sm_121a.bbcfg.dot", 7},
		{"testdata/liverange/defsuses.sm_121a.wide.sass", "testdata/liverange/defsuses.sm_121a.bbcfg.dot", 4},
	}
	for _, tt := range tests {
		t.Run(tt.listing[strings.LastIndexByte(tt.listing, '/')+1:], func(t *testing.T) {
			data, err := os.ReadFile(tt.listing)
			if err != nil {
				t.Fatal(err)
			}
			dot, err := os.ReadFile(tt.dot)
			if err != nil {
				t.Fatal(err)
			}
			d, err := ParseString(string(data))
			if err != nil {
				t.Fatal(err)
			}
			calls := 0
			for _, fn := range d.Functions {
				g, err := NewCFG(fn)
				if err != nil {
					t.Fatal(err)
				}
				for b, blk := range g.Blocks {
					last := blk.Instructions[len(blk.Instructions)-1]
					if BaseOpcode(last.Opcode) != "CALL" {
						continue
					}
					calls++
					callee := strings.Trim(strings.TrimSpace(last.Operands), "`()")
					sub := g.subroutineBlocks(b)
					if sub == nil {
						t.Errorf("%s %#x: %s is not in the function", fn.Name, last.Address, callee)
						continue
					}
					var got []uint64
					for x := range sub.blocks {
						for _, inst := range g.Blocks[x].Instructions {
							got = append(got, inst.Address)
						}
					}
					slices.Sort(got)
					want := clusterAddresses(t, string(dot), callee)
					if !slices.Equal(got, want) {
						t.Errorf("%s %#x: subroutine %s\n got %#x\nwant %#x", fn.Name, last.Address, callee, got, want)
					}
				}
			}
			if calls != tt.calls {
				t.Errorf("checked %d calls, want %d", calls, tt.calls)
			}
		})
	}
}

// clusterAddresses returns the instruction offsets in the -bbcfg cluster
// of function fn, in increasing order. Each instruction in a node's label
// opens with its offset in four hex digits and an escaped colon and space.
func clusterAddresses(t *testing.T, dot, fn string) []uint64 {
	t.Helper()
	cluster := `subgraph "cluster_` + fn + `" {`
	i := strings.Index(dot, cluster)
	if i < 0 {
		t.Fatalf("no cluster for %s", fn)
	}
	rest := dot[i+len(cluster):]
	if j := strings.Index(rest, `subgraph "cluster_`); j >= 0 {
		rest = rest[:j]
	}
	var out []uint64
	for _, m := range regexp.MustCompile(`(?:\\l|<entry>|<exit\d+>)([0-9a-f]{4}):\\ `).FindAllStringSubmatch(rest, -1) {
		a, err := strconv.ParseUint(m[1], 16, 64)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, a)
	}
	slices.Sort(out)
	return out
}
