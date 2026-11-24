package weightdist

import (
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBLAKE2b64Vectors(t *testing.T) {
	// Cross-checked against Python hashlib.blake2b(data, digest_size=8).hexdigest().
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"empty", "", "e4a6a0577479b2b4"},
		{"abc", "abc", "d8bb14d833d59559"},
		{"hrw_src0", "deepseek-ai/DeepSeek-V3|target-0|0|e0d1bc7459cb4cde|src-0|0", "926752ca53c11bad"},
		{"hrw_src1", "deepseek-ai/DeepSeek-V3|target-0|0|e0d1bc7459cb4cde|src-1|0", "3b829a5d500c450b"},
		{"hrw_src2", "deepseek-ai/DeepSeek-V3|target-0|0|e0d1bc7459cb4cde|src-2|0", "1df7f3bc3b258742"},
		{"exact_block_128", strings.Repeat("x", 128), "901ce374e8e12402"},
		{"multi_block_200", strings.Repeat("y", 200), "21bbef050e848d31"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			d := blake2b64([]byte(tc.in))
			got := hex.EncodeToString(d[:])
			if got != tc.want {
				t.Fatalf("blake2b64(%s) = %q, want %q", tc.name, got, tc.want)
			}
		})
	}
}

func TestRendezvousSelector(t *testing.T) {
	sel := NewRendezvousSelector()
	if sel.Name() != "rendezvous_hash" {
		t.Fatalf("Name() = %q, want rendezvous_hash", sel.Name())
	}
	target := TargetContext{ModelName: "deepseek-ai/DeepSeek-V3", WorkerID: "target-0", WorkerRank: 0}
	candidates := []SourceInstanceRef{
		{SourceID: "e0d1bc7459cb4cde", WorkerID: "src-2", WorkerRank: 0},
		{SourceID: "e0d1bc7459cb4cde", WorkerID: "src-1", WorkerRank: 0},
		{SourceID: "e0d1bc7459cb4cde", WorkerID: "src-0", WorkerRank: 0},
	}
	ordered := sel.Order(candidates, target)
	// Exact Python HRW order: src-0 (0x9267...) > src-1 (0x3b82...) > src-2 (0x1df7...).
	want := []string{"src-0", "src-1", "src-2"}
	for i, w := range want {
		if ordered[i].WorkerID != w {
			t.Fatalf("ordered[%d] = %q, want %q (full=%v)", i, ordered[i].WorkerID, w, ordered)
		}
	}
	// Verify input slice was not mutated.
	if candidates[0].WorkerID != "src-2" {
		t.Fatalf("input candidates slice mutated: candidates[0] = %q", candidates[0].WorkerID)
	}
}

func TestLoadAwareSelector(t *testing.T) {
	sel := NewLoadAwareSelector(10.0) // strong load weight so load dominates unit hash
	if sel.Name() != "load_aware" {
		t.Fatalf("Name() = %q, want load_aware", sel.Name())
	}
	target := TargetContext{ModelName: "m", WorkerID: "t0", WorkerRank: 0}
	candidates := []SourceInstanceRef{
		{SourceID: "s", WorkerID: "busy", SourceLoad: float64Ptr(0.9)},
		{SourceID: "s", WorkerID: "unknown", SourceLoad: nil}, // UnknownLoadPrior = 0.5
		{SourceID: "s", WorkerID: "idle", SourceLoad: float64Ptr(0.0)},
		{SourceID: "s", WorkerID: "light", SourceLoad: float64Ptr(0.1)},
	}
	ordered := sel.Order(candidates, target)
	want := []string{"idle", "light", "unknown", "busy"}
	for i, w := range want {
		if ordered[i].WorkerID != w {
			t.Fatalf("LoadAware ordered[%d] = %q, want %q", i, ordered[i].WorkerID, w)
		}
	}
}

func TestTopologyAwareSelector(t *testing.T) {
	levels := ResolveLevels("")
	local := map[string]string{"datacenter": "dc1", "block": "b1", "rack": "r2", "host": "h1"}
	sel := NewTopologyAwareSelector(levels, local, 10.0)
	if sel.Name() != "topology_aware" {
		t.Fatalf("Name() = %q, want topology_aware", sel.Name())
	}
	target := TargetContext{ModelName: "m", WorkerID: "t0", WorkerRank: 0}
	candidates := []SourceInstanceRef{
		// Different block b2, happens to reuse rack label r2 -> prefix MUST stop at block mismatch (depth=datacenter=2, NOT rack=4).
		{SourceID: "s", WorkerID: "wrong-block-same-rack", Topology: map[string]string{"datacenter": "dc1", "block": "b2", "rack": "r2"}, SourceLoad: float64Ptr(0.0)},
		// Same block b1, different rack r9 -> depth=block=3.
		{SourceID: "s", WorkerID: "same-block", Topology: map[string]string{"datacenter": "dc1", "block": "b1", "rack": "r9"}, SourceLoad: float64Ptr(0.0)},
		// Same rack r2, high load -> depth=rack=4, loses tiebreak to idle same-rack peer.
		{SourceID: "s", WorkerID: "same-rack-busy", Topology: map[string]string{"datacenter": "dc1", "block": "b1", "rack": "r2"}, SourceLoad: float64Ptr(0.9)},
		// Same rack r2, idle -> depth=rack=4, wins tiebreak.
		{SourceID: "s", WorkerID: "same-rack-idle", Topology: map[string]string{"datacenter": "dc1", "block": "b1", "rack": "r2"}, SourceLoad: float64Ptr(0.1)},
	}
	ordered := sel.Order(candidates, target)
	want := []string{"same-rack-idle", "same-rack-busy", "same-block", "wrong-block-same-rack"}
	for i, w := range want {
		if ordered[i].WorkerID != w {
			t.Fatalf("TopologyAware ordered[%d] = %q, want %q", i, ordered[i].WorkerID, w)
		}
	}
}

func TestRandomSelector(t *testing.T) {
	sel := NewRandomSelector(42)
	if sel.Name() != "random" {
		t.Fatalf("Name() = %q, want random", sel.Name())
	}
	candidates := []SourceInstanceRef{
		{SourceID: "s", WorkerID: "a"},
		{SourceID: "s", WorkerID: "b"},
		{SourceID: "s", WorkerID: "c"},
		{SourceID: "s", WorkerID: "d"},
	}
	got := sel.Order(candidates, TargetContext{})
	if len(got) != len(candidates) {
		t.Fatalf("RandomSelector len = %d, want %d", len(got), len(candidates))
	}
}

func TestTopologyPolicyAndLocalTopology(t *testing.T) {
	// ResolveLevels default + custom.
	def := ResolveLevels("")
	if len(def) != 7 || def[0] != "region" || def[6] != "numa" {
		t.Fatalf("default ResolveLevels = %v", def)
	}
	custom := ResolveLevels(" block , rack ")
	if len(custom) != 2 || custom[0] != "block" || custom[1] != "rack" {
		t.Fatalf("custom ResolveLevels = %v", custom)
	}

	// LocalTopology from JSON and from mountDir.
	fromJSON, err := LocalTopology(`{"block":"b1","rack":"r2","empty":"  "}`, "")
	if err != nil {
		t.Fatalf("LocalTopology(json): %v", err)
	}
	if fromJSON["block"] != "b1" || fromJSON["rack"] != "r2" || len(fromJSON) != 2 {
		t.Fatalf("LocalTopology(json) = %v", fromJSON)
	}

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "block"), []byte("b7\n"), 0o600); err != nil {
		t.Fatalf("write block: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".hidden"), []byte("ignore\n"), 0o600); err != nil {
		t.Fatalf("write hidden: %v", err)
	}
	fromDir, err := LocalTopology("", dir)
	if err != nil {
		t.Fatalf("LocalTopology(dir): %v", err)
	}
	if fromDir["block"] != "b7" || len(fromDir) != 1 {
		t.Fatalf("LocalTopology(dir) = %v", fromDir)
	}

	// ParseTopologyPolicy fails closed on typo.
	pol := ParseTopologyPolicy("block", "prefered-typo", map[string]string{"block": "b1"})
	if pol == nil || !pol.Required {
		t.Fatalf("ParseTopologyPolicy typo = %+v, want Required=true", pol)
	}

	// Unknown local value under required blocks selection and returns empty list.
	unknownReq := ParseTopologyPolicy("block", "required", map[string]string{})
	if !BlocksSelection(unknownReq) {
		t.Fatal("BlocksSelection(unknown required) = false, want true")
	}
	cands := []SourceInstanceRef{
		{WorkerID: "c1", Topology: map[string]string{"block": "b2"}},
		{WorkerID: "c2", Topology: map[string]string{"block": "b1"}},
		{WorkerID: "c3"},
	}
	if filtered := ApplyTopologyPolicy(cands, unknownReq); len(filtered) != 0 {
		t.Fatalf("ApplyTopologyPolicy(unknown required) = %v, want empty", filtered)
	}

	// Required keeps only matching domain.
	if filtered := ApplyTopologyPolicy(cands, pol); len(filtered) != 1 || filtered[0].WorkerID != "c2" {
		t.Fatalf("ApplyTopologyPolicy(required) = %v, want [c2]", filtered)
	}

	// Preferred stably partitions matching ahead of non-matching.
	pref := ParseTopologyPolicy("block", "preferred", map[string]string{"block": "b1"})
	part := ApplyTopologyPolicy(cands, pref)
	if len(part) != 3 || part[0].WorkerID != "c2" || part[1].WorkerID != "c1" || part[2].WorkerID != "c3" {
		t.Fatalf("ApplyTopologyPolicy(preferred) = %v, want [c2 c1 c3]", part)
	}
}
