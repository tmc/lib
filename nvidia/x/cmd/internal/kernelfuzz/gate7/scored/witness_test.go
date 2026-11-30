package scored

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

func TestVerifyWitnessRegeneratesAndRejectsTamper(t *testing.T) {
	dir := t.TempDir()
	cfg, _, _ := fixture(strings.Repeat("a", 32))
	cfg.Experiment.Count = 2
	cfg.ProtocolSHA256 = testDigest
	first := scoredwire.Key(scoredwire.Request{Ordinal: 1})
	cfg.Kernel, cfg.Grid, cfg.Block = first.Kernel, first.Grid, first.Block
	for _, sub := range []string{"joined", "nvbit"} {
		if err := os.Mkdir(filepath.Join(dir, sub), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	var records bytes.Buffer
	enc := json.NewEncoder(&records)
	for n := 1; n <= cfg.Experiment.Count; n++ {
		input := experiment.Input{Value: int8(n)}
		key := scoredwire.Key(scoredwire.Request{Ordinal: uint64(n), Input: input})
		cov := &nvbitcov.CoverageMap{Kernels: []*nvbitcov.KernelCoverage{{
			Name: key.Kernel, Launches: uint64(n),
			Blocks: []nvbitcov.BasicBlock{{Index: 0, BlockID: nvbitcov.BlockID(key.Kernel, 0), InstrCount: 1, Hits: uint64(n)}},
		}}}
		cov.Edges[32768] = uint32(n)
		var snap bytes.Buffer
		if _, err := cov.WriteTo(&snap); err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, "nvbit", fmt.Sprintf("launch-%06d.cov", n))
		if err := os.WriteFile(path, snap.Bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
		r := Record{
			Key: key, Input: input,
			RouteA: RouteARecord{Key: key, Output: input.Reference(), Accesses: 1},
			Coverage: CoverageRecord{Key: key, Output: input.Reference(), Blocks: []uint16{0},
				SnapshotSHA256: fmt.Sprintf("%x", sha256.Sum256(snap.Bytes()))},
		}
		if err := enc.Encode(r); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "joined", "joined.jsonl"), records.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := verifyWitness(t.Context(), dir, cfg)
	if err != nil || a.RawBytes == 0 || a.Hash == [32]byte{} {
		t.Fatalf("witness = %+v, %v", a, err)
	}
	cfg.Nonce = strings.Repeat("c", 32)
	b, err := verifyWitness(t.Context(), dir, cfg)
	if err != nil || a != b {
		t.Fatalf("changed nonce changed witness: %+v, %v", b, err)
	}
	if err := os.WriteFile(filepath.Join(dir, "nvbit", "launch-000002.cov"), []byte("tampered"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyWitness(t.Context(), dir, cfg); err == nil || !strings.Contains(err.Error(), "snapshot digest mismatch") {
		t.Fatalf("tampered witness error = %v", err)
	}
}
