package scored

import (
	"bytes"
	"context"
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
	cfg.Experiment.Count, cfg.Experiment.Batch = 2, 2
	cfg.ProtocolSHA256 = testDigest
	first := scoredwire.Key(scoredwire.Request{Ordinal: 1})
	cfg.Kernel, cfg.Grid, cfg.Block = first.Kernel, first.Grid, first.Block
	for _, sub := range []string{"joined", "nvbit"} {
		if err := os.Mkdir(filepath.Join(dir, sub), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	var inputs []experiment.Input
	_, err := experiment.Run(t.Context(), cfg.Experiment, func(_ context.Context, in experiment.Input) (experiment.Observation, error) {
		inputs = append(inputs, in)
		return experiment.Observation{Output: in.Reference(), Blocks: []uint16{0}}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	var rows []Record
	var records bytes.Buffer
	enc := json.NewEncoder(&records)
	for i, input := range inputs {
		n := i + 1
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
		rows = append(rows, r)
		if err := enc.Encode(r); err != nil {
			t.Fatal(err)
		}
	}
	joinedPath := filepath.Join(dir, "joined", "joined.jsonl")
	wantDigest := fmt.Sprintf("%x", sha256.Sum256(records.Bytes()))
	if err := os.WriteFile(joinedPath, records.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	a, err := verifyWitness(t.Context(), dir, cfg, wantDigest)
	if err != nil || a.RawBytes == 0 || a.Hash == [32]byte{} {
		t.Fatalf("witness = %+v, %v", a, err)
	}
	cfg.Nonce = strings.Repeat("c", 32)
	b, err := verifyWitness(t.Context(), dir, cfg, wantDigest)
	if err != nil || a != b {
		t.Fatalf("changed nonce changed witness: %+v, %v", b, err)
	}
	changedBytes := append(append([]byte(nil), records.Bytes()...), '\n')
	if err := os.WriteFile(joinedPath, changedBytes, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyWitness(t.Context(), dir, cfg, wantDigest); err == nil || !strings.Contains(err.Error(), "stream digest differs") {
		t.Fatalf("changed joined bytes error = %v", err)
	}
	rows[0].Input.Value = -32
	if inputs[0].Value == -32 {
		rows[0].Input.Value = 31
	}
	mutantKey := scoredwire.Key(scoredwire.Request{Ordinal: 1, Input: rows[0].Input})
	rows[0].Key, rows[0].RouteA.Key, rows[0].Coverage.Key = mutantKey, mutantKey, mutantKey
	rows[0].RouteA.Output, rows[0].Coverage.Output = rows[0].Input.Reference(), rows[0].Input.Reference()
	var mutant bytes.Buffer
	writer := json.NewEncoder(&mutant)
	for _, row := range rows {
		if err := writer.Encode(row); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(joinedPath, mutant.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	mutantDigest := fmt.Sprintf("%x", sha256.Sum256(mutant.Bytes()))
	if _, err := verifyWitness(t.Context(), dir, cfg, mutantDigest); err == nil || !strings.Contains(err.Error(), "identity differs from plan") {
		t.Fatalf("coordinated input, key and output mutation error = %v", err)
	}
	if err := os.WriteFile(joinedPath, records.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "nvbit", "launch-000002.cov"), []byte("tampered"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := verifyWitness(t.Context(), dir, cfg, wantDigest); err == nil || !strings.Contains(err.Error(), "snapshot digest mismatch") {
		t.Fatalf("tampered witness error = %v", err)
	}
}
