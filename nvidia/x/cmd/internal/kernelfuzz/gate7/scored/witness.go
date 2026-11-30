package scored

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
)

type witness struct {
	Hash     [32]byte
	RawBytes int64
}

// verifyWitness is an independent streaming read of the joined file and raw
// NVBit snapshots. It excludes snapshot hashes from the canonical hash only
// after matching the parsed snapshot and verifying its ordinal delta.
func verifyWitness(ctx context.Context, dir string, cfg Config, joinedSHA256 string) (witness, error) {
	var result witness
	f, err := os.Open(filepath.Join(dir, "joined", "joined.jsonl"))
	if err != nil {
		return result, err
	}
	defer f.Close()

	h := sha256.New()
	enc := json.NewEncoder(h)
	if err := enc.Encode([]string{"gate7-timing-witness-v1", cfg.ProtocolSHA256, cfg.FixtureSHA256, cfg.ToolsSHA256, cfg.PatchSHA256, cfg.NVBitSHA256}); err != nil {
		return result, err
	}
	joined := sha256.New()
	dec := json.NewDecoder(io.TeeReader(f, joined))
	dec.DisallowUnknownFields()
	var previous *nvbitcov.CoverageMap
	var i int
	run, err := experiment.Run(ctx, cfg.Experiment, func(_ context.Context, input experiment.Input) (experiment.Observation, error) {
		i++
		var record Record
		if err := dec.Decode(&record); err != nil {
			return experiment.Observation{}, fmt.Errorf("read witness launch %d: %w", i, err)
		}
		expected := scoredwire.Key(scoredwire.Request{Ordinal: uint64(i), Input: input})
		if record.Input != input || !scoredwire.ValidInput(input) || expected.Kernel != cfg.Kernel ||
			expected.Grid != cfg.Grid || expected.Block != cfg.Block || record.Key != expected ||
			record.RouteA.Key != expected || record.Coverage.Key != expected {
			return experiment.Observation{}, fmt.Errorf("witness launch %d identity differs from plan", i)
		}
		if record.RouteA.Accesses == 0 || record.RouteA.Violations != 0 ||
			record.RouteA.Output != record.Coverage.Output ||
			(record.Input.Variant == 0 && record.RouteA.Output != record.Input.Reference()) {
			return experiment.Observation{}, fmt.Errorf("witness launch %d numerical or instrumentation evidence failed", i)
		}
		path := filepath.Join(dir, "nvbit", fmt.Sprintf("launch-%06d.cov", i))
		raw, err := readSnapshot(path)
		if err != nil {
			return experiment.Observation{}, fmt.Errorf("witness launch %d: %w", i, err)
		}
		result.RawBytes += int64(len(raw))
		if fmt.Sprintf("%x", sha256.Sum256(raw)) != record.Coverage.SnapshotSHA256 {
			return experiment.Observation{}, fmt.Errorf("witness launch %d snapshot digest mismatch", i)
		}
		current, err := nvbitcov.Parse(bytes.NewReader(raw))
		if err != nil {
			return experiment.Observation{}, fmt.Errorf("witness launch %d parse: %w", i, err)
		}
		delta, err := gate7.LaunchFeedback(cfg.Kernel, previous, current)
		if err != nil {
			return experiment.Observation{}, fmt.Errorf("witness launch %d feedback: %w", i, err)
		}
		var occupied []uint16
		for pos, hits := range delta.Blocks {
			if pos > math.MaxUint16 {
				return experiment.Observation{}, fmt.Errorf("witness launch %d block position out of range", i)
			}
			if hits != 0 {
				occupied = append(occupied, uint16(pos))
			}
		}
		if !slices.Equal(occupied, record.Coverage.Blocks) {
			return experiment.Observation{}, fmt.Errorf("witness launch %d occupied blocks do not match", i)
		}
		record.Coverage.SnapshotSHA256 = ""
		row := struct {
			Record
			BlockHits []uint64       `json:"block_hits"`
			EdgeHits  map[int]uint32 `json:"edge_hits"`
		}{record, delta.Blocks, delta.Edges}
		if err := enc.Encode(row); err != nil {
			return experiment.Observation{}, err
		}
		previous = current
		return experiment.Observation{Output: record.RouteA.Output, Blocks: occupied}, nil
	})
	if err != nil || !run.Complete {
		return result, fmt.Errorf("replay timing selection: %w", err)
	}
	if err := dec.Decode(new(json.RawMessage)); err != io.EOF {
		return result, fmt.Errorf("trailing joined witness data")
	}
	if fmt.Sprintf("%x", joined.Sum(nil)) != joinedSHA256 {
		return result, fmt.Errorf("joined input stream digest differs from receipt")
	}
	copy(result.Hash[:], h.Sum(nil))
	return result, nil
}

func readSnapshot(path string) ([]byte, error) {
	// This fixture emits a few small BB and edge rows per launch. Limit the
	// retained format reader before allocation, even for a corrupt receipt.
	const limit = 64 << 10
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > limit {
		return nil, fmt.Errorf("snapshot is not a bounded regular file")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > limit {
		return nil, fmt.Errorf("snapshot exceeds fixture size bound")
	}
	return raw, nil
}
