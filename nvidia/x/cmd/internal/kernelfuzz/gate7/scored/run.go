// Package scored coordinates separate, persistent Gate 7 fixture producers.
// Host tests use synthetic workers and never request a GPU lease.
package scored

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

// Ready binds one child to the expected role, run and artifacts.
type Ready struct {
	Role           launchjoin.Role
	Nonce          string
	FixtureSHA256  string
	ToolsSHA256    string
	ToolSHA256     string
	ProtocolSHA256 string
	DeviceOrdinal  int
	DeviceName     string
	ComputeMajor   int
	ComputeMinor   int
}

// Reply is the role-specific evidence for one launch.
type Reply struct {
	Role           launchjoin.Role
	Nonce          string
	Key            launchjoin.Key
	Output         int64
	Accesses       uint64
	Violations     uint64
	Blocks         []uint16
	SnapshotSHA256 string
}

// Worker implements one already-started fixture-only child, with nothing
// else in flight. Finish requires a valid trailer, EOF and a clean exit.
// Abort must stop and reap the child if Finish cannot be completed.
type Worker interface {
	Ready(context.Context) (Ready, error)
	Launch(context.Context, uint64, experiment.Input) (Reply, error)
	Finish(context.Context, uint64) error
	Abort(context.Context) error
}

// Config pins launch identity and the host-only selector settings.
type Config struct {
	Experiment     experiment.Config
	Nonce          string
	FixtureSHA256  string
	ToolsSHA256    string
	PatchSHA256    string
	NVBitSHA256    string
	ProtocolSHA256 string
	Kernel         string
	Grid           [3]uint32
	Block          [3]uint32
}

// Record is the immutable evidence for one joined input. Child run identities
// are checked before recording but omitted so an identical-run control can
// compare the timing-independent evidence digest.
type Record struct {
	Key      launchjoin.Key   `json:"key"`
	Input    experiment.Input `json:"input"`
	RouteA   RouteARecord     `json:"route_a"`
	Coverage CoverageRecord   `json:"coverage"`
}

type RouteARecord struct {
	Key        launchjoin.Key `json:"observed_key"`
	Output     int64          `json:"output"`
	Accesses   uint64         `json:"accesses"`
	Violations uint64         `json:"violations"`
}

type CoverageRecord struct {
	Key            launchjoin.Key `json:"observed_key"`
	Output         int64          `json:"output"`
	Blocks         []uint16       `json:"blocks"`
	SnapshotSHA256 string         `json:"snapshot_sha256"`
}

// Run verifies child identity, joins each input and records it before returning
// feedback to the selector. key must implement the canonical fixture encoding
// used by the child; Run checks the remaining pinned dimensions and ordinal.
// It reports only child-level completion. The caller must separately validate
// lease closure before promoting the result into a campaign receipt.
func Run(ctx context.Context, cfg Config, routeA, nvbit Worker, key func(uint64, experiment.Input) launchjoin.Key, keep func(Record) error) (result experiment.Result, err error) {
	workers := [...]Worker{routeA, nvbit}
	closed := [2]bool{}
	defer func() {
		cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		for i, worker := range workers {
			if worker != nil && !closed[i] {
				err = errors.Join(err, worker.Abort(cleanup))
			}
		}
	}()
	if routeA == nil || nvbit == nil {
		return result, fmt.Errorf("missing separate fixture worker")
	}
	for i := range cfg.Grid {
		if cfg.Grid[i] == 0 || cfg.Block[i] == 0 {
			return result, fmt.Errorf("zero fixture launch dimension")
		}
	}
	if cfg.Nonce == "" || !validSHA256(cfg.FixtureSHA256) || !validSHA256(cfg.ToolsSHA256) ||
		!validSHA256(cfg.PatchSHA256) || !validSHA256(cfg.NVBitSHA256) || cfg.Kernel == "" || key == nil || keep == nil {
		return result, fmt.Errorf("invalid fixture runner configuration")
	}

	roles := [...]launchjoin.Role{launchjoin.RouteA, launchjoin.NVBit}
	tools := [...]string{cfg.PatchSHA256, cfg.NVBitSHA256}
	for i, worker := range workers {
		ready, err := worker.Ready(ctx)
		if err != nil {
			return result, fmt.Errorf("%s startup: %w", roles[i], err)
		}
		if ready.Role != roles[i] || ready.Nonce != cfg.Nonce || ready.FixtureSHA256 != cfg.FixtureSHA256 ||
			ready.ToolsSHA256 != cfg.ToolsSHA256 || ready.ToolSHA256 != tools[i] || ready.ProtocolSHA256 != cfg.ProtocolSHA256 || ready.DeviceOrdinal != 0 || ready.DeviceName != "NVIDIA GB10" ||
			ready.ComputeMajor != 12 || ready.ComputeMinor != 1 {
			return result, fmt.Errorf("%s startup identity differs from plan", roles[i])
		}
	}
	var ordinal uint64
	result, err = experiment.Run(ctx, cfg.Experiment, func(ctx context.Context, in experiment.Input) (experiment.Observation, error) {
		ordinal++
		expected := key(ordinal, in)
		if expected.Ordinal != ordinal || expected.Kernel != cfg.Kernel ||
			expected.Grid != cfg.Grid || expected.Block != cfg.Block || !validSHA256(expected.InputSHA256) {
			return experiment.Observation{}, fmt.Errorf("invalid pinned launch key")
		}
		a, err := routeA.Launch(ctx, ordinal, in)
		if err != nil {
			return experiment.Observation{}, fmt.Errorf("Route A launch: %w", err)
		}
		if a.Role != launchjoin.RouteA || a.Nonce != cfg.Nonce || a.Key != expected {
			return experiment.Observation{}, fmt.Errorf("Route A launch identity differs from plan")
		}
		if a.Accesses == 0 || a.Violations != 0 {
			return experiment.Observation{}, fmt.Errorf("invalid Route A instrumentation evidence")
		}
		b, err := nvbit.Launch(ctx, ordinal, in)
		if err != nil {
			return experiment.Observation{}, fmt.Errorf("NVBit launch: %w", err)
		}
		if b.Role != launchjoin.NVBit || b.Nonce != cfg.Nonce || b.Key != expected {
			return experiment.Observation{}, fmt.Errorf("NVBit launch identity differs from plan")
		}
		if a.Output != b.Output {
			return experiment.Observation{}, fmt.Errorf("separate fixture outputs disagree")
		}
		if len(b.Blocks) == 0 || !validSHA256(b.SnapshotSHA256) {
			return experiment.Observation{}, fmt.Errorf("invalid NVBit instrumentation evidence")
		}
		record := Record{
			Key: expected, Input: in,
			RouteA:   RouteARecord{Key: a.Key, Output: a.Output, Accesses: a.Accesses, Violations: a.Violations},
			Coverage: CoverageRecord{Key: b.Key, Output: b.Output, Blocks: b.Blocks, SnapshotSHA256: b.SnapshotSHA256},
		}
		if err := keep(record); err != nil {
			return experiment.Observation{}, fmt.Errorf("retain joined receipt: %w", err)
		}
		return experiment.Observation{Output: a.Output, Blocks: b.Blocks}, nil
	})
	if err != nil {
		return result, err
	}
	result.Complete = false
	for i, worker := range workers {
		if err := worker.Finish(ctx, ordinal); err != nil {
			return result, fmt.Errorf("%s closure: %w", roles[i], err)
		}
		closed[i] = true
	}
	result.Complete = true
	return result, nil
}

func validSHA256(s string) bool {
	if len(s) != sha256.Size*2 {
		return false
	}
	for _, c := range s {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
