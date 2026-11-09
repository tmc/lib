//go:build !tpu

package main

import (
	"errors"
	"flag"
	"fmt"
	"strconv"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func validateServeTPFlag(fs *flag.FlagSet, serveMode bool, httpAddr string) error {
	if fs == nil {
		return nil
	}
	f := fs.Lookup("serve-tp")
	if f == nil {
		return nil
	}
	tp, err := strconv.Atoi(f.Value.String())
	if err != nil {
		return fmt.Errorf("invalid -serve-tp %q: %w", f.Value.String(), err)
	}
	if tp > 1 && !serveMode && httpAddr == "" {
		return errors.New("-serve-tp > 1 requires -serve")
	}
	return nil
}

// validateTPSettings rejects settings that are incompatible with tensor_parallel=2.
func validateTPSettings(next *servesettings.Snapshot) error {
	if next == nil {
		return nil
	}
	t, err := next.Tracing.Resolve()
	if err != nil {
		return err
	}
	if t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || t.RequestsEnabled || next.Compiler.FlightDir != "" {
		return errors.New("serve tp=2: IKET and request tracing are not supported with tensor_parallel=2")
	}
	if next.Server.ServeDescriptors {
		return errors.New("serve tp=2: serve.descriptors is not supported with tensor_parallel=2")
	}
	if next.Model.PagedKV || next.Model.PagedPrefix {
		return errors.New("serve tp=2: paged KV and prefix cache are not supported with tensor_parallel=2")
	}
	if next.Prefill.PrefixCache {
		return errors.New("serve tp=2: serve.prefix_cache is not supported with tensor_parallel=2")
	}
	return nil
}

// tpShardModelConfig returns the per-rank ModelConfig for tensor-parallel
// degree tp (1 or 2). It preserves HeadDim() while partitioning attention
// heads, key/value heads, and MLP intermediate size across ranks.
func tpShardModelConfig(cfg ModelConfig, tp int) (ModelConfig, error) {
	if tp != 1 && tp != 2 {
		return ModelConfig{}, fmt.Errorf("tpShardModelConfig: tp must be 1 or 2, got %d", tp)
	}
	if cfg.NumAttentionHeads <= 0 || cfg.NumAttentionHeads%tp != 0 {
		return ModelConfig{}, fmt.Errorf("tpShardModelConfig: NumAttentionHeads (%d) must be positive and divisible by tp (%d)", cfg.NumAttentionHeads, tp)
	}
	if cfg.NumKeyValueHeads <= 0 || cfg.NumKeyValueHeads%tp != 0 {
		return ModelConfig{}, fmt.Errorf("tpShardModelConfig: NumKeyValueHeads (%d) must be positive and divisible by tp (%d)", cfg.NumKeyValueHeads, tp)
	}
	if cfg.IntermediateSize <= 0 || cfg.IntermediateSize%tp != 0 {
		return ModelConfig{}, fmt.Errorf("tpShardModelConfig: IntermediateSize (%d) must be positive and divisible by tp (%d)", cfg.IntermediateSize, tp)
	}
	if tp == 1 {
		return cfg, nil
	}
	sharded := cfg
	sharded.ExplicitHeadDim = cfg.HeadDim()
	sharded.NumAttentionHeads = cfg.NumAttentionHeads / tp
	sharded.NumKeyValueHeads = cfg.NumKeyValueHeads / tp
	sharded.IntermediateSize = cfg.IntermediateSize / tp
	return sharded, nil
}

// tpShardRowsBF16 extracts rank's contiguous row slice [rank*(outDim/tp) : (rank+1)*(outDim/tp), 0:inDim]
// from a row-major [outDim, inDim] bfloat16 matrix (used for WQ, WK, WV, WGate, WUp).
func tpShardRowsBF16(src []uint16, outDim, inDim, rank, tp int) ([]uint16, error) {
	if tp != 1 && tp != 2 {
		return nil, fmt.Errorf("tpShardRowsBF16: tp must be 1 or 2, got %d", tp)
	}
	if rank < 0 || rank >= tp {
		return nil, fmt.Errorf("tpShardRowsBF16: rank %d out of range [0, %d)", rank, tp)
	}
	if outDim <= 0 || outDim%tp != 0 {
		return nil, fmt.Errorf("tpShardRowsBF16: outDim (%d) must be positive and divisible by tp (%d)", outDim, tp)
	}
	if inDim <= 0 {
		return nil, fmt.Errorf("tpShardRowsBF16: inDim (%d) must be positive", inDim)
	}
	if len(src) != outDim*inDim {
		return nil, fmt.Errorf("tpShardRowsBF16: len(src)=%d, want outDim*inDim=%d", len(src), outDim*inDim)
	}
	shardOut := outDim / tp
	start := rank * shardOut * inDim
	end := start + shardOut*inDim
	out := make([]uint16, shardOut*inDim)
	copy(out, src[start:end])
	return out, nil
}

// tpShardColsBF16 extracts rank's column slice [0:outDim, rank*(inDim/tp) : (rank+1)*(inDim/tp)]
// from a row-major [outDim, inDim] bfloat16 matrix (used for WO and WDown).
func tpShardColsBF16(src []uint16, outDim, inDim, rank, tp int) ([]uint16, error) {
	if tp != 1 && tp != 2 {
		return nil, fmt.Errorf("tpShardColsBF16: tp must be 1 or 2, got %d", tp)
	}
	if rank < 0 || rank >= tp {
		return nil, fmt.Errorf("tpShardColsBF16: rank %d out of range [0, %d)", rank, tp)
	}
	if outDim <= 0 {
		return nil, fmt.Errorf("tpShardColsBF16: outDim (%d) must be positive", outDim)
	}
	if inDim <= 0 || inDim%tp != 0 {
		return nil, fmt.Errorf("tpShardColsBF16: inDim (%d) must be positive and divisible by tp (%d)", inDim, tp)
	}
	if len(src) != outDim*inDim {
		return nil, fmt.Errorf("tpShardColsBF16: len(src)=%d, want outDim*inDim=%d", len(src), outDim*inDim)
	}
	shardIn := inDim / tp
	colStart := rank * shardIn
	out := make([]uint16, outDim*shardIn)
	for r := range outDim {
		srcRow := src[r*inDim+colStart : r*inDim+colStart+shardIn]
		copy(out[r*shardIn:(r+1)*shardIn], srcRow)
	}
	return out, nil
}
