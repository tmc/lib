package main

import "fmt"

// serveLayerRange is a half-open layer slice [lo, hi) of a model's layers.
// A stage with lo == 0 owns the input embedding; a stage with hi == total
// owns the final RMSNorm, lm-head projection, and argmax/sampling tail.
type serveLayerRange struct {
	lo, hi int
}

func (r serveLayerRange) count() int {
	return r.hi - r.lo
}

func (r serveLayerRange) hasEmbed() bool {
	return r.lo == 0
}

func (r serveLayerRange) hasHead(total int) bool {
	return r.hi == total
}

func (r serveLayerRange) isPartial(total int) bool {
	return r.lo != 0 || r.hi != total
}

func (r serveLayerRange) String() string {
	return fmt.Sprintf("[%d,%d)", r.lo, r.hi)
}

func validateServeLayerRange(r serveLayerRange, total int) error {
	if total <= 0 {
		return fmt.Errorf("serve step: invalid layer count %d", total)
	}
	if r.lo < 0 || r.hi > total || r.lo >= r.hi {
		return fmt.Errorf("serve step: layer range [%d,%d) outside [0,%d)", r.lo, r.hi, total)
	}
	return nil
}

func resolveServeLayerRange(r serveLayerRange, set bool, total int) (serveLayerRange, error) {
	if !set {
		r = serveLayerRange{lo: 0, hi: total}
	}
	if err := validateServeLayerRange(r, total); err != nil {
		return serveLayerRange{}, err
	}
	return r, nil
}

// serveStepConfig holds optional construction parameters for newServeStepWithSettings.
type serveStepConfig struct {
	withIKET            bool
	layerRange          serveLayerRange
	hasLayerRange       bool
	skipFinalNormMutant bool
}

// serveStepOption configures newServeStepWithSettings.
type serveStepOption func(*serveStepConfig)

func serveWithIKET(on bool) serveStepOption {
	return func(c *serveStepConfig) { c.withIKET = on }
}

func serveWithLayerRange(lo, hi int) serveStepOption {
	return func(c *serveStepConfig) {
		c.layerRange = serveLayerRange{lo: lo, hi: hi}
		c.hasLayerRange = true
	}
}

func serveWithSkipFinalNormMutant() serveStepOption {
	return func(c *serveStepConfig) { c.skipFinalNormMutant = true }
}

// serveStageSplitPoints returns the canonical two-stage split boundaries
// {1, L/2, L-1} for a model with total layers, deduplicated in ascending order.
func serveStageSplitPoints(total int) []int {
	if total < 2 {
		return nil
	}
	raw := []int{1, total / 2, total - 1}
	out := make([]int, 0, len(raw))
	for _, k := range raw {
		if k <= 0 || k >= total {
			continue
		}
		if len(out) > 0 && out[len(out)-1] == k {
			continue
		}
		out = append(out, k)
	}
	return out
}

// serveLayerRangeStageOps summarizes which boundary operations a stage
// [r.lo, r.hi) of total layers executes when producing outputs output rows.
type serveLayerRangeStageOps struct {
	HasEmbed     bool
	NumLayers    int
	HasFinalNorm bool
	HasHead      bool
}

func planServeLayerRangeStageOps(r serveLayerRange, total, outputs int, skipFinalNorm bool) (serveLayerRangeStageOps, error) {
	if err := validateServeLayerRange(r, total); err != nil {
		return serveLayerRangeStageOps{}, err
	}
	hasHead := outputs > 0 && r.hasHead(total)
	return serveLayerRangeStageOps{
		HasEmbed:     r.hasEmbed(),
		NumLayers:    r.count(),
		HasFinalNorm: hasHead && !skipFinalNorm,
		HasHead:      hasHead,
	}, nil
}

// partitionServeLayers splits [0, total) into stages contiguous non-empty
// half-open layer ranges. Remainder layers are distributed one per stage from
// stage 0 upward.
func partitionServeLayers(total, stages int) ([]serveLayerRange, error) {
	if total <= 0 {
		return nil, fmt.Errorf("serve pp: invalid layer count %d", total)
	}
	if stages <= 0 || stages > total {
		return nil, fmt.Errorf("serve pp: invalid stage count %d for %d layers", stages, total)
	}
	base, rem := total/stages, total%stages
	out := make([]serveLayerRange, stages)
	lo := 0
	for i := range stages {
		n := base
		if i < rem {
			n++
		}
		out[i] = serveLayerRange{lo: lo, hi: lo + n}
		lo += n
	}
	return out, nil
}

// servePPHandoffMode selects how hidden states move between adjacent stages.
type servePPHandoffMode int

const (
	// ppHandoffSameDeviceD2D uses an event-ordered async device-to-device copy
	// between two streams on the same GPU.
	ppHandoffSameDeviceD2D servePPHandoffMode = iota
	// ppHandoffPeerAsync uses an event-ordered CopyFromPeerAsync between two
	// distinct GPUs. UNTESTED on single-GPU hosts.
	ppHandoffPeerAsync
)

func (m servePPHandoffMode) String() string {
	switch m {
	case ppHandoffSameDeviceD2D:
		return "same-device-d2d"
	case ppHandoffPeerAsync:
		return "peer-async"
	default:
		return fmt.Sprintf("handoff-mode(%d)", int(m))
	}
}

func selectPPHandoffMode(srcOrdinal, dstOrdinal int) servePPHandoffMode {
	if srcOrdinal == dstOrdinal {
		return ppHandoffSameDeviceD2D
	}
	return ppHandoffPeerAsync
}
