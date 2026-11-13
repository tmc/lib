package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// A decodeWork is the data one decode step must move: rows sequences each
// generating one token at context positions of history. Weights and the
// lm_head take WeightBytes and HeadBytes per element; the KV cache stores
// KV elements. Embeddings and norms are bfloat16.
type decodeWork struct {
	Rows, Context          int
	WeightBytes, HeadBytes int
	KV                     cudakv.Codec
}

// decodeStepBytes returns the DRAM bytes a decode step of cfg must move to
// be correct: every projection weight and the lm_head read once, each row's
// embedding gathered, each row's KV history read and its new key and value
// written. It omits activations, logits, scales and the per-row argmax, so
// it is no larger than any implementation's traffic: each omission lowers
// the floor, never raises it.
func decodeStepBytes(cfg ModelConfig, w decodeWork) (uint64, error) {
	if w.Rows <= 0 || w.Context < 0 || w.WeightBytes <= 0 || w.HeadBytes <= 0 || w.KV.Size() == 0 {
		return 0, fmt.Errorf("decode floor: invalid work %+v", w)
	}
	hd := cfg.HeadDim()
	h, inter := uint64(cfg.HiddenSize), uint64(cfg.IntermediateSize)
	q, kv := uint64(cfg.NumAttentionHeads*hd), uint64(cfg.NumKeyValueHeads*hd)
	if h == 0 || inter == 0 || q == 0 || kv == 0 || cfg.NumHiddenLayers <= 0 || cfg.VocabSize <= 0 {
		return 0, fmt.Errorf("decode floor: incomplete model config")
	}
	const norm = 2 // bfloat16
	layers, rows := uint64(cfg.NumHiddenLayers), uint64(w.Rows)

	perLayer := (h*(q+2*kv) + q*h + 3*h*inter) * uint64(w.WeightBytes)
	perLayer += 2 * h * norm
	weights := layers*perLayer + uint64(cfg.VocabSize)*h*uint64(w.HeadBytes) + h*norm
	embed := rows * h * norm
	// Each row reads Context keys and values per layer and writes one.
	kvBytes := rows * layers * 2 * kv * uint64(w.KV.Size()) * uint64(w.Context+1)
	return weights + embed + kvBytes, nil
}

// A decodeFloor is the least time one decode step can take on a device,
// on two axes: moving its bytes at the host's measured bandwidth, and one
// graph launch and stream synchronize, measured on the same host.
type decodeFloor struct {
	Bytes        uint64
	GBps         float64 // the measured streaming-read ceiling
	MemoryNs     float64 // Bytes / GBps
	LaunchSyncNs float64
}

// newDecodeFloor returns the floor of a step moving bytes on m, whose
// memory ceiling must have been measured on this host: a nominal or
// datasheet figure is refused, since a floor below what the host can do
// overstates every gap against it.
func newDecodeFloor(m *cudaroofline.Model, bytes uint64, launchSyncNs float64) (decodeFloor, error) {
	if b := m.Ceiling.MemoryBasis(); b != cudaroofline.HostMeasuredCeiling {
		return decodeFloor{}, fmt.Errorf("decode floor: memory ceiling is %s, want %s (run streamceiling)", b, cudaroofline.HostMeasuredCeiling)
	}
	if launchSyncNs < 0 {
		return decodeFloor{}, fmt.Errorf("decode floor: launch and sync time %v ns", launchSyncNs)
	}
	j := m.Floor(cudaroofline.Operation{Name: "decode_step", Bytes: bytes})
	if j.MemoryFloorNs < 0 {
		return decodeFloor{}, fmt.Errorf("decode floor: no memory floor at %s residency", m.Ceiling.Residency)
	}
	return decodeFloor{Bytes: bytes, GBps: m.Ceiling.PeakMemoryGBps, MemoryNs: j.MemoryFloorNs, LaunchSyncNs: launchSyncNs}, nil
}

// SerialNs is the floor of a step whose launch, device work and
// synchronize run one after another, as a step whose next input waits on
// its output does.
func (f decodeFloor) SerialNs() float64 { return f.MemoryNs + f.LaunchSyncNs }

// OverlappedNs is the floor with the host's launch and synchronize hidden
// behind device work: the larger of the two axes.
func (f decodeFloor) OverlappedNs() float64 { return max(f.MemoryNs, f.LaunchSyncNs) }

// Report states a measured step time against the floor.
func (f decodeFloor) Report(stepNs float64) string {
	return fmt.Sprintf("bytes %d at %.1f GB/s: memory %.1f us, launch+sync %.1f us, serial floor %.1f us; step %.1f us = %.2fx serial floor, %.1f%% of measured bandwidth",
		f.Bytes, f.GBps, f.MemoryNs/1e3, f.LaunchSyncNs/1e3, f.SerialNs()/1e3, stepNs/1e3, stepNs/f.SerialNs(), 100*f.MemoryNs/stepNs)
}
