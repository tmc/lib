package main

import "fmt"

// A deviceMemory is the memory serving slots can use on one device.
type deviceMemory struct {
	Ordinal int
	// Free is the device's free memory with the weights resident, plus
	// any weights the serve step frees when it shards them.
	Free    int64
	Step    int64 // what the serve step allocates besides KV cache
	PerSlot int64 // the KV cache of one slot
}

// String describes m for the startup log.
func (m deviceMemory) String() string {
	const gib = 1 << 30
	return fmt.Sprintf("device %d: %.2f GiB free, serve step %.2f GiB, %.2f GiB KV per slot",
		m.Ordinal, float64(m.Free)/gib, float64(m.Step)/gib, float64(m.PerSlot)/gib)
}

// servingSequences is how many sequences the server generates at once.
const servingSequences = 64

// maxDefaultKVBytes caps the KV cache of the default slot count.
const maxDefaultKVBytes = 16 << 30

// servingMemoryReserve is the device memory slot sizing leaves free on
// each device beyond the serve step, for what the server allocates after
// building it: CUDA graphs, cuBLASLt workspaces and request-trace rings.
const servingMemoryReserve = 1 << 30

// serveVerifyRows is the most rows of a single-slot speculative step:
// the current token and its drafts.
const serveVerifyRows = 16

// kvBytesPerSlot returns the bytes of keys and values one serving slot of
// cfg.MaxSeqLen positions holds, or 0 if cfg has no model shape. When NVFP4 KV
// is enabled in cfg.Settings, it returns the NVFP4 page + recent/sink footprint.
func kvBytesPerSlot(cfg Config) int64 {
	nvfp4 := cfg.Settings != nil && cfg.Settings.Snapshot().Model.NVFP4KV
	return kvBytesPerSlotFor(cfg, nvfp4)
}

func kvBytesPerSlotFor(cfg Config, nvfp4 bool) int64 {
	hd := cfg.HeadDim
	if hd <= 0 && cfg.NumHeads > 0 {
		hd = cfg.Dim / cfg.NumHeads
	}
	maxSeq := cfg.MaxSeqLen
	if maxSeq <= 0 {
		maxSeq = 2048
	}
	if nvfp4 && hd > 0 && cfg.NumLayers > 0 && cfg.NumKVHeads > 0 {
		return nvfp4KVTotalBytes(1, cfg.NumLayers, cfg.NumKVHeads, hd, maxSeq)
	}
	// Keys and values, two bytes each.
	return 2 * int64(cfg.NumLayers) * int64(maxSeq) * int64(cfg.NumKVHeads*hd) * 2
}

// servingSlotOverride returns the configured slot count, from -serve-slots
// or the serving settings, or 0 for the default.
func servingSlotOverride(cfg Config) int {
	if cfg.ServeSlots == 0 && cfg.Settings != nil {
		return cfg.Settings.Snapshot().Model.ServeSlots
	}
	return cfg.ServeSlots
}

// effectiveServingSequences returns the configured slot count, or by
// default as many slots as fit maxDefaultKVBytes, from 1 to
// servingSequences.
func effectiveServingSequences(cfg Config) (int, error) {
	nvfp4 := cfg.Settings != nil && cfg.Settings.Snapshot().Model.NVFP4KV
	return effectiveServingSequencesFor(cfg, nvfp4)
}

func effectiveServingSequencesFor(cfg Config, nvfp4 bool) (int, error) {
	if override := servingSlotOverride(cfg); override != 0 {
		if override < 1 || override > servingSequences {
			return 0, fmt.Errorf("serve slots %d out of range [1, %d]", override, servingSequences)
		}
		return override, nil
	}
	slots := servingSequences
	if per := kvBytesPerSlotFor(cfg, nvfp4); per > 0 {
		slots = max(1, min(slots, int(maxDefaultKVBytes/per)))
	}
	return slots, nil
}

// servingSlots returns the serving slot count for cfg: the configured
// count, or the default fitted to cfg.deviceMemory.
func servingSlots(cfg Config) (int, error) {
	nvfp4 := cfg.Settings != nil && cfg.Settings.Snapshot().Model.NVFP4KV
	return servingSlotsFor(cfg, nvfp4)
}

func servingSlotsFor(cfg Config, nvfp4 bool) (int, error) {
	slots, err := effectiveServingSequencesFor(cfg, nvfp4)
	if err != nil {
		return 0, err
	}
	return fitServingSlots(cfg, slots, cfg.deviceMemory)
}

// fitServingSlots returns how many of slots fit every device in mem, after
// the serve step and servingMemoryReserve. A default slot count shrinks to
// fit; an explicit -serve-slots that does not fit is an error. No devices
// means the memory is unknown, as with Metal's shared memory, and fits
// anything.
func fitServingSlots(cfg Config, slots int, mem []deviceMemory) (int, error) {
	fit := slots
	var tight deviceMemory
	for _, m := range mem {
		if m.PerSlot <= 0 {
			continue
		}
		if n := int(max(0, m.Free-m.Step-servingMemoryReserve) / m.PerSlot); n < fit {
			fit, tight = n, m
		}
	}
	if fit == slots {
		return slots, nil
	}
	const gib = 1 << 30
	where := fmt.Sprintf("device %d has %.1f GiB free and needs %.1f GiB of it for the serve step and 1 GiB in reserve",
		tight.Ordinal, float64(tight.Free)/gib, float64(tight.Step)/gib)
	if fit < 1 {
		return 0, fmt.Errorf("one serving slot needs %.1f GiB of KV cache at -max-seq-len %d, but %s; lower -max-seq-len",
			float64(tight.PerSlot)/gib, cfg.MaxSeqLen, where)
	}
	if servingSlotOverride(cfg) != 0 {
		return 0, fmt.Errorf("-serve-slots %d needs %.1f GiB of KV cache at -max-seq-len %d, but %s; use -serve-slots %d or lower -max-seq-len",
			slots, float64(int64(slots)*tight.PerSlot)/gib, cfg.MaxSeqLen, where, fit)
	}
	return fit, nil
}
