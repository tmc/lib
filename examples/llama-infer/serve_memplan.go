//go:build !darwin && !tpu

package main

import (
	"fmt"
	"log"
	"os"
	"strings"
	"unsafe"

	"github.com/tmc/lib/examples/internal/memplan"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// memplanEnabled reports LLAMA_INFER_MEMPLAN=1, which makes a serving
// start refuse, before its first device allocation, a plan whose peak
// device memory exceeds the device's free memory less
// servingMemoryReserve. It is opt-in until the graph and library
// constants are measured.
func memplanEnabled() bool { return os.Getenv("LLAMA_INFER_MEMPLAN") == "1" }

// The plan's uncalibrated constants. Their Derived source is printed with
// every refusal; servingMemoryReserve covers them until they are measured.
const (
	memplanGraphBytes   = 0
	memplanLibraryBytes = 0
)

// serveMemoryPlan returns the memory plan of a serving start of mCfg with
// cfg's slots and snapshot's settings on a device with free bytes free.
// The CUDA context exists by then, so free already excludes it. An
// explicit -serve-slots is planned as asked; the default slot count is
// fitted to the device after the weights load, so it is planned as one
// slot, the fewest that fit can choose. For tensor_parallel=2 the plan is
// rank 0's, on this device.
func serveMemoryPlan(mCfg ModelConfig, cfg Config, snapshot *servesettings.Snapshot, fp8Serve bool, free uint64) (*memplan.Plan, error) {
	slots := 1
	if n := servingSlotOverride(cfg); n != 0 {
		slots = n
	}
	weights := memplan.BF16
	if fp8Serve {
		weights = memplan.FP8
	}
	kv := memplan.DenseKV
	switch {
	case pagedKVEnabled():
		kv = memplan.PagedKV
	case fp8KVEnabled():
		kv = memplan.FP8KV
	}
	seqs, err := pagedKVSequences()
	if err != nil {
		return nil, err
	}
	hd := mCfg.HeadDim()
	fp8 := fp8Serve || strings.EqualFold(snapshot.Model.WeightDType, "fp8")
	group := 0
	if mCfg.NumKeyValueHeads > 0 {
		group = mCfg.NumAttentionHeads / mCfg.NumKeyValueHeads
	}
	tiled := serveTiledEligible(hd, group, snapshot.Model.NVFP4KV, snapshot.Prefill.UntiledAttention)
	shapes, _ := plannedWarmShapes(snapshot, fp8, tiled, slots, false)
	tp := max(1, snapshot.Model.TensorParallel)
	s := memplan.Settings{
		Weights:            weights,
		QuantizeFP8:        fp8 && !fp8Serve,
		EngineKV:           kv,
		PagedSequences:     seqs,
		PagedStepRows:      cudaPrefillRows,
		TensorParallel:     tp,
		Slots:              slots,
		MaxSeqLen:          mCfg.MaxSeqLen,
		Rows:               serveStepAllocRows(snapshot),
		OutputRows:         serveOutputRows,
		SplitBlocks:        serveSplitBlocks,
		IOArrays:           ioOut,
		WorkspaceBytes:     serveWorkspaceBytes,
		SampleRowBytes:     int(unsafe.Sizeof(cudasample.SampleRowParams{})),
		SampleScratchWords: cudasample.SampleScratchWords,
		PrefixPoolBlocks:   servePrefixPoolBlocks,
		PrefixBlockTokens:  servePrefixBlockTokens,
		WarmGraphs:         len(shapes),
		GraphBytes:         memplanGraphBytes,
		GraphSource:        memplan.Derived,
		LibraryBytes:       memplanLibraryBytes,
		LibrarySource:      memplan.Derived,
	}
	model := memplan.Model{
		Hidden: mCfg.HiddenSize, Intermediate: mCfg.IntermediateSize, Layers: mCfg.NumHiddenLayers,
		Heads: mCfg.NumAttentionHeads, KVHeads: mCfg.NumKeyValueHeads, HeadDim: hd, Vocab: mCfg.VocabSize,
		TiedEmbeddings: mCfg.TieWordEmbeddings,
	}
	cs, err := memplan.Llama(model, s)
	if err != nil {
		return nil, err
	}
	dev := memplan.Device{Name: "device", TotalBytes: free, MarginBytes: servingMemoryReserve,
		Context: memplan.Component{Name: "context", Source: memplan.Measured,
			Note: "excluded: capacity is the free memory read after the context was created"}}
	return memplan.New(dev, cs...), nil
}

// checkServeMemoryPlan refuses a serving start whose plan does not fit
// dev's free memory. It allocates nothing.
func checkServeMemoryPlan(dev *cuda.Device, mCfg ModelConfig, cfg Config, fp8Serve bool) error {
	var free uint
	if err := dev.WithContext(func() error {
		var err error
		free, _, err = driver.MemGetInfo()
		return err
	}); err != nil {
		return fmt.Errorf("memory plan: device free memory: %w", err)
	}
	snapshot := defaultServeSettingsSnapshot()
	if cfg.Settings != nil {
		snapshot = cfg.Settings.Snapshot()
	}
	p, err := serveMemoryPlan(mCfg, cfg, snapshot, fp8Serve, uint64(free))
	if err != nil {
		return fmt.Errorf("memory plan: %w", err)
	}
	p.Device.Name = fmt.Sprintf("device %d", dev.Ordinal())
	if err := p.Check(); err != nil {
		return err
	}
	log.Printf("memory plan: %.2f GiB of %.2f GiB free on device %d", float64(p.Bound())/(1<<30), float64(free)/(1<<30), dev.Ordinal())
	return nil
}
