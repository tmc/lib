package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// deviceProfile returns the profile of dev: its product's datasheet
// profile ([cudadevicetable.LookupDevice]), with the SM count, shared
// memory limits and L2 size read from dev. A device whose name names no listed
// product, of a target whose products differ in bandwidth, as an sm_89
// device not named L4, L40S or RTX 4090, is an error.
func deviceProfile(dev *cuda.Device) (cudadevicetable.Profile, error) {
	name, err := dev.Name()
	if err != nil {
		return cudadevicetable.Profile{}, fmt.Errorf("device name: %w", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return cudadevicetable.Profile{}, fmt.Errorf("device compute capability: %w", err)
	}
	p, err := cudadevicetable.LookupDevice(name, major, minor)
	if err != nil {
		return cudadevicetable.Profile{}, err
	}
	for _, a := range []struct {
		v    *cudadevicetable.Value
		attr driver.DeviceAttribute
		name string
	}{
		{&p.SMs, driver.DevAttrMultiprocessorCount, "DevAttrMultiprocessorCount"},
		{&p.SharedPerBlock, driver.DevAttrMaxSharedMemoryPerBlock, "DevAttrMaxSharedMemoryPerBlock"},
		{&p.SharedPerBlockOptin, driver.DevAttrMaxSharedMemoryPerBlockOptin, "DevAttrMaxSharedMemoryPerBlockOptin"},
		{&p.L2Bytes, driver.DevAttrL2CacheSize, "DevAttrL2CacheSize"},
		{&p.SharedPerSM, driver.DevAttrMaxSharedMemoryPerMultiprocessor, "DevAttrMaxSharedMemoryPerMultiprocessor"},
	} {
		n, err := dev.Attribute(a.attr)
		if err != nil {
			return cudadevicetable.Profile{}, fmt.Errorf("read %s: %w", a.name, err)
		}
		*a.v = cudadevicetable.Value{Value: int64(n), Source: cudadevicetable.Probed, Instrument: a.name}
	}
	return p, nil
}

// emitEgraph writes the e-graph decoder's kernels for the profile named
// target, as built for cfg, to dir/<target>/: llama_egraph.cu, the source
// llama-infer would hand NVRTC, and names.txt, its kernels' name
// expressions, one per line. It needs no GPU; compile the source with
// nvidia/x/cmd/cudacompilecheck to see each kernel's registers, spills
// and shared memory for that target.
func emitEgraph(dir, target string, cfg *ModelConfig, opt egraphOptions) error {
	p, err := cudadevicetable.LookupProfile(target)
	if err != nil {
		return err
	}
	opt.Profile = p
	// Without weights, a Qwen2 config is the only sign of QKV biases.
	bias := cfg.ModelType == "qwen2"
	plans, err := buildEgraphPlans(cfg, bias, opt)
	if err != nil {
		return fmt.Errorf("build e-graph plans for %s: %w", target, err)
	}
	eg := &egraphDecoder{plans: plans, megas: make(map[*cudalower.Plan]cudalower.Megakernel)}
	if (opt.Autonomous || opt.PGOCacheDir != "") && cfg.NumHiddenLayers > 1 {
		if eg.autonomous, err = NewAutonomousDecodeEngine(AutonomousDecodeConfig{
			Model:     cfg,
			QKVBias:   bias,
			LayerL:    0,
			LayerNext: min(1, max(0, cfg.NumHiddenLayers-1)),
			BatchM:    1,
			Target:    p.Target,
			Device:    p.Product,
			DeviceSMs: int(p.SMs.Value),
			CacheDir:  opt.PGOCacheDir,
		}); err != nil {
			return err
		}
	}
	if opt.Mega {
		for _, pl := range eg.decodePlans() {
			if eg.megas[pl], err = pl.Megakernel(""); err != nil {
				return err
			}
		}
	}
	src, names, err := eg.source()
	if err != nil {
		return err
	}
	out := filepath.Join(dir, p.Target)
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(out, "llama_egraph.cu"), []byte(src), 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(out, "names.txt"), []byte(strings.Join(names, "\n")+"\n"), 0o644); err != nil {
		return err
	}
	fmt.Printf("[E-Graph] %s (%s, %d SMs %s, %d B shared/block): %d kernels -> %s\n",
		p.Target, p.Product, p.SMs.Value, p.SMs.Source, p.SharedPerBlockOptin.Value, len(names), out)
	return nil
}
