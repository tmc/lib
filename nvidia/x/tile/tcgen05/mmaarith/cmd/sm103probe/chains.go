package main

import (
	"crypto/sha256"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith/internal/probe"
)

type chainKind struct {
	name  string
	kStep int
	idesc uint32
}

func chainKinds() ([]chainKind, error) {
	const mx = tcgen05.KindMXF4
	desc, err := (tcgen05.InstDesc{
		Kind: mx, AType: tcgen05.ElemE2M1, BType: tcgen05.ElemE2M1,
		M: probe.ChainM, N: probe.ChainN, K: 64, ScaleType: tcgen05.ScaleUE8M0,
	}).Encode()
	if err != nil {
		return nil, err
	}
	return []chainKind{
		{"bf16", 16, probe.F16InstDesc(probe.ChainM, probe.ChainN, true, false, false, false, false)},
		{"mxf8", 32, probe.MXF8InstDesc(probe.ChainN, false, false, 0, 0)},
		{"mxf4", 64, desc},
	}, nil
}

func launchChains(dev *cuda.Device, mod *cuda.Module, kind, steps, batch int, desc uint32, input []byte, output []uint32) error {
	fn, err := mod.Function("probe_chain")
	if err != nil {
		return err
	}
	return dev.WithContext(func() error {
		in, err := cuda.Alloc[byte](dev, len(input))
		if err != nil {
			return err
		}
		defer in.Close()
		if err := in.CopyFromHost(input); err != nil {
			return err
		}
		out, err := cuda.Alloc[uint32](dev, len(output))
		if err != nil {
			return err
		}
		defer out.Close()
		if err := cuda.OwnedKernel(fn).Grid(uint32(batch), 1, 1).Block(128, 1, 1).SharedMem(8192).Launch(
			in, uint32(kind), desc, uint32(steps), out); err != nil {
			return err
		}
		return out.CopyToHost(output)
	})
}

func runChainFuzz(dev *cuda.Device, mod *cuda.Module, summary *probe.Stage6BSummary, samples *[]probe.BitMismatch, tiles int, seed uint64) error {
	kinds, err := chainKinds()
	if err != nil {
		return err
	}
	const batchSize = 16
	for kind, info := range kinds {
		lengths := []int{960, 2880}
		if kind == 2 {
			lengths = []int{64, 960, 2880}
		}
		for _, k := range lengths {
			steps := k / info.kStep
			for di, dist := range probe.ChainDistributions {
				st := probe.Stage6BDistStats{Kind: info.name, Distribution: dist.Name, Seed: seed, Tiles: tiles, K: k, Steps: steps}
				stride := steps * probe.ChainStepBytes(kind)
				hardware, reference := sha256.New(), sha256.New()
				const dots = probe.ChainM * probe.ChainN
				for start := 0; start < tiles; start += batchSize {
					n := min(batchSize, tiles-start)
					input := make([]byte, n*stride)
					want := make([]uint32, n*dots)
					got := make([]uint32, len(want))
					var wg sync.WaitGroup
					var prior [batchSize]int64
					for tile := range n {
						wg.Go(func() {
							ts := probe.ChainSeed(seed, kind, k, di, start+tile)
							prior[tile] = probe.MakeChain(kind, steps, dist, ts, input[tile*stride:][:stride], want[tile*dots:][:dots])
						})
					}
					wg.Wait()
					for _, n := range prior[:n] {
						st.NonzeroC += n
					}
					if err := launchChains(dev, mod, kind, steps, n, info.idesc, input, got); err != nil {
						return fmt.Errorf("%s K=%d %s tile %d: %w", info.name, k, dist.Name, start, err)
					}
					probe.HashWords(hardware, got)
					probe.HashWords(reference, want)
					if start == 0 {
						st.Sample = probe.SampleWords(got[:dots])
					}
					for i, w := range want {
						if got[i] != w {
							st.Mismatches++
							if len(*samples) < maxFuzzSamples {
								*samples = append(*samples, probe.BitMismatch{
									Stage: "6b_chain", Kind: info.name, Name: fmt.Sprintf("%s seed=%d K=%d", dist.Name, seed, k),
									Tile: start + i/dots, Row: i % dots / probe.ChainN, Col: i % probe.ChainN,
									IDesc: fmt.Sprintf("%#08x", info.idesc), C: "0x00000000",
									EnableD: steps > 1, Expected: fmt.Sprintf("%#08x", w), Observed: fmt.Sprintf("%#08x", got[i]),
								})
							}
						}
					}
					st.DotsChecked += int64(len(want))
				}
				st.HardwareSHA256 = fmt.Sprintf("%x", hardware.Sum(nil))
				st.ReferenceSHA256 = fmt.Sprintf("%x", reference.Sum(nil))
				recordDistribution(summary, st)
			}
		}
	}
	return nil
}
