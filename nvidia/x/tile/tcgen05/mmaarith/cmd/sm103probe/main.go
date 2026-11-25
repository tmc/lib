// Command sm103probe is a standalone GB300 (sm_103a) / B200 (sm_100a) hardware
// validation & differential fuzzer CLI for tcgen05 MMA reference arithmetic.
//
// Run on an idle GB300:
//
//	go run ./x/tile/tcgen05/mmaarith/cmd/sm103probe --mode=all --receipt=/tmp/sm103a_receipt.json
//
// To dump the self-contained CUDA C++ probe source for offline nvcc/nvdisasm inspection:
//
//	go run ./x/tile/tcgen05/mmaarith/cmd/sm103probe --mode=dump-cuda > sm103_probe.cu
package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith/internal/probe"
)

func main() {
	mode := flag.String("mode", "all", "run mode: 6a, 6b, all, or dump-cuda")
	preregPath := flag.String("preregistered", "x/tile/tcgen05/mmaarith/testdata/sm103a_preregistered.json", "path to committed sm103a_preregistered.json")
	receiptPath := flag.String("receipt", "", "optional path to write JSON provenance & mismatch receipt (also prints summary to stdout)")
	fuzzTiles := flag.Int("fuzz-tiles", 16, "number of 128x256 (32,768-dot) tiles per (kind, distribution) in Stage 6B")
	seed := flag.Uint64("seed", 0x103a2026, "PRNG seed for Stage 6B differential fuzzing")
	chained := flag.Bool("chained", false, "also fuzz chained K=960 and K=2880 in Stage 6B")
	verifyHostEmu := flag.Bool("verify-hostemu", false, "compare random Layout F tiles on hostemu and hardware in Stage 6A")
	fuzzSeeds := flag.Int("fuzz-seeds", 1, "number of deterministic Stage 6B seeds")
	archOverride := flag.String("arch", "auto", "NVRTC physical target arch (auto, sm_103a, sm_100a)")
	devOrdinal := flag.Int("device", 0, "CUDA device ordinal")
	flag.Parse()

	if *mode == "dump-cuda" {
		fmt.Print(probe.SM103ProbeKernelsCUDA + probe.ChainProbeCUDA)
		return
	}

	if err := run(*mode, *preregPath, *receiptPath, *fuzzTiles, *fuzzSeeds, *seed, *archOverride, *devOrdinal, *verifyHostEmu, *chained); err != nil {
		fmt.Fprintf(os.Stderr, "sm103probe: %v\n", err)
		os.Exit(1)
	}
}

func run(mode, preregPath, receiptPath string, fuzzTiles, fuzzSeeds int, seed uint64, archOverride string, devOrdinal int, verifyHostEmu, chained bool) error {
	if fuzzTiles < 1 || fuzzSeeds < 1 {
		return fmt.Errorf("fuzz-tiles and fuzz-seeds must be positive")
	}
	if mode != "6a" && mode != "6b" && mode != "all" {
		return fmt.Errorf("unknown mode %q", mode)
	}
	if err := driver.Load(""); err != nil {
		return fmt.Errorf("CUDA driver unavailable (run on a GB300/B200 GPU pod): %w", err)
	}
	if err := cuda.Init(); err != nil {
		return fmt.Errorf("cuda.Init: %w", err)
	}
	dev, err := cuda.NewDevice(devOrdinal)
	if err != nil {
		return fmt.Errorf("cuda.NewDevice(%d): %w", devOrdinal, err)
	}
	defer dev.Close()

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return fmt.Errorf("ComputeCapability: %w", err)
	}
	if major != 10 || (minor != 0 && minor != 3) {
		return fmt.Errorf("device %d is sm_%d%d; tcgen05 requires sm_100a (B200) or sm_103a (GB300)", devOrdinal, major, minor)
	}

	prov := collectProvenance(dev, major, minor)
	targetArch := prov.SMArch
	if archOverride != "" && archOverride != "auto" {
		targetArch = archOverride
		prov.SMArch = targetArch
	}

	prog, err := nvrtc.CreateProgram(probe.SM103ProbeKernelsCUDA+probe.ChainProbeCUDA, "sm103_mmaarith_probe.cu")
	if err != nil {
		return fmt.Errorf("nvrtc.CreateProgram: %w", err)
	}
	defer func() { _ = prog.Destroy() }()
	if err := prog.Compile("--gpu-architecture=" + targetArch); err != nil {
		logText, _ := prog.Log()
		return fmt.Errorf("nvrtc.Compile(%s): %w\n%s", targetArch, err, logText)
	}
	cubin, err := prog.CUBIN()
	if err != nil {
		return fmt.Errorf("nvrtc.CUBIN(%s): %w", targetArch, err)
	}
	var rawMod driver.Module
	if err := dev.WithContext(func() error {
		var loadErr error
		rawMod, loadErr = driver.ModuleLoadData(cubin)
		return loadErr
	}); err != nil {
		return fmt.Errorf("driver.ModuleLoadData(%s): %w", targetArch, err)
	}
	mod, err := cuda.OwnModule(dev, rawMod)
	if err != nil {
		_ = dev.WithContext(rawMod.Close)
		return fmt.Errorf("cuda.OwnModule(%s): %w", targetArch, err)
	}
	defer mod.Close()

	receipt := probe.HardwareRunReceipt{
		SchemaVersion: 1,
		Mode:          mode,
		Provenance:    prov,
		Mismatches:    []probe.BitMismatch{},
	}

	if mode == "6a" || mode == "all" {
		raw, err := readPreregistered(preregPath)
		if err != nil {
			return err
		}
		var prereg probe.SM103PreregisteredFile
		if err := json.Unmarshal(raw, &prereg); err != nil {
			return fmt.Errorf("unmarshal preregistered JSON: %w", err)
		}
		h := sha256.Sum256(raw)
		s6a := &probe.Stage6ASummary{
			PreregisteredSHA256: hex.EncodeToString(h[:]),
			ObservedWords:       make(map[string]string),
			LayoutHashes:        make(map[string]string),
		}

		mmBF16, err := runU16Preregistered(dev, mod, prereg.BF16, true, s6a.ObservedWords)
		if err != nil {
			return err
		}
		s6a.BF16Checked = len(prereg.BF16)
		s6a.BF16Mismatches = len(mmBF16)
		receipt.Mismatches = append(receipt.Mismatches, mmBF16...)

		mmF16, err := runU16Preregistered(dev, mod, prereg.F16, false, s6a.ObservedWords)
		if err != nil {
			return err
		}
		s6a.F16Checked = len(prereg.F16)
		s6a.F16Mismatches = len(mmF16)
		receipt.Mismatches = append(receipt.Mismatches, mmF16...)

		mmMXF8, err := runMXF8Preregistered(dev, mod, prereg.MXF8, s6a.ObservedWords)
		if err != nil {
			return err
		}
		s6a.MXF8Checked = len(prereg.MXF8)
		s6a.MXF8Mismatches = len(mmMXF8)
		receipt.Mismatches = append(receipt.Mismatches, mmMXF8...)

		for ti, p := range prereg.N256TwoChunk {
			tile := probe.GenerateN256TwoChunkTile(p.Seed, p.ScaleID)
			obs, err := launchMXF8(dev, mod, &tile)
			if err != nil {
				return err
			}
			tot, mm, recs := probe.CompareMXF8Tile("6a_n256_two_chunk", p.Name, ti, &tile, obs, 32)
			s6a.N256TwoChunkDots += tot
			s6a.N256TwoChunkMismatch += mm
			receipt.Mismatches = append(receipt.Mismatches, recs...)
		}

		for ti, p := range prereg.Lane5Desc {
			aVals, bVals, expectedLanes := probe.GenerateLane5DescTile(p)
			obs, err := launchLane5(dev, mod, p, aVals, bVals)
			if err != nil {
				return err
			}
			s6a.LayoutHashes[p.Name] = probe.HashUint32LE(obs)
			for _, cell := range p.SampleLanes {
				key := fmt.Sprintf("%s/%d/%d", p.Name, cell.RowOrLane, cell.Col)
				s6a.ObservedWords[key] = fmt.Sprintf("0x%08x", obs[cell.RowOrLane*p.N+cell.Col])
			}
			for i, exp := range expectedLanes {
				s6a.Lane5DescCellsChecked++
				if obs[i] != exp {
					s6a.Lane5DescMismatch++
					if len(receipt.Mismatches) < 256 {
						kind := "f16"
						if p.BF16 {
							kind = "bf16"
						}
						receipt.Mismatches = append(receipt.Mismatches, probe.BitMismatch{
							Stage:          "6a_lane5_desc",
							Kind:           kind,
							Name:           p.Name,
							Tile:           ti,
							Row:            i / p.N,
							Col:            i % p.N,
							IDesc:          p.IDesc,
							C:              fmt.Sprintf("0x%08x", probe.TMEMSentinelNaN),
							Expected:       fmt.Sprintf("0x%08x", exp),
							Observed:       fmt.Sprintf("0x%08x", obs[i]),
							Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
						})
					}
				}
			}
		}
		if verifyHostEmu {
			cases := layoutFCases()
			if err := verifyLayoutF(context.Background(), cases); err != nil {
				return err
			}
			for _, c := range cases {
				got, err := launchLane5(dev, mod, c.probe, c.a, c.b)
				if err != nil {
					return err
				}
				if err := equalLayoutF(c, got); err != nil {
					return err
				}
				s6a.Lane5HostEmuCells += len(got)
				s6a.RandomLayoutF = append(s6a.RandomLayoutF, probe.LayoutFCapture{
					Name: c.probe.Name, Seed: c.probe.Seed, Steps: c.probe.KSteps,
					Words: len(got), SHA256: probe.HashUint32LE(got), Sample: probe.SampleWords(got),
				})
			}
			s6a.Lane5HostEmuVerified = true
		}
		receipt.Stage6A = s6a
	}

	if mode == "6b" || mode == "all" {
		s6b := &probe.Stage6BSummary{Seed: seed, TilesPerDist: fuzzTiles}
		for i := range fuzzSeeds {
			runSeed := seed + uint64(i)
			s6b.Seeds = append(s6b.Seeds, runSeed)
			if err := runFuzz(dev, mod, s6b, &receipt.Mismatches, fuzzTiles, runSeed); err != nil {
				return fmt.Errorf("fuzz seed %d: %w", runSeed, err)
			}
			if chained {
				if err := runChainFuzz(dev, mod, s6b, &receipt.Mismatches, fuzzTiles, runSeed); err != nil {
					return fmt.Errorf("chain seed %d: %w", runSeed, err)
				}
			}
		}
		receipt.Stage6B = s6b
	}

	receipt.Passed = len(receipt.Mismatches) == 0 && (receipt.Stage6B == nil || receipt.Stage6B.TotalMismatches == 0)

	outJSON, err := json.MarshalIndent(&receipt, "", "  ")
	if err != nil {
		return err
	}
	outJSON = append(outJSON, '\n')
	if receiptPath != "" {
		if err := os.WriteFile(receiptPath, outJSON, 0o644); err != nil {
			return fmt.Errorf("write receipt %s: %w", receiptPath, err)
		}
	}
	fmt.Print(string(outJSON))
	if !receipt.Passed {
		return fmt.Errorf("detected hardware bit mismatches (see JSON receipt)")
	}
	return nil
}

const maxFuzzSamples = 256

func recordDistribution(s *probe.Stage6BSummary, st probe.Stage6BDistStats) {
	s.PerDistribution = append(s.PerDistribution, st)
	s.TotalDots += st.DotsChecked
	s.TotalMismatches += st.Mismatches
	fmt.Fprintf(os.Stderr, "fuzz: seed %d %s %s K=%d steps=%d: %d tiles, %d/%d mismatches\n",
		st.Seed, st.Kind, st.Distribution, st.K, st.Steps, st.Tiles, st.Mismatches, st.DotsChecked)
}

type fuzzResult struct {
	dots, misses int
	samples      []probe.BitMismatch
	err          error
}

func runFuzz(dev *cuda.Device, mod *cuda.Module, summary *probe.Stage6BSummary, samples *[]probe.BitMismatch, tiles int, seed uint64) error {
	var device sync.Mutex
	for di, dist := range probe.AllFuzzDists() {
		for _, kind := range []string{"bf16", "f16", "mxf8"} {
			st := probe.Stage6BDistStats{Kind: kind, Distribution: string(dist), Tiles: tiles, Seed: seed, Steps: 1}
			check := func(ti int) fuzzResult {
				const perTile = 8
				switch kind {
				case "mxf8":
					tile := probe.GenerateMXF8FuzzTile(probe.TileSeed(seed, 0xe4a30000, di, ti), dist)
					device.Lock()
					obs, err := launchMXF8(dev, mod, &tile)
					device.Unlock()
					if err != nil {
						return fuzzResult{err: err}
					}
					n, m, r := probe.CompareMXF8Tile("6b_fuzz", string(dist), ti, &tile, obs, perTile)
					return fuzzResult{n, m, r, nil}
				default:
					tag := uint64(0x0f160000)
					bf16 := kind == "bf16"
					if bf16 {
						tag = 0xbf160000
					}
					tile := probe.GenerateF16FuzzTile(probe.TileSeed(seed, tag, di, ti), dist, bf16)
					device.Lock()
					obs, err := launchF16(dev, mod, &tile)
					device.Unlock()
					if err != nil {
						return fuzzResult{err: err}
					}
					n, m, r := probe.CompareF16Tile("6b_fuzz", string(dist), ti, &tile, obs, perTile)
					return fuzzResult{n, m, r, nil}
				}
			}
			const batchSize = 32
			for start := 0; start < tiles; start += batchSize {
				var results [batchSize]fuzzResult
				n := min(batchSize, tiles-start)
				var wg sync.WaitGroup
				for i := range n {
					wg.Go(func() { results[i] = check(start + i) })
				}
				wg.Wait()
				for i, r := range results[:n] {
					if r.err != nil {
						return fmt.Errorf("%s %s tile %d: %w", kind, dist, start+i, r.err)
					}
					st.DotsChecked += int64(r.dots)
					st.Mismatches += int64(r.misses)
					keep := min(len(r.samples), max(0, maxFuzzSamples-len(*samples)))
					*samples = append(*samples, r.samples[:keep]...)
				}
			}
			recordDistribution(summary, st)
		}
	}
	return nil
}

func readPreregistered(p string) ([]byte, error) {
	if raw, err := os.ReadFile(p); err == nil {
		return raw, nil
	}
	// Fallback relative to package directory when invoked from cmd/sm103probe.
	alt := filepath.Join("..", "..", "testdata", "sm103a_preregistered.json")
	if raw, err := os.ReadFile(alt); err == nil {
		return raw, nil
	}
	return nil, fmt.Errorf("read preregistered file %q (or %q)", p, alt)
}

func collectProvenance(dev *cuda.Device, major, minor int) probe.HardwareProvenance {
	name, _ := dev.Name()
	smCount, _ := dev.MultiprocessorCount()
	clkKHz, _ := dev.Attribute(driver.DevAttrClockRate)
	drvInt, _ := driver.DriverGetVersion()

	cudaVer := fmt.Sprintf("%d.%d", drvInt/1000, (drvInt%1000)/10)
	toolchain := "nvrtc"
	if nvMaj, nvMin, err := nvrtc.Version(); err == nil {
		toolchain = fmt.Sprintf("nvrtc-%d.%d", nvMaj, nvMin)
		cudaVer = fmt.Sprintf("%d.%d (driver %d.%d)", nvMaj, nvMin, drvInt/1000, (drvInt%1000)/10)
	}
	drvStr := fmt.Sprintf("%d.%d", drvInt/1000, (drvInt%1000)/10)
	curClk := clkKHz / 1000
	maxClk := clkKHz / 1000
	if out, err := exec.Command("nvidia-smi",
		"--query-gpu=driver_version,clocks.current.sm,clocks.max.sm",
		"--format=csv,noheader,nounits",
		"-i", strconv.Itoa(dev.Ordinal())).Output(); err == nil {
		parts := strings.Split(strings.TrimSpace(string(out)), ",")
		if len(parts) >= 3 {
			if s := strings.TrimSpace(parts[0]); s != "" {
				drvStr = s
			}
			if v, err := strconv.Atoi(strings.TrimSpace(parts[1])); err == nil && v > 0 {
				curClk = v
			}
			if v, err := strconv.Atoi(strings.TrimSpace(parts[2])); err == nil && v > 0 {
				maxClk = v
			}
		}
	}
	return probe.HardwareProvenance{
		TimestampUTC:        time.Now().UTC().Format(time.RFC3339),
		DeviceOrdinal:       dev.Ordinal(),
		DeviceName:          name,
		DriverVersion:       drvStr,
		DriverVersionInt:    drvInt,
		CUDAVersion:         cudaVer,
		ComputeCapability:   fmt.Sprintf("%d.%d", major, minor),
		SMArch:              fmt.Sprintf("sm_%d%da", major, minor),
		SMClockMHz:          curClk,
		MaxSMClockMHz:       maxClk,
		MultiprocessorCount: smCount,
		Toolchain:           toolchain,
	}
}

func launchF16(dev *cuda.Device, mod *cuda.Module, tile *probe.F16FuzzTile) ([]uint32, error) {
	fn, err := mod.Function("probe_f16_mma")
	if err != nil {
		return nil, err
	}
	out := make([]uint32, probe.SM103ProbeDotsPerTile)
	err = dev.WithContext(func() error {
		ga, err := cuda.Alloc[uint16](dev, len(tile.A))
		if err != nil {
			return err
		}
		defer ga.Close()
		if err := ga.CopyFromHost(tile.A); err != nil {
			return err
		}
		gb, err := cuda.Alloc[uint16](dev, len(tile.B))
		if err != nil {
			return err
		}
		defer gb.Close()
		if err := gb.CopyFromHost(tile.B); err != nil {
			return err
		}
		gc, err := cuda.Alloc[uint32](dev, len(tile.C))
		if err != nil {
			return err
		}
		defer gc.Close()
		if err := gc.CopyFromHost(tile.C); err != nil {
			return err
		}
		gd, err := cuda.Alloc[uint32](dev, len(out))
		if err != nil {
			return err
		}
		defer gd.Close()
		var enableD uint32
		if tile.EnableD {
			enableD = 1
		}
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(128, 1, 1).SharedMem(16384).Launch(ga, gb, gc, tile.IDesc, enableD, gd); err != nil {
			return err
		}
		return gd.CopyToHost(out)
	})
	return out, err
}

func launchMXF8(dev *cuda.Device, mod *cuda.Module, tile *probe.MXF8FuzzTile) ([]uint32, error) {
	fn, err := mod.Function("probe_mxf8_mma")
	if err != nil {
		return nil, err
	}
	out := make([]uint32, probe.SM103ProbeDotsPerTile)
	err = dev.WithContext(func() error {
		ga, err := cuda.Alloc[uint8](dev, len(tile.A))
		if err != nil {
			return err
		}
		defer ga.Close()
		if err := ga.CopyFromHost(tile.A); err != nil {
			return err
		}
		gb, err := cuda.Alloc[uint8](dev, len(tile.B))
		if err != nil {
			return err
		}
		defer gb.Close()
		if err := gb.CopyFromHost(tile.B); err != nil {
			return err
		}
		gsa, err := cuda.Alloc[uint8](dev, len(tile.SFA))
		if err != nil {
			return err
		}
		defer gsa.Close()
		if err := gsa.CopyFromHost(tile.SFA); err != nil {
			return err
		}
		gsb, err := cuda.Alloc[uint8](dev, len(tile.SFB))
		if err != nil {
			return err
		}
		defer gsb.Close()
		if err := gsb.CopyFromHost(tile.SFB); err != nil {
			return err
		}
		gc, err := cuda.Alloc[uint32](dev, len(tile.C))
		if err != nil {
			return err
		}
		defer gc.Close()
		if err := gc.CopyFromHost(tile.C); err != nil {
			return err
		}
		gd, err := cuda.Alloc[uint32](dev, len(out))
		if err != nil {
			return err
		}
		defer gd.Close()
		var enableD uint32
		if tile.EnableD {
			enableD = 1
		}
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(128, 1, 1).SharedMem(16384).Launch(ga, gb, gsa, gsb, gc, tile.IDesc, enableD, gd); err != nil {
			return err
		}
		return gd.CopyToHost(out)
	})
	return out, err
}

func launchLane5(dev *cuda.Device, mod *cuda.Module, p probe.SM103Lane5DescProbe, aVals, bVals []uint16) ([]uint32, error) {
	fn, err := mod.Function("probe_lane5_desc_f16")
	if err != nil {
		return nil, err
	}
	idesc, err := probe.ParseHexU32(p.IDesc)
	if err != nil {
		return nil, err
	}
	b2i := func(v bool) int32 {
		if v {
			return 1
		}
		return 0
	}
	out := make([]uint32, 128*p.N)
	err = dev.WithContext(func() error {
		ga, err := cuda.Alloc[uint16](dev, len(aVals))
		if err != nil {
			return err
		}
		defer ga.Close()
		if err := ga.CopyFromHost(aVals); err != nil {
			return err
		}
		gb, err := cuda.Alloc[uint16](dev, len(bVals))
		if err != nil {
			return err
		}
		defer gb.Close()
		if err := gb.CopyFromHost(bVals); err != nil {
			return err
		}
		gd, err := cuda.Alloc[uint32](dev, len(out))
		if err != nil {
			return err
		}
		defer gd.Close()
		if err := cuda.OwnedKernel(fn).Grid(1, 1, 1).Block(128, 1, 1).SharedMem(40960).Launch(
			ga, gb, idesc, int32(p.M), int32(p.N), int32(p.KSteps),
			b2i(p.SwizzleA), b2i(p.SwizzleB), b2i(p.BMNMajor), gd); err != nil {
			return err
		}
		return gd.CopyToHost(out)
	})
	return out, err
}

func runU16Preregistered(dev *cuda.Device, mod *cuda.Module, probes []probe.SM103U16Probe, bf16 bool, words map[string]string) ([]probe.BitMismatch, error) {
	type negKey struct{ aNeg, bNeg bool }
	groups := map[negKey][]probe.SM103U16Probe{}
	var order []negKey
	for _, p := range probes {
		k := negKey{p.ANeg, p.BNeg}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], p)
	}
	kind := "f16"
	if bf16 {
		kind = "bf16"
	}
	var mismatches []probe.BitMismatch
	for gi, k := range order {
		ps := groups[k]
		for start := 0; start < len(ps); start += probe.SM103ProbeTileM {
			chunk := ps[start:min(start+probe.SM103ProbeTileM, len(ps))]
			tile := probe.F16FuzzTile{
				BF16:    bf16,
				ANeg:    k.aNeg,
				BNeg:    k.bNeg,
				EnableD: true,
				IDesc:   probe.F16InstDesc(probe.SM103ProbeTileM, probe.SM103ProbeTileN, bf16, k.aNeg, k.bNeg, false, false),
				A:       make([]uint16, probe.SM103ProbeTileM*16),
				B:       make([]uint16, probe.SM103ProbeTileN*16),
				C:       make([]uint32, probe.SM103ProbeDotsPerTile),
			}
			for slot, p := range chunk {
				for j := range 16 {
					av, _ := probe.ParseHexU16(p.A[j])
					bv, _ := probe.ParseHexU16(p.B[j])
					tile.A[slot*16+j] = av
					tile.B[slot*16+j] = bv
				}
				cv, _ := probe.ParseHexU32(p.C)
				tile.C[slot*probe.SM103ProbeTileN+slot] = cv
			}
			obs, err := launchF16(dev, mod, &tile)
			if err != nil {
				return nil, err
			}
			for slot, p := range chunk {
				want, _ := probe.ParseHexU32(p.Expected)
				got := obs[slot*probe.SM103ProbeTileN+slot]
				words[p.Name] = fmt.Sprintf("0x%08x", got)
				if got != want {
					mismatches = append(mismatches, probe.BitMismatch{
						Stage:          "6a_preregistered",
						Kind:           kind,
						Name:           p.Name,
						Tile:           gi,
						Row:            slot,
						Col:            slot,
						IDesc:          fmt.Sprintf("0x%08x", tile.IDesc),
						A:              p.A,
						B:              p.B,
						C:              p.C,
						ANeg:           p.ANeg,
						BNeg:           p.BNeg,
						EnableD:        true,
						Expected:       fmt.Sprintf("0x%08x", want),
						Observed:       fmt.Sprintf("0x%08x", got),
						Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
					})
				}
			}
		}
	}
	return mismatches, nil
}

func runMXF8Preregistered(dev *cuda.Device, mod *cuda.Module, probes []probe.SM103MXF8Probe, words map[string]string) ([]probe.BitMismatch, error) {
	type groupKey struct {
		aNeg, bNeg   bool
		sfAID, sfBID uint8
	}
	groups := map[groupKey][]probe.SM103MXF8Probe{}
	var order []groupKey
	for _, p := range probes {
		k := groupKey{p.ANeg, p.BNeg, p.ScaleAID, p.ScaleBID}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], p)
	}
	var mismatches []probe.BitMismatch
	for gi, k := range order {
		ps := groups[k]
		for start := 0; start < len(ps); start += probe.SM103ProbeTileM {
			chunk := ps[start:min(start+probe.SM103ProbeTileM, len(ps))]
			tile := probe.MXF8FuzzTile{
				ANeg:    k.aNeg,
				BNeg:    k.bNeg,
				EnableD: true,
				ScaleAD: k.sfAID,
				ScaleBD: k.sfBID,
				IDesc:   probe.MXF8InstDesc(probe.SM103ProbeTileN, k.aNeg, k.bNeg, k.sfAID, k.sfBID),
				A:       make([]byte, probe.SM103ProbeTileM*32),
				B:       make([]byte, probe.SM103ProbeTileN*32),
				SFA:     make([]byte, 512),
				SFB:     make([]byte, 1024),
				ScaleA:  make([]byte, probe.SM103ProbeTileM),
				ScaleB:  make([]byte, probe.SM103ProbeTileN),
				C:       make([]uint32, probe.SM103ProbeDotsPerTile),
			}
			for i := range tile.ScaleA {
				tile.ScaleA[i] = 0x7f
			}
			for i := range tile.ScaleB {
				tile.ScaleB[i] = 0x7f
			}
			usedCol := make([]bool, probe.SM103ProbeTileN)
			colOf := make([]int, len(chunk))
			for slot, p := range chunk {
				col := slot
				if p.TargetNCol > 0 && p.TargetNCol < probe.SM103ProbeTileN && !usedCol[p.TargetNCol] {
					col = p.TargetNCol
				} else {
					for usedCol[col] {
						col = (col + 1) % probe.SM103ProbeTileN
					}
				}
				usedCol[col] = true
				colOf[slot] = col
				for j := range 32 {
					av, _ := probe.ParseHexU8(p.A[j])
					bv, _ := probe.ParseHexU8(p.B[j])
					tile.A[slot*32+j] = av
					tile.B[col*32+j] = bv
				}
				sa, _ := probe.ParseHexU8(p.ScaleA)
				sb, _ := probe.ParseHexU8(p.ScaleB)
				tile.ScaleA[slot] = sa
				tile.ScaleB[col] = sb
				cv, _ := probe.ParseHexU32(p.C)
				tile.C[slot*probe.SM103ProbeTileN+col] = cv
			}
			for r := 0; r < probe.SM103ProbeTileM; r++ {
				var atom [4]byte
				atom[k.sfAID] = tile.ScaleA[r]
				probe.PackMXF8ScaleAtom(tile.SFA, r, atom)
			}
			for c := 0; c < probe.SM103ProbeTileN; c++ {
				var atom [4]byte
				atom[k.sfBID] = tile.ScaleB[c]
				probe.PackMXF8ScaleAtom(tile.SFB, c, atom)
			}
			obs, err := launchMXF8(dev, mod, &tile)
			if err != nil {
				return nil, err
			}
			for slot, p := range chunk {
				col := colOf[slot]
				want, err := probe.MXF8CurrentWord(p)
				if err != nil {
					return nil, fmt.Errorf("evaluate %s: %w", p.Name, err)
				}
				got := obs[slot*probe.SM103ProbeTileN+col]
				words[p.Name] = fmt.Sprintf("0x%08x", got)
				if got != want {
					mismatches = append(mismatches, probe.BitMismatch{
						Stage:          "6a_preregistered",
						Kind:           "mxf8",
						Name:           p.Name,
						Tile:           gi,
						Row:            slot,
						Col:            col,
						IDesc:          fmt.Sprintf("0x%08x", tile.IDesc),
						A:              p.A,
						B:              p.B,
						ScaleA:         p.ScaleA,
						ScaleB:         p.ScaleB,
						ScaleAID:       p.ScaleAID,
						ScaleBID:       p.ScaleBID,
						C:              p.C,
						ANeg:           p.ANeg,
						BNeg:           p.BNeg,
						EnableD:        true,
						Expected:       fmt.Sprintf("0x%08x", want),
						Observed:       fmt.Sprintf("0x%08x", got),
						Classification: "unclassified_inspect_sm103a_vs_sm100a_or_port_bug",
					})
				}
			}
		}
	}
	return mismatches, nil
}
