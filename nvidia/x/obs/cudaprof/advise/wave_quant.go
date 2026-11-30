package advise

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// waveQuantMinSharePct is the minimum share of total device kernel time
	// before a launch configuration is audited for wave quantization.
	waveQuantMinSharePct = 5.0

	// waveQuantMaxTailUtil flags a multi-wave grid whose final partial wave
	// occupies fewer than 50% of wave slots (SMs * resident_blocks_per_sm).
	waveQuantMaxTailUtil = 0.50

	// waveQuantMinWastedSlots flags a multi-wave grid where at least 25% of
	// total allocated wave slots sit idle in the tail wave.
	waveQuantMinWastedSlots = 0.25
)

type waveConfig struct {
	name        string
	grid, block [3]int
}

type waveKernelStats struct {
	waveConfig
	launches int
	totalNs  uint64
}

// auditWaveQuantization flags hot launch configurations whose grid either launches
// fewer CTAs than one full wave (SMs * resident_blocks_per_sm) or leaves a
// large partial tail wave (waves > 1 with tail utilization < 50% or wasted
// wave slots >= 25%). SM counts come from capture metadata / devicetable via
// captureSMCountWithPTX and resident blocks per SM from sass.LookupDevice.
func auditWaveQuantization(cap *obsprofcore.Capture, report *Report, resources []kernelResource, ptx parsedPTX) {
	if cap == nil || report == nil {
		return
	}
	sms, ok := captureSMCountWithPTX(cap, ptx)
	if !ok || sms.n <= 0 {
		return
	}
	streamEvents, _ := timeline.Events(cap)
	byConfig := make(map[waveConfig]*waveKernelStats)
	var total uint64
	for _, events := range streamEvents {
		for _, ev := range events {
			sub := strings.ToLower(ev.Subtype)
			if (sub != "kernel" && sub != "") || ev.Name == "" {
				continue
			}
			d := ev.DurationNs
			if d == 0 && ev.End > ev.Start {
				d = ev.End - ev.Start
			}
			total += d
			if dim3Threads(ev.Grid) <= 0 {
				continue
			}
			config := waveConfig{name: ev.Name, grid: ev.Grid, block: ev.Block}
			g := byConfig[config]
			if g == nil {
				g = &waveKernelStats{waveConfig: config}
				byConfig[config] = g
			}
			g.launches++
			g.totalNs += d
		}
	}
	if total == 0 {
		return
	}

	arch := archFromParsedPTX(cap, ptx)
	dev, devErr := sass.LookupDevice(arch)
	resByName := make(map[string]kernelResource, len(resources))
	for _, r := range resources {
		resByName[r.Name] = r
	}
	dynByName := dynamicSharedByKernel(cap.Profile)

	ranked := make([]*waveKernelStats, 0, len(byConfig))
	for _, g := range byConfig {
		ranked = append(ranked, g)
	}
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].totalNs != ranked[j].totalNs {
			return ranked[i].totalNs > ranked[j].totalNs
		}
		if ranked[i].name != ranked[j].name {
			return ranked[i].name < ranked[j].name
		}
		if c := slices.Compare(ranked[i].grid[:], ranked[j].grid[:]); c != 0 {
			return c < 0
		}
		return slices.Compare(ranked[i].block[:], ranked[j].block[:]) < 0
	})

	alreadyFlagged := make(map[string]bool)
	for _, it := range report.Items {
		if it.Rule == "wave-quantization" && it.Location.Kernel != "" {
			alreadyFlagged[it.Location.Kernel] = true
		}
	}

	for _, g := range ranked {
		if alreadyFlagged[g.name] {
			continue
		}
		share := float64(g.totalNs) * 100.0 / float64(total)
		if share < waveQuantMinSharePct {
			break
		}
		ctas := dim3Threads(g.grid)
		threads := dim3Threads(g.block)
		geometry := fmt.Sprintf("grid %v", g.grid)
		if threads > 0 {
			geometry += fmt.Sprintf(", block %v", g.block)
		}

		residentPerSM := 1
		if devErr == nil {
			if kr, hasRes := resByName[g.name]; hasRes {
				if threads <= 0 && kr.ReqNTID[0] > 0 {
					threads = kr.ReqNTID[0] * max(1, kr.ReqNTID[1]) * max(1, kr.ReqNTID[2])
				}
				if threads <= 0 {
					threads = 128
				}
				occ := sass.KernelResource{
					Registers:       kr.Registers,
					StaticSharedMem: kr.SharedMemBytes,
				}.CalculateDevice(dev, threads, dynByName[g.name])
				if occ.ActiveBlocks > 0 {
					residentPerSM = occ.ActiveBlocks
				}
			}
		}
		waveCapacity := sms.n * residentPerSM
		if waveCapacity <= 0 {
			continue
		}

		var finding string
		switch {
		case ctas < waveCapacity:
			fillPct := float64(ctas) * 100.0 / float64(waveCapacity)
			finding = fmt.Sprintf("Wave quantization underfill: kernel %q (%s) holds %.1f%% of kernel time (%.3f ms over %d launches) and launches %d CTAs against a single-wave capacity of %d (%s x %d resident block(s)/SM, %.1f%% of one wave)",
				g.name, geometry, share, float64(g.totalNs)/1e6, g.launches, ctas, waveCapacity, sms.describe(), residentPerSM, fillPct)
		case ctas%waveCapacity != 0:
			totalWaves := (ctas + waveCapacity - 1) / waveCapacity
			tail := ctas % waveCapacity
			tailUtil := float64(tail) / float64(waveCapacity)
			wasted := float64(totalWaves*waveCapacity-ctas) / float64(totalWaves*waveCapacity)
			if tailUtil >= waveQuantMaxTailUtil && wasted < waveQuantMinWastedSlots {
				continue
			}
			finding = fmt.Sprintf("Wave quantization tail loss: kernel %q (%s) holds %.1f%% of kernel time (%.3f ms over %d launches) and launches %d CTAs across %d waves of %d (%s x %d resident block(s)/SM): last wave uses %d/%d slots (%.1f%% tail utilization, %.1f%% wasted wave slots)",
				g.name, geometry, share, float64(g.totalNs)/1e6, g.launches, ctas, totalWaves, waveCapacity, sms.describe(), residentPerSM, tail, waveCapacity, tailUtil*100.0, wasted*100.0)
		default:
			continue
		}

		report.Items = append(report.Items, Item{
			Rule:                     "wave-quantization",
			Severity:                 SeverityCost,
			Category:                 CategoryArchitectureCompute,
			EvidenceLevel:            EvidenceObserved,
			DeviceTimeNanos:          int64(g.totalNs),
			ShareOfProfile:           share,
			Location:                 Location{Kernel: g.name},
			Finding:                  finding,
			ActionableRecommendation: waveQuantRecommendation(g.name, waveCapacity),
			NextMeasurement:          "compare kernel duration and sm__cycles_active.avg.pct_of_peak_sustained_elapsed before and after adjusting grid/tile size to fill full waves",
		})
	}
}

func waveQuantRecommendation(kernel string, waveCapacity int) string {
	low := strings.ToLower(kernel)
	switch {
	case strings.Contains(low, "attn") || strings.Contains(low, "attention") || strings.Contains(low, "flash") || strings.Contains(low, "fmha") || strings.Contains(low, "sdpa"):
		return fmt.Sprintf("Use split-KV attention (FlashDecoding / split along sequence length with a small combine pass) to increase CTAs toward a multiple of %d (SMs x resident blocks/SM) and eliminate partial-wave tail idle time.", waveCapacity)
	case strings.Contains(low, "moe") || strings.Contains(low, "expert") || strings.Contains(low, "grouped_gemm"):
		return fmt.Sprintf("Schedule MoE experts in parallel (grouped GEMM / persistent expert tiles) or split M/K tiles so total CTAs approach a multiple of %d (SMs x resident blocks/SM).", waveCapacity)
	default:
		return fmt.Sprintf("Adjust tile size or apply split-K / persistent CTA scheduling so the launch grid approaches a multiple of %d (SMs x resident blocks/SM) and avoids tail-wave underutilization.", waveCapacity)
	}
}
