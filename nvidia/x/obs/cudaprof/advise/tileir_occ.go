package advise

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// maxRegsPerSM is the SM register file capacity (65536 32-bit registers)
	// on Hopper/Blackwell architectures (sm_90/sm_100/sm_103/sm_120/sm_121).
	maxRegsPerSM = 65536

	// minOccHint is the minimum Tile IR occupancy hint (CTAs/SM) that can
	// over-commit the SM register file against per-CTA register demand.
	minOccHint = 2
)

var occHintTextRE = regexp.MustCompile(`(?i)occupancy(?:[_\s-]*hint)?\s*[=:]\s*(\d+)`)

// extractTileIROccupancyHints collects per-kernel occupancy hints from tileiras
// compiler remarks and capture metadata JSON. A key of "" applies as a
// capture-wide default when only a single hint is recorded.
func extractTileIROccupancyHints(cap *obsprofcore.Capture, remarks []tileir.Remark) map[string]int {
	hints := make(map[string]int)
	for _, rmk := range remarks {
		h := remarkOccupancyHint(rmk)
		if h >= minOccHint && h > hints[rmk.Function] {
			hints[rmk.Function] = h
		}
	}
	if cap != nil && len(cap.Metadata) > 0 {
		var m map[string]any
		if json.Unmarshal(cap.Metadata, &m) == nil {
			collectMetadataOccHints(m, hints)
		}
	}
	return hints
}

func remarkOccupancyHint(rmk tileir.Remark) int {
	for _, key := range []string{"Occupancy", "occupancy", "OccupancyHint", "occupancy_hint", "MinBlocksPerSM"} {
		if raw, ok := rmk.Args[key]; ok {
			if n, err := strconv.Atoi(strings.TrimSpace(raw)); err == nil && n > 0 {
				return n
			}
		}
	}
	for _, text := range []string{rmk.Remark, rmk.Reason} {
		if m := occHintTextRE.FindStringSubmatch(text); len(m) == 2 {
			if n, err := strconv.Atoi(m[1]); err == nil && n > 0 {
				return n
			}
		}
	}
	return 0
}

func collectMetadataOccHints(m map[string]any, hints map[string]int) {
	for _, key := range []string{"occupancy_hint", "tileir_occupancy", "tileir_occupancy_hint"} {
		if v, ok := m[key]; ok {
			if f, ok := v.(float64); ok && int(f) >= minOccHint && int(f) > hints[""] {
				hints[""] = int(f)
			}
		}
	}
	if sub, ok := m["occupancy_hints"].(map[string]any); ok {
		for k, v := range sub {
			if f, ok := v.(float64); ok && int(f) >= minOccHint && int(f) > hints[k] {
				hints[k] = int(f)
			}
		}
	}
}

// auditTileIROccupancyOvercommit detects Tile IR / sm_103 occupancy-hint
// register over-commitment: a tileiras occupancy hint h >= 2 where per-CTA
// register demand (regs/thread * threads/CTA) multiplied by h exceeds the SM
// register file budget (65536 on Hopper/Blackwell).
//
// Dynamic register reallocation instructions (USETMAXREG.TRY_ALLOC) alone are
// not flagged, because warp-specialized kernels legitimately use them within
// the SM register file budget.
func auditTileIROccupancyOvercommit(cap *obsprofcore.Capture, arch string, resources []kernelResource, launchesByKernel map[string]launchRecord, remarks []tileir.Remark, report *Report) {
	if report == nil {
		return
	}
	regBudget := maxRegsPerSM
	if dev, err := sass.LookupDevice(arch); err == nil && dev.MaxRegistersPerSM > 0 {
		regBudget = dev.MaxRegistersPerSM
	}

	hints := extractTileIROccupancyHints(cap, remarks)

	for _, k := range resources {
		h := hints[k.Name]
		if h < minOccHint {
			h = hints[""]
		}
		if h < minOccHint || k.Registers <= 0 {
			continue
		}
		threadsPerBlock := 128
		if l, ok := launchesByKernel[k.Name]; ok && l.BlockThreads > 0 {
			threadsPerBlock = l.BlockThreads
		} else if k.ReqNTID[0] > 0 {
			threadsPerBlock = k.ReqNTID[0] * max(1, k.ReqNTID[1]) * max(1, k.ReqNTID[2])
		}
		regsPerCTA := k.Registers * threadsPerBlock
		if regsPerCTA*h <= regBudget {
			continue
		}
		budgetPerCTA := regBudget / h
		maxRegsPerThread := budgetPerCTA / max(1, threadsPerBlock)
		report.Items = append(report.Items, Item{
			Rule:          "tileir-occupancy-overcommit",
			Severity:      SeverityCost,
			Category:      CategoryRegisterPressure,
			EvidenceLevel: EvidenceObserved,
			Location:      Location{Kernel: k.Name, Module: k.module},
			Finding: fmt.Sprintf("Tile IR occupancy over-commit in kernel %q: occupancy hint %d CTAs/SM requires <=%d regs/CTA (%d regs/SM / %d), but %d regs/thread × %d threads = %d regs/CTA",
				k.Name, h, budgetPerCTA, regBudget, h, k.Registers, threadsPerBlock, regsPerCTA),
			ActionableRecommendation: fmt.Sprintf("Lower the Tile IR occupancy hint from %d to 1 (or cut register demand to <=%d regs/thread) so tileiras does not spill or stall on dynamic register allocation (USETMAXREG.TRY_ALLOC).", h, maxRegsPerThread),
			NextMeasurement:          "recompile with occupancy=1 and compare SASS spills (LDL/STL), USETMAXREG.TRY_ALLOC count, and device time",
		})
	}
}
