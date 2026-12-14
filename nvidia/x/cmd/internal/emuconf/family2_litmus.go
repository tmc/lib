package emuconf

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// LitmusSpec defines one Family 2 memory-model litmus test together with its
// formal PTX specification from Lustig et al. (ASPLOS 2019), ptx.als, and PTX
// ISA §8.
type LitmusSpec struct {
	ID               string
	Name             string
	PTXAllowed       []string
	WeakOutcomes     []string // outcomes allowed by PTX weak memory or data race, impossible under SC
	ForbiddenOutcome []string // outcomes forbidden by PTX (if observed, indicates emulator imprecision or HW bug)
	ExpectVCRace     bool     // whether PTX classifies the test as racy (data race / missing sync)
	IntraCTA         bool     // runs inside 1 CTA using shared memory (also tested on cudahostemu-hazard)
	NeedsGridSync    bool     // uses cooperative_groups::this_grid().sync()
	NeedsSysScope    bool     // tests system scope fence
	PTXAxiomRef      string
	Description      string
}

// LitmusCatalog is the ordered 25-test Family 2 memory-model litmus suite.
var LitmusCatalog = []LitmusSpec{
	{
		ID:           "L01",
		Name:         "MP-plain",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"10"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3 (data_race); ptx.als:data_race",
		Description:  "2-CTA message passing with plain non-atomic data and flag, no fences",
	},
	{
		ID:           "L02",
		Name:         "MP-fence-cta-xcta",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"10"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3 (morally strong); ptx.als:strong_r (same_cta required)",
		Description:  "2-CTA MP using __threadfence_block() (.cta) across distinct CTAs — insufficient scope",
	},
	{
		ID:           "L03",
		Name:         "MP-acqrel-cta-xcta",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"10"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3; ptx.als:strong_r & sw (.cta cannot cross CTAs)",
		Description:  "2-CTA MP using release.cta/acquire.cta on flag across distinct CTAs — insufficient scope",
	},
	{
		ID:               "L04",
		Name:             "MP-fence-gpu",
		PTXAllowed:       []string{"00", "01", "11"},
		ForbiddenOutcome: []string{"10"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §3.2 (release/acquire patterns); ptx.als:cause_base",
		Description:      "2-CTA MP with __threadfence() (.gpu) + relaxed.gpu atomic flag",
	},
	{
		ID:           "L05",
		Name:         "MP-fence-gpu-weakflag",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"10"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.2-3.3; ptx.als:strong_r (weak st.cg/ld.cg forms no rel/acq pattern)",
		Description:  "2-CTA MP with __threadfence() but weak __stcg/__ldcg flag (no .relaxed flag)",
	},
	{
		ID:               "L06",
		Name:             "MP-acqrel-gpu",
		PTXAllowed:       []string{"00", "01", "11"},
		ForbiddenOutcome: []string{"10"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §3.2 (sw); ptx.als:sw & causality",
		Description:      "2-CTA MP with release.gpu store and acquire.gpu load on flag",
	},
	{
		ID:           "L07",
		Name:         "MP-scope-mismatch",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"10"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3 (bilateral scope inclusion); ptx.als:moral_r",
		Description:  "2-CTA MP with release.gpu writer and acquire.cta reader across distinct CTAs",
	},
	{
		ID:               "L08",
		Name:             "MP-fence-sys",
		PTXAllowed:       []string{"00", "01", "11"},
		ForbiddenOutcome: []string{"10"},
		ExpectVCRace:     false,
		NeedsSysScope:    true,
		PTXAxiomRef:      "Lustig ASPLOS'19 §3.3; ptx.als:sys; PTX ISA §8.6",
		Description:      "2-CTA MP with system-scope fence + relaxed atomic flag",
	},
	{
		ID:           "L09",
		Name:         "SB-plain",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"00"},
		ExpectVCRace: false, // relaxed.gpu atomics are race-free in PTX
		PTXAxiomRef:  "Lustig ASPLOS'19 §4.2; ptx.als (SB 00 allowed with relaxed.gpu)",
		Description:  "2-CTA store buffering with relaxed.gpu atomics and no fences",
	},
	{
		ID:           "L10",
		Name:         "SB-fence-acqrel-gpu",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"00"},
		ExpectVCRace: false,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.1, §4.2; PTX ISA §8 (fence.acq_rel does not forbid SB)",
		Description:  "2-CTA store buffering with fence.acq_rel.gpu (does not order store->load)",
	},
	{
		ID:               "L11",
		Name:             "SB-fence-sc-gpu",
		PTXAllowed:       []string{"01", "10", "11"},
		ForbiddenOutcome: []string{"00"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.2 (sc total order); ptx.als:causality",
		Description:      "2-CTA store buffering with fence.sc.gpu (__threadfence())",
	},
	{
		ID:           "L12",
		Name:         "LB-plain",
		PTXAllowed:   []string{"00", "01", "10", "11"},
		WeakOutcomes: []string{"11"},
		ExpectVCRace: false,
		PTXAxiomRef:  "Lustig ASPLOS'19 §4.3; ptx.als (LB 11 allowed without dep/fence)",
		Description:  "2-CTA load buffering with relaxed.gpu atomics and no fences",
	},
	{
		ID:               "L13",
		Name:             "LB-fence-acqrel-gpu",
		PTXAllowed:       []string{"00", "01", "10"},
		ForbiddenOutcome: []string{"11"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.3; ptx.als:causality",
		Description:      "2-CTA load buffering with fence.acq_rel.gpu",
	},
	{
		ID:           "L14",
		Name:         "IRIW-acqrel-gpu",
		PTXAllowed:   []string{"0000", "0001", "0010", "0011", "0100", "0101", "0110", "0111", "1000", "1001", "1010", "1011", "1100", "1101", "1110", "1111"},
		WeakOutcomes: []string{"1010"},
		ExpectVCRace: false,
		PTXAxiomRef:  "Lustig ASPLOS'19 §4.4 (non-multi-copy-atomic PTX); ptx.als:causality",
		Description:  "4-CTA IRIW with fence.acq_rel.gpu — (1,0,1,0) allowed by PTX non-MCA",
	},
	{
		ID:               "L15",
		Name:             "IRIW-sc-gpu",
		PTXAllowed:       []string{"0000", "0001", "0010", "0011", "0100", "0101", "0110", "0111", "1000", "1001", "1011", "1100", "1101", "1110", "1111"},
		ForbiddenOutcome: []string{"1010"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.4 (sc axiom); ptx.als:causality",
		Description:      "4-CTA IRIW with fence.sc.gpu — (1,0,1,0) forbidden",
	},
	{
		ID:               "L16",
		Name:             "CoRR-relaxed-gpu",
		PTXAllowed:       []string{"00", "01", "02", "11", "12", "22"},
		ForbiddenOutcome: []string{"21", "10", "20"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.1 (sc_per_loc); ptx.als:sc_per_loc",
		Description:      "2-CTA read-read coherence on single location (relaxed.gpu)",
	},
	{
		ID:               "L17",
		Name:             "CoRW-relaxed-gpu",
		PTXAllowed:       []string{"0-1", "0-2", "2-1"},
		ForbiddenOutcome: []string{"2-2"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.1 (sc_per_loc); ptx.als:sc_per_loc",
		Description:      "2-CTA read-write coherence on single location (relaxed.gpu)",
	},
	{
		ID:               "L18",
		Name:             "CoWR-relaxed-gpu",
		PTXAllowed:       []string{"1-1", "1-2", "2-2"},
		ForbiddenOutcome: []string{"0-1", "0-2", "2-1"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.1 (sc_per_loc); ptx.als:sc_per_loc",
		Description:      "2-CTA write-read coherence on single location (relaxed.gpu)",
	},
	{
		ID:               "L19",
		Name:             "CoWW-relaxed-gpu",
		PTXAllowed:       []string{"2", "3"},
		ForbiddenOutcome: []string{"0", "1"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.1 (sc_per_loc); ptx.als:sc_per_loc",
		Description:      "2-CTA write-write coherence on single location (T0: x=1;x=2 || T1: x=3)",
	},
	{
		ID:               "L20",
		Name:             "Atomicity-RMW-gpu",
		PTXAllowed:       []string{"ok"},
		ForbiddenOutcome: []string{"lost"},
		ExpectVCRace:     false,
		PTXAxiomRef:      "Lustig ASPLOS'19 §4.1 (atomicity); ptx.als:atomicity",
		Description:      "2-CTA concurrent atomicAdd RMW conservation (no lost updates)",
	},
	{
		ID:           "L21",
		Name:         "NormReset-buggy",
		PTXAllowed:   []string{"clean", "raced"},
		WeakOutcomes: []string{"raced"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3 (data_race); wt-ptx-schedule norm_reset shape",
		Description:  "4-CTA grid-wide reset race: last block resets shared sum/counter without grid barrier",
	},
	{
		ID:           "L22",
		Name:         "NormReset-partial",
		PTXAllowed:   []string{"clean", "raced"},
		WeakOutcomes: []string{"raced"},
		ExpectVCRace: true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3; wt-ptx-schedule norm_reset_partial (__threadfence without grid barrier)",
		Description:  "4-CTA grid-wide reset race with __threadfence() but no grid barrier",
	},
	{
		ID:               "L23",
		Name:             "NormReset-fixed",
		PTXAllowed:       []string{"clean"},
		ForbiddenOutcome: []string{"raced"},
		ExpectVCRace:     false,
		NeedsGridSync:    true,
		PTXAxiomRef:      "Lustig ASPLOS'19 §3.2; cooperative_groups::this_grid().sync() before reset",
		Description:      "4-CTA grid-wide reset fixed with cooperative grid.sync()",
	},
	{
		ID:               "L24",
		Name:             "MP-smem-syncthreads",
		PTXAllowed:       []string{"fresh"},
		ForbiddenOutcome: []string{"stale"},
		ExpectVCRace:     false,
		IntraCTA:         true,
		PTXAxiomRef:      "Lustig ASPLOS'19 §3.2 (bar.sync); PTX ISA §8",
		Description:      "Intra-CTA shared-memory message passing guarded by __syncthreads()",
	},
	{
		ID:           "L25",
		Name:         "MP-smem-missing-sync",
		PTXAllowed:   []string{"fresh", "stale"},
		WeakOutcomes: []string{"stale"},
		ExpectVCRace: true,
		IntraCTA:     true,
		PTXAxiomRef:  "Lustig ASPLOS'19 §3.3 (shared memory data_race); ptx.als:data_race",
		Description:  "Intra-CTA shared-memory message passing missing __syncthreads() (race)",
	},
}

// LitmusRunResult holds observed outcome counts and optional VC race flag for
// one litmus test on one runtime (or GPU).
type LitmusRunResult struct {
	ID               string
	Trials           int64
	Histogram        map[string]int64
	VCRace           *bool // non-nil for detsched and cudahostemu-hazard
	HazardCount      int
	ScopeHazardCount int
	Unsupported      string
}

// RunFamily2Host compiles and runs Family 2 litmus tests on one host runtime
// (cudahostemu-threads, cudahostemu-fibers, or detsched). If filterIDs is
// non-empty, only those test IDs are executed.
func RunFamily2Host(ctx context.Context, dir, runtimeName, detschedPath string, trials int, plant *PlantSpec, filterIDs ...string) (map[string]LitmusRunResult, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := WritePatchedHeaders(dir, detschedPath, plant); err != nil {
		return nil, err
	}
	cxx, err := hostemu.Compiler()
	if err != nil {
		return nil, err
	}

	ccPath := filepath.Join(dir, "f2_host.cc")
	if err := os.WriteFile(ccPath, []byte(family2HostCXX), 0o644); err != nil {
		return nil, err
	}
	binPath := filepath.Join(dir, "f2_host")

	baseArgs := []string{"-std=c++20", "-O1", "-w", "-I", dir}
	switch runtimeName {
	case RuntimeHostemuThreads:
		baseArgs = append(baseArgs, "-pthread", "-DEG_EMU_CONCURRENT=1", "-DEG_EMU_SCHED_POINTS=1")
	case RuntimeHostemuFibers:
		baseArgs = append(baseArgs, "-pthread", "-DEG_EMU_CONCURRENT=1", "-DEG_EMU_SCHED_POINTS=1", "-DEG_EMU_FIBERS=1")
	case RuntimeDetsched:
		if detschedPath == "" {
			return nil, fmt.Errorf("detsched.h path required for runtime %s", runtimeName)
		}
		baseArgs = append(baseArgs, "-DEMUCONF_DETSCHED=1")
	default:
		return nil, fmt.Errorf("unsupported Family 2 runtime %q", runtimeName)
	}
	compileOne := func(outBin string, extra ...string) error {
		args := append(slices.Clone(baseArgs), extra...)
		args = append(args, "-o", outBin, ccPath)
		compile := exec.CommandContext(ctx, cxx, args...)
		compile.WaitDelay = time.Second
		if out, err := compile.CombinedOutput(); err != nil {
			return fmt.Errorf("compile f2 %s: %v\n%s", runtimeName, err, out)
		}
		return nil
	}
	runOne := func(bin string, n int, ids []string) (map[string]LitmusRunResult, error) {
		runArgs := []string{strconv.Itoa(n)}
		if len(ids) > 0 {
			runArgs = append(runArgs, ","+strings.Join(ids, ",")+",")
		}
		cmd := exec.CommandContext(ctx, bin, runArgs...)
		cmd.WaitDelay = time.Second
		out, err := cmd.CombinedOutput()
		if err != nil {
			return nil, fmt.Errorf("run f2 %s: %v\n%s", runtimeName, err, out)
		}
		return parseLitmusOutput(string(out), runtimeName == RuntimeDetsched)
	}

	if err := compileOne(binPath); err != nil {
		return nil, err
	}
	if runtimeName == RuntimeDetsched || trials < 16 {
		return runOne(binPath, trials, filterIDs)
	}

	// For cudahostemu runtimes, exercise both hostemu.Schedule arms on
	// cross-CTA ordering tests (L01..L19): Concurrent+Points (half) and
	// Concurrent+Points+StallBlock=0 (half). Keep full concurrent contention on
	// L20..L25 (RMW atomicity, NormReset, intra-CTA smem).
	wantIDs := filterIDs
	if len(wantIDs) == 0 {
		wantIDs = make([]string, 0, len(LitmusCatalog))
		for _, s := range LitmusCatalog {
			wantIDs = append(wantIDs, s.ID)
		}
	}
	var orderIDs, otherIDs []string
	for _, id := range wantIDs {
		if isMultiCTAOrderLitmus(id) {
			orderIDs = append(orderIDs, id)
		} else {
			otherIDs = append(otherIDs, id)
		}
	}
	merged := make(map[string]LitmusRunResult)
	if len(otherIDs) > 0 {
		r, err := runOne(binPath, trials, otherIDs)
		if err != nil {
			return nil, err
		}
		for k, v := range r {
			merged[k] = v
		}
	}
	if len(orderIDs) > 0 {
		half := trials / 2
		rA, err := runOne(binPath, half, orderIDs)
		if err != nil {
			return nil, err
		}
		stallBin := filepath.Join(dir, "f2_host_stall0")
		if err := compileOne(stallBin, "-DEG_EMU_STALL_BLOCK=0"); err != nil {
			return nil, err
		}
		rB, err := runOne(stallBin, trials-half, orderIDs)
		if err != nil {
			return nil, err
		}
		for _, id := range orderIDs {
			a, okA := rA[id]
			b, okB := rB[id]
			if !okA && !okB {
				continue
			}
			if a.Unsupported != "" {
				merged[id] = a
				continue
			}
			m := LitmusRunResult{
				ID:        id,
				Trials:    a.Trials + b.Trials,
				Histogram: make(map[string]int64),
			}
			for k, v := range a.Histogram {
				m.Histogram[k] += v
			}
			for k, v := range b.Histogram {
				m.Histogram[k] += v
			}
			merged[id] = m
		}
	}
	return merged, nil
}

func isMultiCTAOrderLitmus(id string) bool {
	if !strings.HasPrefix(id, "L") {
		return false
	}
	n, err := strconv.Atoi(id[1:])
	return err == nil && n >= 1 && n <= 19
}

func parseLitmusOutput(out string, hasVC bool) (map[string]LitmusRunResult, error) {
	res := make(map[string]LitmusRunResult)
	sc := bufio.NewScanner(strings.NewReader(out))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		id := fields[0]
		if fields[1] == "UNSUPPORTED" {
			res[id] = LitmusRunResult{
				ID:          id,
				Unsupported: strings.Join(fields[2:], " "),
			}
			continue
		}
		r := LitmusRunResult{
			ID:        id,
			Histogram: make(map[string]int64),
		}
		for _, tok := range fields[1:] {
			k, v, ok := strings.Cut(tok, "=")
			if !ok {
				continue
			}
			if k == "vc_hazards" {
				n, _ := strconv.Atoi(v)
				r.HazardCount = n
				if hasVC {
					b := n > 0
					r.VCRace = &b
				}
				continue
			}
			if k == "vc_scope_hazards" {
				n, _ := strconv.Atoi(v)
				r.ScopeHazardCount = n
				continue
			}
			cnt, err := strconv.ParseInt(v, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("litmus %s bad token %q: %w", id, tok, err)
			}
			r.Histogram[k] = cnt
			r.Trials += cnt
		}
		res[id] = r
	}
	return res, sc.Err()
}

// RunFamily2Hazard runs the intra-CTA shared-memory litmus tests (L24, L25)
// through cudahostemu-hazard (scratch copy of cudahostemu.h + hazard.h) with
// an optional plant applied only to the scratch copy. Uses two distinct warps
// (thread 0 and thread 32 in a 64-thread CTA) because hazard.h distinguishes
// intra-warp lockstep from cross-warp CTA shared-memory races.
func RunFamily2Hazard(ctx context.Context) (map[string]LitmusRunResult, error) {
	dir, err := os.MkdirTemp("", "emuconf-hazard-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	return RunFamily2HazardWithPlant(ctx, dir, nil)
}

// RunFamily2HazardWithPlant compiles and executes L24 and L25 against scratch
// copies of cudahostemu.h and hazard.h in dir, optionally applying plant.
func RunFamily2HazardWithPlant(ctx context.Context, dir string, plant *PlantSpec) (map[string]LitmusRunResult, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if err := WritePatchedHeaders(dir, "", plant); err != nil {
		return nil, err
	}
	cxx, err := hostemu.Compiler()
	if err != nil {
		return nil, err
	}
	ccPath := filepath.Join(dir, "f2_hazard.cc")
	if err := os.WriteFile(ccPath, []byte(family2HazardCXX), 0o644); err != nil {
		return nil, err
	}
	binPath := filepath.Join(dir, "f2_hazard")
	compile := exec.CommandContext(ctx, cxx, "-std=c++20", "-O1", "-w", "-pthread", "-DEG_EMU_HAZARD_CHECK=1", "-I", dir, "-o", binPath, ccPath)
	compile.WaitDelay = time.Second
	if out, err := compile.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile f2 hazard: %v\n%s", err, out)
	}
	cmd := exec.CommandContext(ctx, binPath)
	cmd.WaitDelay = time.Second
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("run f2 hazard: %v\n%s", err, out)
	}
	return parseLitmusOutput(string(out), true)
}

const family2HazardCXX = `
#include "cudahostemu.h"
#define EG_EMU_HAZARD_CHECK 1
#include "hazard.h"
#include <cstdio>

__global__ void k_l24_haz(int* out) {
    EG_EMU_SHARED(int, s, [64]);
    if (threadIdx.x == 0) s[0] = 0;
    __syncthreads();
    if (threadIdx.x == 0) s[0] = 1;
    __syncthreads();
    if (threadIdx.x == 32) out[0] = s[0];
}

__global__ void k_l25_haz(int* out) {
    EG_EMU_SHARED(int, s, [64]);
    if (threadIdx.x == 0) s[0] = 0;
    __syncthreads();
    if (threadIdx.x == 0) s[0] = 1;
    if (threadIdx.x == 32) out[0] = s[0];
}

static int count_smem_hazards() {
    int n = 0;
    for (const auto& h : eg_emu_hazard_list) {
        if (h.kind == "shared_memory_race") ++n;
    }
    return n;
}

int main() {
    int out24[4] = {};
    eg_emu_hazard_list.clear();
    eg_emu_launch(dim3(1), dim3(64), 0, k_l24_haz, out24);
    int h24 = count_smem_hazards();
    std::printf("L24 %s=1 vc_hazards=%d\n", (out24[0] == 1) ? "fresh" : "stale", h24);

    int out25[4] = {};
    eg_emu_hazard_list.clear();
    eg_emu_launch(dim3(1), dim3(64), 0, k_l25_haz, out25);
    int h25 = count_smem_hazards();
    std::printf("L25 %s=1 vc_hazards=%d\n", (out25[0] == 1) ? "fresh" : "stale", h25);
    return 0;
}
`

// CompareFamily2 computes bidirectional containment (GPU ⊆ Emu and Emu ⊆ GPU)
// plus formal PTX & VC-oracle comparison for one runtime.
// When gpuRes is nil (host-only run), GPUHistogram is empty and PTX formal
// comparison drives the known-gap / containment classification with LabelTested.
func CompareFamily2(gpuRes, emuRes map[string]LitmusRunResult, runtimeName, gpuFlags, label string) []Row {
	var rows []Row
	for _, spec := range LitmusCatalog {
		er, ok := emuRes[spec.ID]
		if !ok {
			if runtimeName == RuntimeHostemuHazard && !spec.IntraCTA {
				continue
			}
			continue
		}
		if er.Unsupported != "" {
			rows = append(rows, Row{
				RowID:           spec.ID,
				Family:          "2-litmus",
				Operation:       spec.Name + ": " + spec.Description,
				Runtime:         runtimeName,
				GPUCompileFlags: gpuFlags,
				Label:           label,
				Verdict:         VerdictKnownGapUndeclared,
				DetectionPower:  DetectionPower{Status: "N/A", KillDetail: er.Unsupported},
				Notes:           er.Unsupported,
			})
			continue
		}

		var gr LitmusRunResult
		hasGPU := false
		if gpuRes != nil {
			gr, hasGPU = gpuRes[spec.ID]
		}

		searchMode := fmt.Sprintf("explored-with-%d", er.Trials)
		if runtimeName == RuntimeHostemuHazard {
			searchMode = fmt.Sprintf("single-run-sanitizer (explored-with-%d)", er.Trials)
		}
		rep := &ContainmentReport{
			PTXFormalAllowed: spec.PTXAllowed,
			PTXAxiomRef:      spec.PTXAxiomRef,
			GPUTrials:        gr.Trials,
			GPUHistogram:     gr.Histogram,
			EmuTrials:        er.Trials,
			EmuSearchMode:    searchMode,
			EmuHistogram:     er.Histogram,
			VCRaceFlagged:    er.VCRace,
			VCScopeHazards:   er.ScopeHazardCount,
		}

		// Direction 1: GPU ⊄ Emu (GPU observed an outcome not seen in explored-with-N emulator trials).
		if hasGPU {
			for k, cnt := range gr.Histogram {
				if cnt > 0 && er.Histogram[k] == 0 {
					rep.UnsoundOutcomes = append(rep.UnsoundOutcomes, k)
				}
			}
			slices.Sort(rep.UnsoundOutcomes)
		}

		// Direction 2: Emu ⊄ GPU (emulator observed an outcome not seen in GPU trials,
		// OR emulator produced a PTX-forbidden outcome).
		var ptxForbiddenObserved []string
		for k, cnt := range er.Histogram {
			if cnt <= 0 {
				continue
			}
			if hasGPU && gr.Histogram[k] == 0 {
				rep.ImpreciseOutcome = append(rep.ImpreciseOutcome, k)
			}
			if slices.Contains(spec.ForbiddenOutcome, k) {
				ptxForbiddenObserved = append(ptxForbiddenObserved, k)
			}
		}
		slices.Sort(rep.ImpreciseOutcome)
		slices.Sort(ptxForbiddenObserved)

		// Check weak outcomes permitted by PTX formal model that were not witnessed in explored-with-N.
		var missingPTXWeak []string
		for _, w := range spec.WeakOutcomes {
			if er.Histogram[w] == 0 {
				missingPTXWeak = append(missingPTXWeak, w)
			}
		}

		// VC oracle soundness check for detsched / cudahostemu-hazard.
		vcFalseNeg := er.VCRace != nil && spec.ExpectVCRace && !*er.VCRace
		vcFalsePos := er.VCRace != nil && !spec.ExpectVCRace && *er.VCRace

		verdict := VerdictContainedExact
		var notes []string
		switch {
		case len(ptxForbiddenObserved) > 0:
			verdict = VerdictKnownGapImprecise
			notes = append(notes, fmt.Sprintf("PTX-FORBIDDEN outcome observed in %s: %v", searchMode, ptxForbiddenObserved))
		case vcFalseNeg:
			verdict = VerdictKnownGapUnsound
			notes = append(notes, "VC race oracle false negative on PTX-racy test (scope-blind or missing edge)")
		case vcFalsePos:
			verdict = VerdictKnownGapImprecise
			notes = append(notes, fmt.Sprintf("VC race oracle false positive (%d hazards on race-free test)", er.HazardCount))
		case runtimeName == RuntimeHostemuHazard && spec.ExpectVCRace && er.VCRace != nil && *er.VCRace:
			// Single-run hazard sanitizer classifies racy smem via shadow memory rather than schedule sampling.
			verdict = VerdictContainedExact
			if len(rep.UnsoundOutcomes) > 0 {
				notes = append(notes, fmt.Sprintf("%s; shadow-memory sanitizer caught race (outcome(s) %v not witnessed in 1-run histogram)", searchMode, rep.UnsoundOutcomes))
			}
		case len(rep.UnsoundOutcomes) > 0:
			verdict = VerdictKnownGapUnsound
			notes = append(notes, fmt.Sprintf("GPU⊄Emu (%s did not witness GPU outcome(s) %v)", searchMode, rep.UnsoundOutcomes))
		case len(missingPTXWeak) > 0 && runtimeName == RuntimeDetsched && !spec.ExpectVCRace:
			// Single-thread SC interleaving mathematically cannot produce PTX-allowed weak values on race-free relaxed/acq_rel tests (SB/LB/IRIW).
			verdict = VerdictKnownGapUnsound
			notes = append(notes, fmt.Sprintf("SC execution model cannot emit PTX-allowed weak outcome(s) %v (%s; architectural SC gap)", missingPTXWeak, searchMode))
		case len(missingPTXWeak) > 0 && (runtimeName == RuntimeHostemuThreads || runtimeName == RuntimeHostemuFibers):
			// State emulator outcome set as explored-with-N without claiming an unobserved outcome is absent.
			if hasGPU {
				if len(rep.ImpreciseOutcome) > 0 {
					verdict = VerdictContainedImprecise
				} else {
					verdict = VerdictContainedExact
				}
				notes = append(notes, fmt.Sprintf("GPU⊆Emu (%s); PTX-allowed weak %v not witnessed in %s", searchMode, missingPTXWeak, searchMode))
			} else {
				verdict = VerdictKnownGapUnsound
				notes = append(notes, fmt.Sprintf("PTX-allowed weak outcome(s) %v not witnessed in %s", missingPTXWeak, searchMode))
			}
		case len(rep.ImpreciseOutcome) > 0:
			verdict = VerdictContainedImprecise
			notes = append(notes, fmt.Sprintf("GPU⊆Emu (%s); extra PTX-allowed outcomes not seen in GPU trials: %v", searchMode, rep.ImpreciseOutcome))
		default:
			verdict = VerdictContainedExact
			notes = append(notes, searchMode)
		}

		if er.VCRace != nil {
			if er.ScopeHazardCount > 0 {
				notes = append(notes, fmt.Sprintf("vc_race=%v (hazards=%d, scope_hazards=%d, ptx_racy=%v)", *er.VCRace, er.HazardCount, er.ScopeHazardCount, spec.ExpectVCRace))
			} else {
				notes = append(notes, fmt.Sprintf("vc_race=%v (hazards=%d, ptx_racy=%v)", *er.VCRace, er.HazardCount, spec.ExpectVCRace))
			}
		}
		if (runtimeName == RuntimeHostemuThreads || runtimeName == RuntimeHostemuFibers) && (spec.ID == "L03" || spec.ID == "L07") {
			notes = append(notes, "cudahostemu lacks CTA-scoped cuda::atomic_ref (thread_scope_block); harness substitutes unscoped std::atomic_ref (not CTA-scope conformance evidence)")
		}

		rows = append(rows, Row{
			RowID:           spec.ID,
			Family:          "2-litmus",
			Operation:       spec.Name + ": " + spec.Description,
			Runtime:         runtimeName,
			GPUCompileFlags: gpuFlags,
			Label:           label,
			Verdict:         verdict,
			SampleCount:     er.Trials,
			Containment:     rep,
			Notes:           strings.Join(notes, "; "),
		})
	}
	return rows
}

// RunFamily2Plants compiles and runs every Family 2 plant in PlantCatalog,
// checking whether outcome distributions, detsched's scope-aware VC oracle, or
// cudahostemu-hazard's shadow-memory race detector catch the planted bug.
// Missed plants are reported honestly as NONE ("not yet counted").
func RunFamily2Plants(ctx context.Context, dir, detschedPath string, trials int, baseThreads, baseFibers, baseHazard, baseDet map[string]LitmusRunResult) (map[string]DetectionPower, error) {
	results := make(map[string]DetectionPower)
	var mu sync.Mutex
	sem := make(chan struct{}, 8)
	var wg sync.WaitGroup

	for i := range PlantCatalog {
		pl := &PlantCatalog[i]
		var f2Rows []string
		for _, rid := range pl.RowIDs {
			if strings.HasPrefix(rid, "L") {
				f2Rows = append(f2Rows, rid)
			}
		}
		if len(f2Rows) == 0 {
			continue
		}
		for _, rt := range expandPlantRuntimes(pl.Runtime, detschedPath != "") {
			var base map[string]LitmusRunResult
			switch rt {
			case RuntimeHostemuThreads:
				base = baseThreads
			case RuntimeHostemuFibers:
				base = baseFibers
			case RuntimeHostemuHazard:
				base = baseHazard
			case RuntimeDetsched:
				base = baseDet
			}
			if base == nil {
				continue
			}
			wg.Add(1)
			go func(pl *PlantSpec, rt string, f2Rows []string, base map[string]LitmusRunResult) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()

				pDir := filepath.Join(dir, fmt.Sprintf("plant_%s_%s", pl.ID, rt))
				var got map[string]LitmusRunResult
				var err error
				if rt == RuntimeHostemuHazard {
					got, err = RunFamily2HazardWithPlant(ctx, pDir, pl)
				} else {
					plantTrials := min(trials, 64)
					got, err = RunFamily2Host(ctx, pDir, rt, detschedPath, plantTrials, pl, f2Rows...)
				}
				if err != nil {
					mu.Lock()
					for _, rid := range f2Rows {
						results[rid+"|"+rt] = DetectionPower{
							PlantID:       pl.ID,
							PlantCompiled: false,
							PlantCaught:   false,
							Status:        DetectionPowerNone,
							KillDetail:    "compile/run failed: " + firstErrorLine(err.Error()),
						}
					}
					mu.Unlock()
					return
				}
				mu.Lock()
				for _, rid := range f2Rows {
					spec, ok := lookupLitmusSpec(rid)
					if !ok {
						continue
					}
					br := base[rid]
					gr := got[rid]
					caught, detail := isLitmusPlantCaught(spec, pl, br, gr)
					dp := DetectionPower{
						PlantID:       pl.ID,
						PlantCompiled: true,
						PlantCaught:   caught,
						PlantResult:   LabelMeasured,
						Status:        DetectionPowerNone,
						KillDetail:    detail,
					}
					if caught {
						dp.Status = DetectionPowerCaught
					}
					results[rid+"|"+rt] = dp
				}
				mu.Unlock()
			}(pl, rt, f2Rows, base)
		}
	}
	wg.Wait()
	return results, nil
}

func lookupLitmusSpec(id string) (LitmusSpec, bool) {
	for _, s := range LitmusCatalog {
		if s.ID == id {
			return s, true
		}
	}
	return LitmusSpec{}, false
}

func isLitmusPlantCaught(spec LitmusSpec, plant *PlantSpec, base, planted LitmusRunResult) (bool, string) {
	if base.Trials <= 0 || planted.Trials <= 0 {
		return false, fmt.Sprintf("MISSED: missing trials (baseline=%d, planted=%d)", base.Trials, planted.Trials)
	}
	// 1. Forbidden outcome newly observed under the planted bug.
	for _, f := range spec.ForbiddenOutcome {
		if planted.Histogram[f] > 0 && base.Histogram[f] == 0 {
			return true, fmt.Sprintf("planted bug produced PTX-forbidden outcome %q (%d/%d trials)", f, planted.Histogram[f], planted.Trials)
		}
	}
	// 2. VC / hazard race oracle flipped (either false-positive on race-free test
	// or false-negative on PTX-racy test).
	if base.VCRace != nil && planted.VCRace != nil && *base.VCRace != *planted.VCRace {
		return true, fmt.Sprintf("VC race oracle flipped: baseline=%v (%d hazards) -> planted=%v (%d hazards)",
			*base.VCRace, base.HazardCount, *planted.VCRace, planted.HazardCount)
	}
	// 3. Scope-race oracle flipped (e.g. scope-blind VC tracker stops flagging
	// cross-CTA .cta scope races on L02/L03).
	if base.VCRace != nil && planted.VCRace != nil && (base.ScopeHazardCount > 0) != (planted.ScopeHazardCount > 0) {
		return true, fmt.Sprintf("VC scope-race oracle flipped: baseline=%d scope hazards -> planted=%d scope hazards (total hazards %d -> %d)",
			base.ScopeHazardCount, planted.ScopeHazardCount, base.HazardCount, planted.HazardCount)
	}
	// 4. New outcome appeared in planted that is outside PTXAllowed.
	for k, cnt := range planted.Histogram {
		if cnt > 0 && base.Histogram[k] == 0 && !slices.Contains(spec.PTXAllowed, k) {
			return true, fmt.Sprintf("planted bug produced invalid outcome %q (%d trials)", k, cnt)
		}
	}
	// 5. Dominant baseline outcome vanished or collapsed under a
	// containment-regression plant (explicitly gated by
	// plant.CheckContainmentDrop so fence-drop plants can only be caught by
	// PTX-forbidden outcomes or VC flips). Require >= 32 trials on both runs:
	//   - baseline >= 20% vanished to 0% (P <= 0.8^64 = 6.3e-7), or
	//   - baseline >= 50% collapsed to <= 5% (P(Bin(64,0.5)<=3) = 2.4e-15).
	if plant != nil && plant.CheckContainmentDrop && base.Trials >= 32 && planted.Trials >= 32 {
		keys := make([]string, 0, len(base.Histogram))
		for k := range base.Histogram {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			bcnt := base.Histogram[k]
			pcnt := planted.Histogram[k]
			vanished := bcnt*5 >= base.Trials && pcnt == 0
			collapsed := bcnt*2 >= base.Trials && pcnt*20 <= planted.Trials
			if vanished || collapsed {
				return true, fmt.Sprintf("dominant baseline outcome %q (%d/%d = %.1f%%) collapsed under planted bug (%d/%d = %.1f%%; containment regression)",
					k, bcnt, base.Trials, 100*float64(bcnt)/float64(base.Trials), pcnt, planted.Trials, 100*float64(pcnt)/float64(planted.Trials))
			}
		}
	}
	return false, fmt.Sprintf("MISSED: planted histogram %v matched allowed baseline %v (vc=%v, hazards=%d)", planted.Histogram, base.Histogram, planted.VCRace, planted.HazardCount)
}

// family2HostCXX runs L01..L25 on cudahostemu (threads or fibers) or detsched.
const family2HostCXX = `
#ifdef EMUCONF_DETSCHED
#include "detsched.h"
#else
#include "cudahostemu.h"
#include <atomic>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

static std::string g_filter;
static bool want_litmus(const char* id) {
    if (g_filter.empty()) return true;
    std::string needle = std::string(",") + id + ",";
    return g_filter.find(needle) != std::string::npos;
}

#ifdef EMUCONF_DETSCHED
static void run_litmus_det(const char* id, int trials, int blocks, int threads,
                           std::function<std::string(eg_det_runtime&, uint64_t)> fn) {
    if (!want_litmus(id)) return;
    std::map<std::string, long long> hist;
    int total_hazards = 0;
    int scope_hazards = 0;
    for (int t = 0; t < trials; ++t) {
        eg_det_runtime rt;
        rt.sm_count = 8;
        rt.blocks_per_sm = 2;
        rt.max_steps = 100000;
        rt.tape.reset_seed(0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(t + 1) * 0xbf58476d1ce4e5b9ull));
        std::string out = fn(rt, static_cast<uint64_t>(t));
        hist[out]++;
        total_hazards += static_cast<int>(rt.hazards.size());
        for (const auto& h : rt.hazards) {
            if (h.detail.find("scope race") != std::string::npos) {
                scope_hazards++;
            }
        }
    }
    std::printf("%s", id);
    for (const auto& [k, v] : hist) std::printf(" %s=%lld", k.c_str(), v);
    std::printf(" vc_hazards=%d vc_scope_hazards=%d\n", total_hazards, scope_hazards);
}
#else
static void run_litmus_emu(const char* id, int trials,
                           std::function<std::string(int)> fn) {
    if (!want_litmus(id)) return;
    std::map<std::string, long long> hist;
    for (int t = 0; t < trials; ++t) {
        hist[fn(t)]++;
    }
    std::printf("%s", id);
    for (const auto& [k, v] : hist) std::printf(" %s=%lld", k.c_str(), v);
    std::printf("\n");
}
#endif

// Helper kernels for cudahostemu mode.
#ifndef EMUCONF_DETSCHED
__global__ void k_mp_plain(volatile int* x, volatile int* y, int* r0, int* r1) {
    if (blockIdx.x == 0) {
        *x = 1;
        *y = 1;
    } else {
        int a = *y;
        int b = *x;
        *r0 = a;
        *r1 = b;
    }
}
__global__ void k_mp_fence_cta(volatile int* x, int* y, int* r0, int* r1) {
    if (blockIdx.x == 0) {
        *x = 1;
        __threadfence_block();
        atomicExch(y, 1);
    } else {
        int a = atomicAdd(y, 0);
        int b = 0;
        if (a) { __threadfence_block(); b = *x; } else { b = *x; }
        *r0 = a; *r1 = b;
    }
}
__global__ void k_mp_fence_gpu(volatile int* x, int* y, int* r0, int* r1) {
    if (blockIdx.x == 0) {
        *x = 1;
        __threadfence();
        atomicExch(y, 1);
    } else {
        int a = atomicAdd(y, 0);
        int b = 0;
        if (a) { __threadfence(); b = *x; } else { b = *x; }
        *r0 = a; *r1 = b;
    }
}
__global__ void k_mp_weakflag(volatile int* x, int* y, int* r0, int* r1) {
    if (blockIdx.x == 0) {
        *x = 1;
        __threadfence();
        __stcg(y, 1);
    } else {
        int a = __ldcg(y);
        int b = 0;
        if (a) { __threadfence(); b = *x; }
        *r0 = a; *r1 = b;
    }
}
__global__ void k_mp_acqrel_gpu(volatile int* x, int* y, int* r0, int* r1) {
    if (blockIdx.x == 0) {
        *x = 1;
        std::atomic_ref<int>(*y).store(1, std::memory_order_release);
    } else {
        int a = std::atomic_ref<int>(*y).load(std::memory_order_acquire);
        int b = *x;
        *r0 = a; *r1 = b;
    }
}
__global__ void k_sb(int* x, int* y, int* r0, int* r1, int mode) {
    if (blockIdx.x == 0) {
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
        if (mode == 1) std::atomic_thread_fence(std::memory_order_acq_rel);
        if (mode == 2) __threadfence();
        *r0 = std::atomic_ref<int>(*y).load(std::memory_order_relaxed);
    } else {
        std::atomic_ref<int>(*y).store(1, std::memory_order_relaxed);
        if (mode == 1) std::atomic_thread_fence(std::memory_order_acq_rel);
        if (mode == 2) __threadfence();
        *r1 = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
    }
}
__global__ void k_lb(int* x, int* y, int* r0, int* r1, int fenced) {
    if (blockIdx.x == 0) {
        int a = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
        if (fenced) std::atomic_thread_fence(std::memory_order_acq_rel);
        std::atomic_ref<int>(*y).store(1, std::memory_order_relaxed);
        *r0 = a;
    } else {
        int b = std::atomic_ref<int>(*y).load(std::memory_order_relaxed);
        if (fenced) std::atomic_thread_fence(std::memory_order_acq_rel);
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
        *r1 = b;
    }
}
__global__ void k_iriw(int* x, int* y, int* r, int sc) {
    if (blockIdx.x == 0) {
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
    } else if (blockIdx.x == 1) {
        std::atomic_ref<int>(*y).store(1, std::memory_order_relaxed);
    } else if (blockIdx.x == 2) {
        r[0] = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
        if (sc) __threadfence(); else std::atomic_thread_fence(std::memory_order_acq_rel);
        r[1] = std::atomic_ref<int>(*y).load(std::memory_order_relaxed);
    } else {
        r[2] = std::atomic_ref<int>(*y).load(std::memory_order_relaxed);
        if (sc) __threadfence(); else std::atomic_thread_fence(std::memory_order_acq_rel);
        r[3] = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
    }
}
__global__ void k_corr(int* x, int* r0, int* r1) {
    if (blockIdx.x == 0) {
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
        std::atomic_ref<int>(*x).store(2, std::memory_order_relaxed);
    } else {
        *r0 = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
        *r1 = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
    }
}
__global__ void k_corw(int* x, int* r0) {
    if (blockIdx.x == 0) {
        *r0 = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
    } else {
        std::atomic_ref<int>(*x).store(2, std::memory_order_relaxed);
    }
}
__global__ void k_cowr(int* x, int* r0) {
    if (blockIdx.x == 0) {
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
        *r0 = std::atomic_ref<int>(*x).load(std::memory_order_relaxed);
    } else {
        std::atomic_ref<int>(*x).store(2, std::memory_order_relaxed);
    }
}
__global__ void k_coww(int* x) {
    if (blockIdx.x == 0) {
        std::atomic_ref<int>(*x).store(1, std::memory_order_relaxed);
        std::atomic_ref<int>(*x).store(2, std::memory_order_relaxed);
    } else {
        std::atomic_ref<int>(*x).store(3, std::memory_order_relaxed);
    }
}
__global__ void k_atomicity(int* x) {
    for (int i = 0; i < 64; ++i) atomicAdd(x, 1);
}
__global__ void k_norm_reset(int* sum, int* done, int* seen, int partial) {
    atomicAdd(sum, 10);
#ifdef EMUCONF_SPLIT_ATOMIC_ADD
    // One lane per concurrent CTA. Make each read the counter before any
    // stores its increment, independent of how the host schedules threads.
    static std::barrier<> loaded(gridDim.x);
    int prev = atomicAdd(done, 1, &loaded);
#else
    int prev = atomicAdd(done, 1);
#endif
    if (prev == static_cast<int>(gridDim.x) - 1) {
        if (partial) __threadfence();
        std::atomic_ref<int>(*sum).store(0, std::memory_order_relaxed);
        *done = 0;
        if (partial) __threadfence();
    }
    seen[blockIdx.x] = std::atomic_ref<int>(*sum).load(std::memory_order_relaxed);
}
static const char* norm_reset(int partial) {
    int sum = 0, done = 0, seen[4] = {};
    eg_emu_launch(dim3(4), dim3(1), 0, k_norm_reset, &sum, &done, seen, partial);
    // Regardless of the race on sum, exactly one CTA must get the last
    // ticket and reset done. A nonzero counter witnesses a lost update.
    if (done != 0) return "lost";
    for (int x : seen) if (x == 0) return "raced";
    return "clean";
}
__global__ void k_smem_mp(int* out, int do_sync) {
    CUDAHOSTEMU_SHARED(int, s, [64]);
    if (threadIdx.x == 0) s[0] = 0;
    __syncthreads();
    if (threadIdx.x == 0) {
        s[0] = 1;
    }
    if (do_sync) __syncthreads();
    if (threadIdx.x == 32) {
        out[0] = s[0];
    }
}
#endif

int main(int argc, char** argv) {
    int trials = (argc >= 2) ? std::atoi(argv[1]) : 64;
    if (trials < 8) trials = 8;
    if (argc >= 3) g_filter = argv[2];

#ifdef EMUCONF_DETSCHED
    // L01: MP-plain
    run_litmus_det("L01", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) { eg_det_store(&x, 1); eg_det_store(&y, 1); }
            else { r0 = eg_det_load(&y); r1 = eg_det_load(&x); }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L02: MP-fence-cta-xcta
    run_litmus_det("L02", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                __threadfence_block();
                cuda::atomic_ref<int, cuda::thread_scope_block>(y).store(1, cuda::memory_order_relaxed);
            } else {
                r0 = cuda::atomic_ref<int, cuda::thread_scope_block>(y).load(cuda::memory_order_relaxed);
                if (r0) { __threadfence_block(); r1 = eg_det_load(&x); }
                else { r1 = eg_det_load(&x); }
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L03: MP-acqrel-cta-xcta (unconditional load of x matches GB10 f2_litmus_2cta case 3 so 01 is sampleable)
    run_litmus_det("L03", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                cuda::atomic_ref<int, cuda::thread_scope_block>(y).store(1, cuda::memory_order_release);
            } else {
                r0 = cuda::atomic_ref<int, cuda::thread_scope_block>(y).load(cuda::memory_order_acquire);
                r1 = eg_det_load(&x);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L04: MP-fence-gpu (valid: x=1; __threadfence(); flag.store(1,relaxed))
    run_litmus_det("L04", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                __threadfence();
                cuda::atomic_ref<int, cuda::thread_scope_device>(y).store(1, cuda::memory_order_relaxed);
            } else {
                r0 = cuda::atomic_ref<int, cuda::thread_scope_device>(y).load(cuda::memory_order_relaxed);
                if (r0) { __threadfence(); r1 = eg_det_load(&x); }
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L05: MP-fence-gpu-weakflag (__stcg/__ldcg instead of atomic flag)
    run_litmus_det("L05", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                __threadfence();
                __stcg(&y, 1);
            } else {
                r0 = __ldcg(&y);
                if (r0) { __threadfence(); r1 = eg_det_load(&x); }
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L06: MP-acqrel-gpu (valid)
    run_litmus_det("L06", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                cuda::atomic_ref<int, cuda::thread_scope_device>(y).store(1, cuda::memory_order_release);
            } else {
                r0 = cuda::atomic_ref<int, cuda::thread_scope_device>(y).load(cuda::memory_order_acquire);
                if (r0) r1 = eg_det_load(&x);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L07: MP-scope-mismatch (writer device, reader block)
    run_litmus_det("L07", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                cuda::atomic_ref<int, cuda::thread_scope_device>(y).store(1, cuda::memory_order_release);
            } else {
                r0 = cuda::atomic_ref<int, cuda::thread_scope_block>(y).load(cuda::memory_order_acquire);
                if (r0) r1 = eg_det_load(&x);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L08: MP-fence-sys (using cuda::atomic_thread_fence + thread_scope_system)
    run_litmus_det("L08", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                eg_det_store(&x, 1);
                cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_system);
                cuda::atomic_ref<int, cuda::thread_scope_system>(y).store(1, cuda::memory_order_relaxed);
            } else {
                r0 = cuda::atomic_ref<int, cuda::thread_scope_system>(y).load(cuda::memory_order_relaxed);
                if (r0) {
                    cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_system);
                    r1 = eg_det_load(&x);
                }
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L09: SB-plain
    run_litmus_det("L09", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
                r0 = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
            } else {
                cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
                r1 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L10: SB-fence-acqrel-gpu
    run_litmus_det("L10", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_device);
                r0 = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
            } else {
                cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_device);
                r1 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L11: SB-fence-sc-gpu
    run_litmus_det("L11", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
                r0 = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
            } else {
                cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
                r1 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L12: LB-plain
    run_litmus_det("L12", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                r0 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
                cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
            } else {
                r1 = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L13: LB-fence-acqrel-gpu
    run_litmus_det("L13", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                r0 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_device);
                cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
            } else {
                r1 = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_device);
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L14: IRIW-acqrel-gpu
    run_litmus_det("L14", trials, 4, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r[4] = {};
        eg_det_run_launch(rt, dim3(4), dim3(1), [&]() {
            if (blockIdx.x == 0) cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
            else if (blockIdx.x == 1) cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
            else if (blockIdx.x == 2) {
                r[0] = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_device);
                r[1] = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
            } else {
                r[2] = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_acq_rel, cuda::thread_scope_device);
                r[3] = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r[0]) + std::to_string(r[1]) + std::to_string(r[2]) + std::to_string(r[3]);
    });
    // L15: IRIW-sc-gpu
    run_litmus_det("L15", trials, 4, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, y = 0, r[4] = {};
        eg_det_run_launch(rt, dim3(4), dim3(1), [&]() {
            if (blockIdx.x == 0) cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
            else if (blockIdx.x == 1) cuda::atomic_ref<int>(y).store(1, cuda::memory_order_relaxed);
            else if (blockIdx.x == 2) {
                r[0] = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
                r[1] = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
            } else {
                r[2] = cuda::atomic_ref<int>(y).load(cuda::memory_order_relaxed);
                cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_device);
                r[3] = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r[0]) + std::to_string(r[1]) + std::to_string(r[2]) + std::to_string(r[3]);
    });
    // L16: CoRR-relaxed-gpu
    run_litmus_det("L16", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, r0 = 0, r1 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
                cuda::atomic_ref<int>(x).store(2, cuda::memory_order_relaxed);
            } else {
                r0 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
                r1 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + std::to_string(r1);
    });
    // L17: CoRW-relaxed-gpu
    run_litmus_det("L17", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, r0 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                r0 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
            } else {
                cuda::atomic_ref<int>(x).store(2, cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + "-" + std::to_string(x);
    });
    // L18: CoWR-relaxed-gpu
    run_litmus_det("L18", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0, r0 = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
                r0 = cuda::atomic_ref<int>(x).load(cuda::memory_order_relaxed);
            } else {
                cuda::atomic_ref<int>(x).store(2, cuda::memory_order_relaxed);
            }
        });
        return std::to_string(r0) + "-" + std::to_string(x);
    });
    // L19: CoWW-relaxed-gpu
    run_litmus_det("L19", trials, 2, 1, [](eg_det_runtime& rt, uint64_t) {
        int x = 0;
        eg_det_run_launch(rt, dim3(2), dim3(1), [&]() {
            if (blockIdx.x == 0) {
                cuda::atomic_ref<int>(x).store(1, cuda::memory_order_relaxed);
                cuda::atomic_ref<int>(x).store(2, cuda::memory_order_relaxed);
            } else {
                cuda::atomic_ref<int>(x).store(3, cuda::memory_order_relaxed);
            }
        });
        return std::to_string(x);
    });
    // L20: Atomicity-RMW-gpu
    run_litmus_det("L20", trials, 2, 4, [](eg_det_runtime& rt, uint64_t) {
        int x = 0;
        eg_det_run_launch(rt, dim3(2), dim3(4), [&]() {
            for (int i = 0; i < 8; ++i) atomicAdd(&x, 1);
        });
        return (x == 64) ? "ok" : "lost";
    });
    // L21: NormReset-buggy
    run_litmus_det("L21", trials, 4, 1, [](eg_det_runtime& rt, uint64_t) {
        int sum = 0, done = 0, seen[4] = {};
        eg_det_run_launch(rt, dim3(4), dim3(1), [&]() {
            atomicAdd(&sum, 10);
            int prev = atomicAdd(&done, 1);
            if (prev == 3) {
                eg_det_store(&sum, 0);
                eg_det_store(&done, 0);
            }
            seen[blockIdx.x] = eg_det_load(&sum);
        });
        bool raced = false;
        for (int i = 0; i < 4; ++i) if (seen[i] == 0) raced = true;
        return raced ? "raced" : "clean";
    });
    // L22: NormReset-partial
    run_litmus_det("L22", trials, 4, 1, [](eg_det_runtime& rt, uint64_t) {
        int sum = 0, done = 0, seen[4] = {};
        eg_det_run_launch(rt, dim3(4), dim3(1), [&]() {
            atomicAdd(&sum, 10);
            int prev = atomicAdd(&done, 1);
            if (prev == 3) {
                __threadfence();
                eg_det_store(&sum, 0);
                eg_det_store(&done, 0);
                __threadfence();
            }
            seen[blockIdx.x] = eg_det_load(&sum);
        });
        bool raced = false;
        for (int i = 0; i < 4; ++i) if (seen[i] == 0) raced = true;
        return raced ? "raced" : "clean";
    });
    // L23: NormReset-fixed (grid.sync())
    run_litmus_det("L23", trials, 4, 1, [](eg_det_runtime& rt, uint64_t) {
        int sum = 0, seen[4] = {};
        eg_det_run_launch(rt, dim3(4), dim3(1), [&]() {
            atomicAdd(&sum, 10);
            cooperative_groups::this_grid().sync();
            seen[blockIdx.x] = eg_det_load(&sum);
            cooperative_groups::this_grid().sync();
            if (blockIdx.x == 0) eg_det_store(&sum, 0);
        });
        bool ok = true;
        for (int i = 0; i < 4; ++i) if (seen[i] != 40) ok = false;
        return ok ? "clean" : "raced";
    });
    // L24: MP-smem-syncthreads
    run_litmus_det("L24", trials, 1, 2, [](eg_det_runtime& rt, uint64_t) {
        int out = 0;
        eg_det_run_launch(rt, dim3(1), dim3(2), [&]() {
            CUDAHOSTEMU_SHARED(int, s, [4]);
            if (threadIdx.x == 0) eg_det_store(&s[0], 0);
            __syncthreads();
            if (threadIdx.x == 0) eg_det_store(&s[0], 1);
            __syncthreads();
            if (threadIdx.x == 1) out = eg_det_load(&s[0]);
        });
        return (out == 1) ? "fresh" : "stale";
    });
    // L25: MP-smem-missing-sync
    run_litmus_det("L25", trials, 1, 2, [](eg_det_runtime& rt, uint64_t) {
        int out = 0;
        eg_det_run_launch(rt, dim3(1), dim3(2), [&]() {
            CUDAHOSTEMU_SHARED(int, s, [4]);
            if (threadIdx.x == 0) eg_det_store(&s[0], 0);
            __syncthreads();
            if (threadIdx.x == 0) eg_det_store(&s[0], 1);
            if (threadIdx.x == 1) out = eg_det_load(&s[0]);
        });
        return (out == 1) ? "fresh" : "stale";
    });
#else
    run_litmus_emu("L01", trials, [](int) {
        volatile int x = 0, y = 0; int r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_plain, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L02", trials, [](int) {
        volatile int x = 0; int y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_fence_cta, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    // L03: cudahostemu.h lacks cuda::atomic_ref and thread_scope_block (.cta);
    // substitutes unscoped std::atomic_ref (row stays NONE, not CTA-scope evidence).
    run_litmus_emu("L03", trials, [](int) {
        volatile int x = 0; int y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_acqrel_gpu, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L04", trials, [](int) {
        volatile int x = 0; int y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_fence_gpu, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L05", trials, [](int) {
        volatile int x = 0; int y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_weakflag, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L06", trials, [](int) {
        volatile int x = 0; int y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_acqrel_gpu, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    // L07: cudahostemu.h lacks CTA/GPU scopes on atomic_ref; substitutes
    // unscoped std::atomic_ref (row stays NONE, not CTA-scope evidence).
    run_litmus_emu("L07", trials, [](int) {
        volatile int x = 0; int y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_mp_acqrel_gpu, &x, &y, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    std::printf("L08 UNSUPPORTED __threadfence_system() undeclared in cudahostemu.h\n");
    run_litmus_emu("L09", trials, [](int) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_sb, &x, &y, &r0, &r1, 0);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L10", trials, [](int) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_sb, &x, &y, &r0, &r1, 1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L11", trials, [](int) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_sb, &x, &y, &r0, &r1, 2);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L12", trials, [](int) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_lb, &x, &y, &r0, &r1, 0);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L13", trials, [](int) {
        int x = 0, y = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_lb, &x, &y, &r0, &r1, 1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L14", trials, [](int) {
        int x = 0, y = 0, r[4] = {};
        eg_emu_launch(dim3(4), dim3(1), 0, k_iriw, &x, &y, r, 0);
        return std::to_string(r[0]) + std::to_string(r[1]) + std::to_string(r[2]) + std::to_string(r[3]);
    });
    run_litmus_emu("L15", trials, [](int) {
        int x = 0, y = 0, r[4] = {};
        eg_emu_launch(dim3(4), dim3(1), 0, k_iriw, &x, &y, r, 1);
        return std::to_string(r[0]) + std::to_string(r[1]) + std::to_string(r[2]) + std::to_string(r[3]);
    });
    run_litmus_emu("L16", trials, [](int) {
        int x = 0, r0 = 0, r1 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_corr, &x, &r0, &r1);
        return std::to_string(r0) + std::to_string(r1);
    });
    run_litmus_emu("L17", trials, [](int) {
        int x = 0, r0 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_corw, &x, &r0);
        return std::to_string(r0) + "-" + std::to_string(x);
    });
    run_litmus_emu("L18", trials, [](int) {
        int x = 0, r0 = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_cowr, &x, &r0);
        return std::to_string(r0) + "-" + std::to_string(x);
    });
    run_litmus_emu("L19", trials, [](int) {
        int x = 0;
        eg_emu_launch(dim3(2), dim3(1), 0, k_coww, &x);
        return std::to_string(x);
    });
    run_litmus_emu("L20", trials, [](int) {
        int x = 0;
        eg_emu_launch(dim3(2), dim3(4), 0, k_atomicity, &x);
        return (x == 512) ? "ok" : "lost";
    });
    run_litmus_emu("L21", trials, [](int) { return norm_reset(0); });
    run_litmus_emu("L22", trials, [](int) { return norm_reset(1); });
    std::printf("L23 UNSUPPORTED cooperative_groups::this_grid() undeclared in cudahostemu.h\n");
    run_litmus_emu("L24", trials, [](int) {
        int out = 0;
        eg_emu_launch(dim3(1), dim3(64), 0, k_smem_mp, &out, 1);
        return (out == 1) ? "fresh" : "stale";
    });
    run_litmus_emu("L25", trials, [](int) {
        int out = 0;
        eg_emu_launch(dim3(1), dim3(64), 0, k_smem_mp, &out, 0);
        return (out == 1) ? "fresh" : "stale";
    });
#endif
    return 0;
}
`

// Family2CUDASource returns the inline-PTX GB10 sm_121a litmus kernel source
// covering all 25 Family 2 tests with cooperative multi-SM spin-meet stress.
func Family2CUDASource() string {
	return family2CUDASource
}

const family2CUDASource = `
#include <cooperative_groups.h>
#include <stdint.h>

namespace cg = cooperative_groups;

__device__ __forceinline__ uint32_t load_rel_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_rel_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_acq_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_acq_cta(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.cta.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_release_cta(uint32_t* p, uint32_t v) {
    asm volatile("st.release.cta.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_weak(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.weak.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_weak(uint32_t* p, uint32_t v) {
    asm volatile("st.weak.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_cg(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_cg(uint32_t* p, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_cta() { asm volatile("fence.acq_rel.cta;" ::: "memory"); }
__device__ __forceinline__ void fence_acqrel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ void fence_sc_gpu() { asm volatile("fence.sc.gpu;" ::: "memory"); }
__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }

__device__ __forceinline__ void spin_skew(uint32_t iter, uint32_t role) {
    uint32_t h = (iter * 2654435761u) ^ (role * 2246822519u);
    if ((h & 3u) == 0u) __nanosleep((h >> 2) & 63u);
}

// Each pair (or quad for IRIW/NormReset) gets padded cachelines (32 uint32s = 128B)
// so distinct locations x, y sit in different L1/L2 cache lines.
extern "C" __global__ void f2_litmus_2cta(
    int test_id, int iters, uint32_t* mem, uint32_t* hist) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    int pair = bid / 2;
    int role = bid & 1;
    // 4 cachelines per pair: x, y, r0, r1
    uint32_t* base = mem + pair * 128;
    uint32_t* px = base + 0;
    uint32_t* py = base + 32;
    uint32_t* pr0 = base + 64;
    uint32_t* pr1 = base + 96;

    for (int it = 0; it < iters; ++it) {
        if (role == 0 && threadIdx.x == 0) {
            store_rel_gpu(px, 0);
            store_rel_gpu(py, 0);
            *pr0 = 0;
            *pr1 = 0;
        }
        grid.sync();
        if (threadIdx.x == 0) {
            spin_skew(static_cast<uint32_t>(it + pair * 17), static_cast<uint32_t>(role));
            switch (test_id) {
            case 1: // L01 MP-plain
                if (role == 0) { store_weak(px, 1); store_weak(py, 1); }
                else { uint32_t a = load_weak(py); uint32_t b = load_weak(px); *pr0 = a; *pr1 = b; }
                break;
            case 2: // L02 MP-fence-cta-xcta
                if (role == 0) { store_weak(px, 1); fence_cta(); store_rel_gpu(py, 1); }
                else { uint32_t a = load_rel_gpu(py); if (a) fence_cta(); uint32_t b = load_weak(px); *pr0 = a; *pr1 = b; }
                break;
            case 3: // L03 MP-acqrel-cta-xcta
                if (role == 0) { store_weak(px, 1); store_release_cta(py, 1); }
                else { uint32_t a = load_acq_cta(py); uint32_t b = load_weak(px); *pr0 = a; *pr1 = b; }
                break;
            case 4: // L04 MP-fence-gpu
                if (role == 0) { store_weak(px, 1); fence_sc_gpu(); store_rel_gpu(py, 1); }
                else { uint32_t a = load_rel_gpu(py); uint32_t b = 0; if (a) { fence_sc_gpu(); b = load_weak(px); } *pr0 = a; *pr1 = b; }
                break;
            case 5: // L05 MP-fence-gpu-weakflag
                if (role == 0) { store_weak(px, 1); fence_sc_gpu(); store_cg(py, 1); }
                else { uint32_t a = load_cg(py); uint32_t b = 0; if (a) { fence_sc_gpu(); b = load_weak(px); } *pr0 = a; *pr1 = b; }
                break;
            case 6: // L06 MP-acqrel-gpu
                if (role == 0) { store_weak(px, 1); store_release_gpu(py, 1); }
                else { uint32_t a = load_acq_gpu(py); uint32_t b = 0; if (a) b = load_weak(px); *pr0 = a; *pr1 = b; }
                break;
            case 7: // L07 MP-scope-mismatch (writer gpu, reader cta)
                if (role == 0) { store_weak(px, 1); store_release_gpu(py, 1); }
                else { uint32_t a = load_acq_cta(py); uint32_t b = 0; if (a) b = load_weak(px); *pr0 = a; *pr1 = b; }
                break;
            case 8: // L08 MP-fence-sys
                if (role == 0) { store_weak(px, 1); fence_sc_sys(); store_rel_gpu(py, 1); }
                else { uint32_t a = load_rel_gpu(py); uint32_t b = 0; if (a) { fence_sc_sys(); b = load_weak(px); } *pr0 = a; *pr1 = b; }
                break;
            case 9: // L09 SB-plain
                if (role == 0) { store_rel_gpu(px, 1); *pr0 = load_rel_gpu(py); }
                else { store_rel_gpu(py, 1); *pr1 = load_rel_gpu(px); }
                break;
            case 10: // L10 SB-fence-acqrel-gpu
                if (role == 0) { store_rel_gpu(px, 1); fence_acqrel_gpu(); *pr0 = load_rel_gpu(py); }
                else { store_rel_gpu(py, 1); fence_acqrel_gpu(); *pr1 = load_rel_gpu(px); }
                break;
            case 11: // L11 SB-fence-sc-gpu
                if (role == 0) { store_rel_gpu(px, 1); fence_sc_gpu(); *pr0 = load_rel_gpu(py); }
                else { store_rel_gpu(py, 1); fence_sc_gpu(); *pr1 = load_rel_gpu(px); }
                break;
            case 12: // L12 LB-plain
                if (role == 0) { *pr0 = load_rel_gpu(px); store_rel_gpu(py, 1); }
                else { *pr1 = load_rel_gpu(py); store_rel_gpu(px, 1); }
                break;
            case 13: // L13 LB-fence-acqrel-gpu
                if (role == 0) { *pr0 = load_rel_gpu(px); fence_acqrel_gpu(); store_rel_gpu(py, 1); }
                else { *pr1 = load_rel_gpu(py); fence_acqrel_gpu(); store_rel_gpu(px, 1); }
                break;
            case 16: // L16 CoRR-relaxed-gpu
                if (role == 0) { store_rel_gpu(px, 1); store_rel_gpu(px, 2); }
                else { *pr0 = load_rel_gpu(px); *pr1 = load_rel_gpu(px); }
                break;
            case 17: // L17 CoRW-relaxed-gpu
                if (role == 0) { *pr0 = load_rel_gpu(px); store_rel_gpu(px, 1); }
                else { store_rel_gpu(px, 2); }
                break;
            case 18: // L18 CoWR-relaxed-gpu
                if (role == 0) { store_rel_gpu(px, 1); *pr0 = load_rel_gpu(px); }
                else { store_rel_gpu(px, 2); }
                break;
            case 19: // L19 CoWW-relaxed-gpu
                if (role == 0) { store_rel_gpu(px, 1); store_rel_gpu(px, 2); }
                else { store_rel_gpu(px, 3); }
                break;
            case 20: // L20 Atomicity-RMW-gpu
                for (int k = 0; k < 32; ++k) atomicAdd(px, 1u);
                break;
            }
        }
        grid.sync();
        if (role == 0 && threadIdx.x == 0) {
            uint32_t idx = 0;
            if (test_id <= 13) {
                idx = ((*pr0 & 1u) << 1) | (*pr1 & 1u);
            } else if (test_id == 16) {
                idx = (*pr0 & 3u) * 4u + (*pr1 & 3u);
            } else if (test_id == 17 || test_id == 18) {
                uint32_t xf = load_rel_gpu(px);
                idx = (*pr0 & 3u) * 4u + (xf & 3u);
            } else if (test_id == 19) {
                idx = load_rel_gpu(px) & 3u;
            } else if (test_id == 20) {
                idx = (load_rel_gpu(px) == 64u) ? 0u : 1u;
            }
            atomicAdd(&hist[idx], 1u);
        }
    }
}

extern "C" __global__ void f2_litmus_4cta(
    int test_id, int iters, uint32_t* mem, uint32_t* hist) {
    cg::grid_group grid = cg::this_grid();
    int bid = blockIdx.x;
    int quad = bid / 4;
    int role = bid & 3;
    uint32_t* base = mem + quad * 256;
    uint32_t* px = base + 0;
    uint32_t* py = base + 32;
    uint32_t* pr = base + 64; // 4 words (spaced by 1)

    for (int it = 0; it < iters; ++it) {
        if (role == 0 && threadIdx.x == 0) {
            store_rel_gpu(px, 0);
            store_rel_gpu(py, 0);
            pr[0] = pr[1] = pr[2] = pr[3] = 0;
        }
        grid.sync();
        if (threadIdx.x == 0) {
            spin_skew(static_cast<uint32_t>(it + quad * 31), static_cast<uint32_t>(role));
            if (test_id == 14 || test_id == 15) {
                // IRIW
                if (role == 0) store_rel_gpu(px, 1);
                else if (role == 1) store_rel_gpu(py, 1);
                else if (role == 2) {
                    pr[0] = load_rel_gpu(px);
                    if (test_id == 15) fence_sc_gpu(); else fence_acqrel_gpu();
                    pr[1] = load_rel_gpu(py);
                } else {
                    pr[2] = load_rel_gpu(py);
                    if (test_id == 15) fence_sc_gpu(); else fence_acqrel_gpu();
                    pr[3] = load_rel_gpu(px);
                }
            } else if (test_id == 21 || test_id == 22) {
                // NormReset-buggy / NormReset-partial
                atomicAdd(px, 10u);
                uint32_t prev = atomicAdd(py, 1u);
                if (prev == 3u) {
                    if (test_id == 22) fence_sc_gpu();
                    store_weak(px, 0u);
                    store_weak(py, 0u);
                    if (test_id == 22) fence_sc_gpu();
                }
                pr[role] = load_weak(px);
            } else if (test_id == 23) {
                // NormReset-fixed
                atomicAdd(px, 10u);
            }
        }
        if (test_id == 23) {
            grid.sync();
            if (threadIdx.x == 0) pr[role] = load_rel_gpu(px);
            grid.sync();
            if (role == 0 && threadIdx.x == 0) store_rel_gpu(px, 0u);
        }
        grid.sync();
        if (role == 0 && threadIdx.x == 0) {
            if (test_id == 14 || test_id == 15) {
                uint32_t idx = ((pr[0] & 1u) << 3) | ((pr[1] & 1u) << 2) | ((pr[2] & 1u) << 1) | (pr[3] & 1u);
                atomicAdd(&hist[idx], 1u);
            } else if (test_id == 21 || test_id == 22) {
                bool raced = (pr[0] == 0u || pr[1] == 0u || pr[2] == 0u || pr[3] == 0u);
                atomicAdd(&hist[raced ? 1u : 0u], 1u);
            } else if (test_id == 23) {
                bool ok = (pr[0] == 40u && pr[1] == 40u && pr[2] == 40u && pr[3] == 40u);
                atomicAdd(&hist[ok ? 0u : 1u], 1u);
            }
        }
    }
}

extern "C" __global__ void f2_litmus_smem(int do_sync, int iters, uint32_t* hist) {
    __shared__ volatile uint32_t s[32];
    for (int it = 0; it < iters; ++it) {
        if (threadIdx.x == 0) s[0] = 0u;
        __syncthreads();
        // Use two different warps (thread 0 and thread 32) so warp lockstep cannot mask missing sync.
        if (threadIdx.x == 0) {
            if ((it & 3) == 0) __nanosleep(32);
            s[0] = 1u;
        }
        if (do_sync) __syncthreads();
        if (threadIdx.x == 32) {
            if ((it & 3) == 1) __nanosleep(32);
            uint32_t v = s[0];
            atomicAdd(&hist[v ? 0u : 1u], 1u);
        }
        __syncthreads();
    }
}
`
