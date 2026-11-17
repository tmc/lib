package main

import (
	"fmt"
	"math/rand/v2"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

// Kind identifies the execution path in main.go without putting cause names
// into the runtime config file.
const (
	kindK01 = 1 + iota
	kindK02
	kindK03
	kindK04
	kindK05
	kindK06
	kindK07
	kindK08
	kindK09
	kindK10
	kindK11
	kindK09N
	kindNullGEMM
	kindNullRed
	kindNullRMS
	kindInvName
	kindMultiMode
)

// CaseSpec is the opaque runtime specification of one capture run. It contains
// no ground-truth cause or knob names so neither CLI flags nor config files
// leak labels.
type CaseSpec struct {
	ID         string    `json:"id"`
	Kind       int       `json:"kind"`
	File       string    `json:"file,omitempty"`
	Kernel     string    `json:"kernel,omitempty"`
	Kernel2    string    `json:"kernel2,omitempty"`
	RenameFrom string    `json:"rename_from,omitempty"`
	Defines    []string  `json:"defines,omitempty"`
	MaxRegs    int       `json:"max_regs,omitempty"`
	Grid       [3]uint32 `json:"grid"`
	Block      [3]uint32 `json:"block"`
	P1         int       `json:"p1,omitempty"`
	P2         int       `json:"p2,omitempty"`
	P3         int       `json:"p3,omitempty"`
	UseIKET    bool      `json:"use_iket,omitempty"`
	UseGraph   bool      `json:"use_graph,omitempty"`
	PadStream  bool      `json:"pad_stream,omitempty"`
	WithRef    bool      `json:"with_ref,omitempty"`
}

// ConfigFile holds the opaque specs indexed by ID.
type ConfigFile struct {
	SrcDir string     `json:"src_dir"`
	Specs  []CaseSpec `json:"specs"`
}

// ConfirmPlan records which representative case ID and ncu metric confirm each
// (cause, setting) group on a separate pass.
type ConfirmEntry struct {
	GroupKey  string  `json:"group_key"`
	RepCaseID string  `json:"rep_case_id"`
	Cause     string  `json:"cause"`
	Knob      string  `json:"knob"`
	Setting   float64 `json:"setting"`
	Mode      string  `json:"mode"` // "ncu" or "wall"
	Metric    string  `json:"metric"`
	Unrelated string  `json:"unrelated,omitempty"`
}

// SchedulePlan records the randomized order and confirmation plan.
type SchedulePlan struct {
	Seed     uint64         `json:"seed"`
	Order    []string       `json:"order"`
	Confirms []ConfirmEntry `json:"confirms"`
}

type templateCase struct {
	spec      CaseSpec
	cause     string
	knob      string
	setting   float64
	labelKern string
	expect    []string
	mode      string
	metric    string
	unrelated string
}

func baseTemplates() []templateCase {
	var out []templateCase

	// 1. memory-bound-stream (k01): 5 settings (0..4)
	fmaReps := []int{128, 32, 8, 2, 0}
	passes := []int{1, 2, 3, 4, 6}
	for s := range 5 {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK01,
				File:    "k01.cu",
				Kernel:  "k01",
				Defines: []string{fmt.Sprintf("FMA_REPS=%d", fmaReps[s])},
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      4 * 1024 * 1024, // n4 = 4M float4 = 64 MiB/array
				P2:      passes[s],
				WithRef: true,
			},
			cause:     "memory-bound-stream",
			knob:      "bytes-per-flop",
			setting:   float64(s),
			labelKern: "k01",
			expect:    nil, // recall miss expected (§3.2)
			mode:      "ncu",
			metric:    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
			unrelated: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
		})
	}

	// 2. compute-bound-mma (k02): 5 settings (0, 16, 64, 256, 1024)
	mmaSteps := []int{0, 16, 64, 256, 1024}
	for _, st := range mmaSteps {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK02,
				File:    "k02.cu",
				Kernel:  "k02",
				Defines: []string{fmt.Sprintf("INNER_STEPS=%d", st)},
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      1 << 20,
				P2:      1024,
				WithRef: true,
			},
			cause:     "compute-bound-mma",
			knob:      "mma-iters",
			setting:   float64(st),
			labelKern: "k02",
			expect:    []string{"tensor-path"},
			mode:      "ncu",
			metric:    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
			unrelated: "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
		})
	}

	// 3. latency-tiny-grid (k03): 5 settings (0..4 -> CTAs 232, 64, 29, 8, 1)
	ctas := []uint32{232, 64, 29, 8, 1}
	for s, g := range ctas {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK03,
				File:    "k03.cu",
				Kernel:  "k03",
				Grid:    [3]uint32{g, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      1 << 20,
				P2:      4640, // fixed total chunks across all CTAs
				P3:      64,
				WithRef: true,
			},
			cause:     "latency-tiny-grid",
			knob:      "tiny-grid-level",
			setting:   float64(s),
			labelKern: "k03",
			expect:    []string{"latency-bound", "grid-starvation", "sub-warp-grid"},
			mode:      "ncu",
			metric:    "sm__cycles_active.avg",
			unrelated: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
		})
	}

	// 4. launch-overhead (k04): 5 settings (0..4), fixed total work
	for s := range 5 {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK04,
				File:    "k04.cu",
				Kernel:  "k04a",
				Grid:    [3]uint32{32, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      s, // 0 = 4 batched launches; 1..4 = 16*s chains + 50*s loop
				WithRef: false,
			},
			cause:     "launch-overhead",
			knob:      "splits-per-step",
			setting:   float64(s),
			labelKern: "",
			expect:    []string{"chain-fusion", "host-loop", "short-sequence"},
			mode:      "wall",
			metric:    "host-clock step time",
		})
	}

	// 5. bank-conflict (k05): 6 settings (0, 2, 4, 8, 16, 32 where 0 => stride 1)
	smemSettings := []struct {
		setting float64
		stride  int
	}{
		{0, 1}, {2, 2}, {4, 4}, {8, 8}, {16, 16}, {32, 32},
	}
	for _, st := range smemSettings {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK05,
				File:    "k05.cu",
				Kernel:  "k05",
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      st.stride,
				P2:      8192,
				WithRef: true,
			},
			cause:     "bank-conflict",
			knob:      "smem-stride",
			setting:   st.setting,
			labelKern: "k05",
			expect:    []string{"stall-scoreboard"},
			mode:      "ncu",
			metric:    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
			unrelated: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
		})
	}

	// 6. uncoalesced-load (k06): 6 settings (0, 2, 4, 8, 16, 32 where 0 => stride 1)
	for _, st := range smemSettings {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK06,
				File:    "k06.cu",
				Kernel:  "k06",
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      (64 * 1024 * 1024) - 1, // 256 MiB float buffer mask
				P2:      st.stride,
				P3:      1024,
				WithRef: true,
			},
			cause:     "uncoalesced-load",
			knob:      "global-stride",
			setting:   st.setting,
			labelKern: "k06",
			expect:    []string{"stall-mem"},
			mode:      "ncu",
			metric:    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
			unrelated: "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
		})
	}

	// 7. register-spill (k07): 5 settings (0..4) under __launch_bounds__(256, 6) (40 regs/thread cap on sm_89)
	spillCfg := []struct {
		liveArr   int
		minBlocks int
	}{
		{8, 1},
		{56, 6},
		{80, 6},
		{112, 6},
		{152, 6},
	}
	for s, sc := range spillCfg {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:   kindK07,
				File:   "k07.cu",
				Kernel: "k07",
				Defines: []string{
					fmt.Sprintf("LIVE_ARR=%d", sc.liveArr),
					fmt.Sprintf("MIN_BLOCKS=%d", sc.minBlocks),
				},
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      1 << 20,
				P2:      512,
				WithRef: true,
			},
			cause:     "register-spill",
			knob:      "spill-cap",
			setting:   float64(s),
			labelKern: "k07",
			expect:    []string{"spill", "maxreg", "frame-size"},
			mode:      "ncu",
			metric:    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
			unrelated: "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
		})
	}

	// 8. occupancy-limit (k08): 5 settings (0..4 -> live regs 8, 52, 84, 124, 184)
	occCfg := []struct {
		liveN     int
		minBlocks int
	}{
		{8, 12},
		{52, 1},
		{84, 1},
		{124, 1},
		{184, 1},
	}
	for s, oc := range occCfg {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:   kindK08,
				File:   "k08.cu",
				Kernel: "k08",
				Defines: []string{
					fmt.Sprintf("LIVE_N=%d", oc.liveN),
					fmt.Sprintf("MIN_BLOCKS=%d", oc.minBlocks),
				},
				Grid:    [3]uint32{696, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      (64 * 1024 * 1024) - 1,
				P2:      1024,
				WithRef: true,
			},
			cause:     "occupancy-limit",
			knob:      "live-regs",
			setting:   float64(s),
			labelKern: "k08",
			expect:    []string{"occupancy", "gpr-cliff"},
			mode:      "ncu",
			metric:    "sm__warps_active.avg.pct_of_peak_sustained_active",
			unrelated: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
		})
	}

	// 9. barrier-stall (k09): 5 settings (0, 16, 64, 256, 1024)
	w0Extra := []int{0, 16, 64, 256, 1024}
	for _, ex := range w0Extra {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK09,
				File:    "k09.cu",
				Kernel:  "k09",
				Defines: []string{"USE_IKET=1"},
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      512,
				P2:      ex,
				UseIKET: true,
				WithRef: true,
			},
			cause:     "barrier-stall",
			knob:      "imbalance-iters",
			setting:   float64(ex),
			labelKern: "k09",
			expect:    []string{"stall-wait", "iket-warp-skew"},
			mode:      "ncu",
			metric:    "smsp__pcsamp_warps_issue_stalled_barrier",
			unrelated: "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
		})
	}

	// 10. l2-thrash (k10): 5 settings (0..4 -> 6, 36, 72, 144, 384 MiB over 48 MiB L2)
	wsLines := []int{
		(6 * 1024 * 1024) / 128,
		(36 * 1024 * 1024) / 128,
		(72 * 1024 * 1024) / 128,
		(144 * 1024 * 1024) / 128,
		(384 * 1024 * 1024) / 128,
	}
	for s, lines := range wsLines {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK10,
				File:    "k10.cu",
				Kernel:  "k10",
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      lines,
				P2:      16 * 1024 * 1024, // fixed 16M 128B warp reads = 2 GiB
				WithRef: true,
			},
			cause:     "l2-thrash",
			knob:      "ws-over-l2",
			setting:   float64(s),
			labelKern: "k10",
			expect:    nil, // recall miss expected (§3.2)
			mode:      "ncu",
			metric:    "lts__t_sector_hit_rate.pct",
			unrelated: "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
		})
	}

	// 11. host-idle (k11): 5 settings (0, 200, 600, 1500, 4000 us per step)
	sleeps := []int{0, 200, 600, 1500, 4000}
	for _, sl := range sleeps {
		out = append(out, templateCase{
			spec: CaseSpec{
				Kind:    kindK11,
				File:    "k11.cu",
				Kernel:  "k11",
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      524288, // 8 MiB float4
				P2:      20,     // 20 steps
				P3:      sl,     // sleep_us per step (0 => async, no sync copy)
				WithRef: false,
			},
			cause:     "host-idle",
			knob:      "host-sleep-us",
			setting:   float64(sl),
			labelKern: "",
			expect:    []string{"capture-idle", "host-cost", "host-dispatch"},
			mode:      "wall",
			metric:    "external wall-clock step duration",
		})
	}

	// 12. Barrier-free serial FMA dependency chain negative control (k09n)
	out = append(out, templateCase{
		spec: CaseSpec{
			Kind:    kindK09N,
			File:    "k09.cu",
			Kernel:  "k09n",
			Grid:    [3]uint32{232, 1, 1},
			Block:   [3]uint32{256, 1, 1},
			P1:      16384,
			WithRef: true,
		},
		cause:     "fma-dependency-control",
		knob:      "fma-chain",
		setting:   0,
		labelKern: "k09n",
		expect:    nil,
		mode:      "ncu",
		metric:    "smsp__pcsamp_warps_issue_stalled_barrier",
	})

	// 13-15. Three null-control kernels (§3.3.1): cuBLASLt GEMM, cuBLAS reduction, tuned RMSNorm
	out = append(out,
		templateCase{
			spec: CaseSpec{
				Kind:    kindNullGEMM,
				P1:      2048,
				P2:      8,
				WithRef: false,
			},
			cause:     advisecheck.CauseNull,
			knob:      "tuned-gemm",
			setting:   0,
			labelKern: "",
			expect:    nil,
			mode:      "ncu",
			metric:    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
		},
		templateCase{
			spec: CaseSpec{
				Kind:    kindNullRed,
				P1:      64 * 1024 * 1024, // 256 MiB FP32 reduction
				P2:      4,
				WithRef: false,
			},
			cause:     advisecheck.CauseNull,
			knob:      "vendor-reduction",
			setting:   0,
			labelKern: "",
			expect:    nil,
			mode:      "ncu",
			metric:    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
		},
		templateCase{
			spec: CaseSpec{
				Kind:    kindNullRMS,
				File:    "n03.cu",
				Kernel:  "n03",
				Grid:    [3]uint32{4096, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      1024, // cols4 = 1024 => 4096 cols (64 MiB read + 64 MiB write)
				P2:      6,
				WithRef: false,
			},
			cause:     advisecheck.CauseNull,
			knob:      "tuned-rmsnorm",
			setting:   0,
			labelKern: "",
			expect:    nil,
			mode:      "ncu",
			metric:    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
		},
	)

	return out
}

// BuildCorpusPlan expands every template into repeats replicates, shuffles
// the execution order with seed, assigns opaque sequential IDs c001..cNNN in
// shuffled order so even the ID number carries no cause ordering, and returns
// the runtime ConfigFile, Labels, and SchedulePlan.
func BuildCorpusPlan(srcDir string, repeats int, seed uint64) (*ConfigFile, *advisecheck.Labels, *SchedulePlan) {
	tmpls := baseTemplates()
	type expanded struct {
		tmplIdx int
		rep     int
		tc      templateCase
	}
	var all []expanded
	for idx, tc := range tmpls {
		for rep := range repeats {
			all = append(all, expanded{tmplIdx: idx, rep: rep, tc: tc})
		}
	}

	rng := rand.New(rand.NewPCG(seed, 0x87878787))
	perm := rng.Perm(len(all))

	cfg := &ConfigFile{SrcDir: srcDir}
	labels := &advisecheck.Labels{Schema: advisecheck.LabelsSchema}
	sched := &SchedulePlan{Seed: seed}
	repForTmpl := make(map[int]string)

	for pos, origIdx := range perm {
		item := all[origIdx]
		id := fmt.Sprintf("c%03d", pos+1)
		sp := item.tc.spec
		sp.ID = id
		cfg.Specs = append(cfg.Specs, sp)
		sched.Order = append(sched.Order, id)
		if _, ok := repForTmpl[item.tmplIdx]; !ok {
			repForTmpl[item.tmplIdx] = id
		}
		labels.Cases = append(labels.Cases, advisecheck.Label{
			Case:    id,
			Cause:   item.tc.cause,
			Knob:    item.tc.knob,
			Setting: item.tc.setting,
			Kernel:  item.tc.labelKern,
			Expect:  item.tc.expect,
			Confirm: item.tc.metric,
		})
	}

	for idx, tc := range tmpls {
		sched.Confirms = append(sched.Confirms, ConfirmEntry{
			GroupKey:  fmt.Sprintf("%s:%v", tc.cause, tc.setting),
			RepCaseID: repForTmpl[idx],
			Cause:     tc.cause,
			Knob:      tc.knob,
			Setting:   tc.setting,
			Mode:      tc.mode,
			Metric:    tc.metric,
			Unrelated: tc.unrelated,
		})
	}

	return cfg, labels, sched
}

// BuildControlSpecs returns the auxiliary specs for the §3.3.1 null mutant,
// §3.3.2 invariance controls, and §3.3.3 capture-mode controls.
func BuildControlSpecs(srcDir string) *ConfigFile {
	return &ConfigFile{
		SrcDir: srcDir,
		Specs: []CaseSpec{
			// §5 Null-control positive mutant: inject local array under __launch_bounds__(256, 6) into n03.
			{
				ID:      "ctrl_null_mutant",
				Kind:    kindNullRMS,
				File:    "n03.cu",
				Kernel:  "n03",
				Defines: []string{"INJECT_LOCAL=1"},
				Grid:    [3]uint32{4096, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      1024,
				P2:      6,
			},
			// §3.3.2 Kernel rename invariance on k06 -> r06 and k07 -> r07.
			{
				ID:      "inv_k06_orig",
				Kind:    kindK06,
				File:    "k06.cu",
				Kernel:  "k06",
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      (64 * 1024 * 1024) - 1,
				P2:      16,
				P3:      1024,
				WithRef: true,
			},
			{
				ID:         "inv_k06_ren",
				Kind:       kindK06,
				File:       "k06.cu",
				Kernel:     "r06",
				RenameFrom: "k06",
				Grid:       [3]uint32{232, 1, 1},
				Block:      [3]uint32{256, 1, 1},
				P1:         (64 * 1024 * 1024) - 1,
				P2:         16,
				P3:         1024,
				WithRef:    true,
			},
			{
				ID:      "inv_k07_orig",
				Kind:    kindK07,
				File:    "k07.cu",
				Kernel:  "k07",
				Defines: []string{"LIVE_ARR=96", "MIN_BLOCKS=6"},
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      1 << 20,
				P2:      512,
				WithRef: true,
			},
			{
				ID:         "inv_k07_ren",
				Kind:       kindK07,
				File:       "k07.cu",
				Kernel:     "r07",
				RenameFrom: "k07",
				Defines:    []string{"LIVE_ARR=96", "MIN_BLOCKS=6"},
				Grid:       [3]uint32{232, 1, 1},
				Block:      [3]uint32{256, 1, 1},
				P1:         1 << 20,
				P2:         512,
				WithRef:    true,
			},
			// §3.3.2 Unrelated launch parameter: grid (232,1,1) vs (58,4,1) on k05 (uses blockIdx.x + gridDim.x*blockIdx.y).
			{
				ID:      "inv_grid_1d",
				Kind:    kindK05,
				File:    "k05.cu",
				Kernel:  "k05",
				Grid:    [3]uint32{232, 1, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      16,
				P2:      8192,
				WithRef: true,
			},
			{
				ID:      "inv_grid_2d",
				Kind:    kindK05,
				File:    "k05.cu",
				Kernel:  "k05",
				Grid:    [3]uint32{58, 4, 1},
				Block:   [3]uint32{256, 1, 1},
				P1:      16,
				P2:      8192,
				WithRef: true,
			},
			// §3.3.2 Padding with an idle-free unrelated kernel stream.
			{
				ID:        "inv_pad_stream2",
				Kind:      kindK07,
				File:      "k07.cu",
				Kernel:    "k07",
				Defines:   []string{"LIVE_ARR=96", "MIN_BLOCKS=6"},
				Grid:      [3]uint32{232, 1, 1},
				Block:     [3]uint32{256, 1, 1},
				P1:        1 << 20,
				P2:        512,
				PadStream: true,
				WithRef:   true,
			},
			// §3.3.2 Name-heuristic mutants: ordered_chunks, qa/kv, dtype.
			{
				ID:     "inv_name_chunks_hit",
				Kind:   kindInvName,
				File:   "inv.cu",
				Kernel: "ds4_f16_pair_ordered_chunks",
				Grid:   [3]uint32{128, 1, 1},
				Block:  [3]uint32{256, 1, 1},
				P1:     32768,
				P2:     32,
			},
			{
				ID:     "inv_name_chunks_ren",
				Kind:   kindInvName,
				File:   "inv.cu",
				Kernel: "z01_neutral",
				Grid:   [3]uint32{128, 1, 1},
				Block:  [3]uint32{256, 1, 1},
				P1:     32768,
				P2:     32,
			},
			{
				ID:      "inv_name_qkv_hit",
				Kind:    kindInvName,
				File:    "inv.cu",
				Kernel:  "wq_gemv_bf16",
				Kernel2: "wk_gemv_bf16",
				Grid:    [3]uint32{64, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      8192,
				P2:      32,
			},
			{
				ID:      "inv_name_qkv_ren",
				Kind:    kindInvName,
				File:    "inv.cu",
				Kernel:  "z02a",
				Kernel2: "z02b",
				Grid:    [3]uint32{64, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      8192,
				P2:      32,
			},
			{
				ID:      "inv_name_dtype_hit",
				Kind:    kindInvName,
				File:    "inv.cu",
				Kernel:  "rmsnorm_fp32",
				Kernel2: "silu_bf16",
				Grid:    [3]uint32{64, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      8192,
				P2:      32,
			},
			{
				ID:      "inv_name_dtype_ren",
				Kind:    kindInvName,
				File:    "inv.cu",
				Kernel:  "z03a",
				Kernel2: "z03b",
				Grid:    [3]uint32{64, 1, 1},
				Block:   [3]uint32{128, 1, 1},
				P1:      8192,
				P2:      32,
			},
			// §3.3.3 Capture-mode control: same multi-kernel build graphs-off vs graphs-on.
			{
				ID:       "cm_graphs_off",
				Kind:     kindMultiMode,
				UseGraph: false,
			},
			{
				ID:       "cm_graphs_on",
				Kind:     kindMultiMode,
				UseGraph: true,
			},
		},
	}
}
