package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
	"slices"
	"strings"
)

// WarpSpecializedConfig configures warp-specialized TMA producer-consumer
// execution, dynamic register reallocation (setmaxnreg), N-stage shared-memory
// mbarrier ring buffering, and Programmatic Dependent Launch (griddepcontrol)
// for a persistent [Megakernel].
type WarpSpecializedConfig struct {
	Target               string // Optional PTX target (e.g. "sm_90a", "sm_100a", "sm_100f", "sm_121a"); if set, Validate refuses targets without setmaxnreg
	ProducerWarps        int    // e.g. 4 (128-thread warpgroup issuing TMA cp.async.bulk.tensor)
	ConsumerWarps        int    // e.g. 4 (128-thread warpgroup running wgmma / tcgen05 / MMA)
	ProducerMaxRegs      int    // e.g. 24 (via setmaxnreg.dec.sync.aligned.u32)
	ConsumerMaxRegs      int    // e.g. 232 (via setmaxnreg.inc.sync.aligned.u32)
	RingBufferStages     int    // e.g. 3 (triple-buffered SMEM mbarrier ring)
	EnableGridDepControl bool   // PTX griddepcontrol.wait / griddepcontrol.launch_dependents
	DynamicStageRegs     bool   // Per-stage dynamic register reallocation hints
}

// supportsSetMaxNRegTarget reports whether target is an architecture-specific
// ("a") or family-specific ("f") target on sm_90 or later that supports
// setmaxnreg.{inc,dec}.sync.aligned.u32. Unsuffixed targets (sm_90, sm_100,
// sm_120, sm_121) and pre-Hopper targets (sm_80, sm_89) do not.
func supportsSetMaxNRegTarget(target string) bool {
	t := strings.ToLower(strings.TrimSpace(target))
	if !strings.HasPrefix(t, "sm_") || len(t) < 5 {
		return false
	}
	suf := t[len(t)-1]
	if suf != 'a' && suf != 'f' {
		return false
	}
	digits := t[3 : len(t)-1]
	sm := 0
	for i := 0; i < len(digits); i++ {
		if digits[i] < '0' || digits[i] > '9' {
			return false
		}
		sm = sm*10 + int(digits[i]-'0')
	}
	if sm < 90 {
		return false
	}
	if suf == 'f' && sm < 100 {
		return false
	}
	return true
}

// DefaultWarpSpecializedConfig returns the canonical Hopper/Blackwell 256-thread
// warp-specialized configuration: 4 TMA producer warps (1 warpgroup, 24 regs/thread),
// 4 Tensor Core consumer warps (1 warpgroup, 232 regs/thread), a 3-stage mbarrier ring
// buffer, Programmatic Dependent Launch enabled, and per-stage dynamic register
// hints enabled.
func DefaultWarpSpecializedConfig() WarpSpecializedConfig {
	return WarpSpecializedConfig{
		ProducerWarps:        4,
		ConsumerWarps:        4,
		ProducerMaxRegs:      24,
		ConsumerMaxRegs:      232,
		RingBufferStages:     3,
		EnableGridDepControl: true,
		DynamicStageRegs:     true,
	}
}

// Validate checks that cfg satisfies the 256-thread CTA warpgroup partition
// (4-warp granularity required by setmaxnreg), 8-register setmaxnreg alignment
// granularity, 64K CTA register file budget, and N-stage ring buffer depth
// constraints on Hopper/Blackwell (sm_90a+).
func (cfg WarpSpecializedConfig) Validate() error {
	if cfg.Target != "" && !supportsSetMaxNRegTarget(cfg.Target) {
		return fmt.Errorf("warpspec megakernel: target %q does not support setmaxnreg (want sm_90a or sm_100a/f+)", cfg.Target)
	}
	if cfg.ProducerWarps <= 0 || cfg.ConsumerWarps <= 0 {
		return fmt.Errorf("warpspec megakernel: ProducerWarps (%d) and ConsumerWarps (%d) must be positive",
			cfg.ProducerWarps, cfg.ConsumerWarps)
	}
	if cfg.ProducerWarps+cfg.ConsumerWarps != 8 {
		return fmt.Errorf("warpspec megakernel: ProducerWarps (%d) + ConsumerWarps (%d) = %d, want 8 (256-thread CTA)",
			cfg.ProducerWarps, cfg.ConsumerWarps, cfg.ProducerWarps+cfg.ConsumerWarps)
	}
	if cfg.ProducerWarps%4 != 0 || cfg.ConsumerWarps%4 != 0 {
		return fmt.Errorf("warpspec megakernel: ProducerWarps (%d) and ConsumerWarps (%d) must be multiples of 4 (setmaxnreg operates on 4-warp warpgroups)",
			cfg.ProducerWarps, cfg.ConsumerWarps)
	}
	if cfg.ProducerMaxRegs < 24 || cfg.ProducerMaxRegs > 240 || cfg.ProducerMaxRegs%8 != 0 {
		return fmt.Errorf("warpspec megakernel: ProducerMaxRegs (%d) must be in [24, 240] and aligned to 8-register granularity",
			cfg.ProducerMaxRegs)
	}
	if cfg.ConsumerMaxRegs < 24 || cfg.ConsumerMaxRegs > 240 || cfg.ConsumerMaxRegs%8 != 0 {
		return fmt.Errorf("warpspec megakernel: ConsumerMaxRegs (%d) must be in [24, 240] and aligned to 8-register granularity",
			cfg.ConsumerMaxRegs)
	}
	totalRegs := cfg.ProducerWarps*32*cfg.ProducerMaxRegs + cfg.ConsumerWarps*32*cfg.ConsumerMaxRegs
	if totalRegs > 57344 {
		return fmt.Errorf("warpspec megakernel: CTA register budget %d exceeds 57344 registers (producer %dw*%d + consumer %dw*%d)",
			totalRegs, cfg.ProducerWarps, cfg.ProducerMaxRegs, cfg.ConsumerWarps, cfg.ConsumerMaxRegs)
	}
	if cfg.RingBufferStages < 2 || cfg.RingBufferStages > 16 {
		return fmt.Errorf("warpspec megakernel: RingBufferStages (%d) must be in 2..16",
			cfg.RingBufferStages)
	}
	return nil
}

// StageRegisterHint records the per-stage producer and consumer register targets
// when [WarpSpecializedConfig.DynamicStageRegs] is enabled.
type StageRegisterHint struct {
	StageIndex   int
	StageName    string
	StageKind    string
	ProducerRegs int
	ConsumerRegs int
	TileBytes    int
}

// WarpSpecializedMegakernel wraps a persistent [Megakernel] with a
// warp-specialized TMA producer-consumer ring buffer, dynamic setmaxnreg
// register reallocation, and Programmatic Dependent Launch (griddepcontrol).
type WarpSpecializedMegakernel struct {
	Megakernel
	Config           WarpSpecializedConfig
	StageHints       []StageRegisterHint
	StageTileBytes   int
	RingSharedBytes  int
	TotalSharedBytes int
	cudaSrc          string
	ptxPreview       string
}

// BuildWarpSpecializedMegakernel lowers m into a warp-specialized producer-consumer
// persistent megakernel according to cfg.
func BuildWarpSpecializedMegakernel(m *Megakernel, cfg WarpSpecializedConfig) (*WarpSpecializedMegakernel, error) {
	if m == nil || len(m.Stages) == 0 || !cIdent(m.Name) {
		name := ""
		if m != nil {
			name = m.Name
		}
		return nil, fmt.Errorf("warpspec megakernel: invalid megakernel %q", name)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if err := m.implErr(false); err != nil {
		return nil, fmt.Errorf("warpspec %w", err)
	}

	hints := make([]StageRegisterHint, len(m.Stages))
	maxTileBytes := 4096
	for i, st := range m.Stages {
		kind, prodRegs, consRegs, tileBytes := classifyStageWarpSpec(st, cfg)
		hints[i] = StageRegisterHint{
			StageIndex:   i,
			StageName:    st.Name,
			StageKind:    kind,
			ProducerRegs: prodRegs,
			ConsumerRegs: consRegs,
			TileBytes:    tileBytes,
		}
		if tileBytes > maxTileBytes {
			maxTileBytes = tileBytes
		}
	}
	// Align per-stage ring slot to 1024 bytes for 128B-swizzled TMA tensor tiles.
	stageTileBytes := (maxTileBytes + 1023) &^ 1023
	// Each ring stage has data bytes + 2 mbarrier words (full + empty), plus 1024B alignment slack.
	ringShared := cfg.RingBufferStages*stageTileBytes + 2*cfg.RingBufferStages*8 + 1024
	totalShared := max(m.SharedBytes(), ringShared)

	wm := &WarpSpecializedMegakernel{
		Megakernel: Megakernel{
			Name:    m.Name,
			Inputs:  slices.Clone(m.Inputs),
			Temps:   slices.Clone(m.Temps),
			Output:  cloneTensor(m.Output),
			Outputs: slices.Clone(m.Outputs),
			Stages:  slices.Clone(m.Stages),
		},
		Config:           cfg,
		StageHints:       hints,
		StageTileBytes:   stageTileBytes,
		RingSharedBytes:  ringShared,
		TotalSharedBytes: totalShared,
	}

	cudaSrc, err := wm.buildCUDA()
	if err != nil {
		return nil, err
	}
	wm.cudaSrc = cudaSrc
	wm.ptxPreview = wm.buildPTXPreview()
	return wm, nil
}

func classifyStageWarpSpec(st MegaStage, cfg WarpSpecializedConfig) (kind string, prodRegs, consRegs, tileBytes int) {
	prodRegs = cfg.ProducerMaxRegs
	consRegs = cfg.ConsumerMaxRegs
	tileBytes = max(st.Shared, 4096)
	k := st.Kernel
	switch {
	case k.Tile != nil:
		kind = "tile_gemm"
		tileBytes = max(st.Shared, 16384)
	case k.GEMM != nil:
		kind = "skinny_gemm"
		tileBytes = max(st.Shared, 8192)
	case k.MMA != nil:
		kind = "skinny_mma"
		tileBytes = max(st.Shared, 8192)
	case k.Attention != nil:
		kind = "paged_attention"
		tileBytes = max(st.Shared, 16384)
		if cfg.DynamicStageRegs {
			prodRegs = min(cfg.ProducerMaxRegs+8, 64)
			consRegs = max(cfg.ConsumerMaxRegs-16, 128)
		}
	case k.RoPE != nil:
		kind = "rope"
		if cfg.DynamicStageRegs {
			prodRegs = min(cfg.ProducerMaxRegs+8, 48)
			consRegs = max(cfg.ConsumerMaxRegs-32, 96)
		}
	default:
		kind = "row_elementwise"
		if cfg.DynamicStageRegs {
			prodRegs = min(cfg.ProducerMaxRegs+8, 48)
			consRegs = max(cfg.ConsumerMaxRegs-32, 96)
		}
	}
	// Preserve 8-register alignment and total CTA budget on dynamic hints.
	prodRegs = (prodRegs / 8) * 8
	consRegs = (consRegs / 8) * 8
	for cfg.ProducerWarps*32*prodRegs+cfg.ConsumerWarps*32*consRegs > 65536 && consRegs > 24 {
		consRegs -= 8
	}
	return kind, prodRegs, consRegs, tileBytes
}

// CUDA returns the warp-specialized megakernel CUDA/PTX device source.
func (wm *WarpSpecializedMegakernel) CUDA() string {
	if wm == nil {
		return ""
	}
	return wm.cudaSrc
}

// PTXPreview returns a structured PTX preview of the warp-specialized
// megakernel including griddepcontrol prologue/epilogue, setmaxnreg register
// handoff, and the N-stage mbarrier + cp.async.bulk.tensor ring loop.
func (wm *WarpSpecializedMegakernel) PTXPreview() string {
	if wm == nil {
		return ""
	}
	return wm.ptxPreview
}

// Launcher returns the host launch functions for wm, including
// cudaLaunchAttributeProgrammaticStreamSerialization when EnableGridDepControl
// is enabled.
func (wm *WarpSpecializedMegakernel) Launcher() (string, error) {
	if wm == nil || len(wm.Stages) == 0 || !cIdent(wm.Name) {
		return "", fmt.Errorf("warpspec megakernel: invalid megakernel")
	}
	params := wm.params()
	names := paramNames(params)
	grid, block := wm.Grid()
	smem := wm.Megakernel.SharedBytes()

	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(%s, cudaStream_t stream = nullptr) {\n",
		wm.Name, strings.Join(params, ", "))
	if smem > 0 {
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", smem)
		fmt.Fprintf(&b, "    static const cudaError_t attr_smem = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr_smem;\n", wm.Name)
	} else {
		b.WriteString("    constexpr int smem = 0;\n")
	}
	fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
	if wm.Config.EnableGridDepControl {
		b.WriteString("#if !defined(EG_HOST_EMU) && !defined(EG_EMU) && !defined(CUDAHOSTEMU)\n")
		b.WriteString("    cudaLaunchAttribute pdl_attr{};\n")
		b.WriteString("    pdl_attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n")
		b.WriteString("    pdl_attr.val.programmaticStreamSerializationAllowed = 1;\n")
		b.WriteString("    cudaLaunchConfig_t pdl_cfg{};\n")
		b.WriteString("    pdl_cfg.gridDim = grid;\n")
		b.WriteString("    pdl_cfg.blockDim = block;\n")
		b.WriteString("    pdl_cfg.dynamicSmemBytes = smem;\n")
		b.WriteString("    pdl_cfg.stream = stream;\n")
		b.WriteString("    pdl_cfg.attrs = &pdl_attr;\n")
		b.WriteString("    pdl_cfg.numAttrs = 1;\n")
		fmt.Fprintf(&b, "    (void)cudaLaunchKernelEx(&pdl_cfg, %s, %s);\n", wm.Name, strings.Join(names, ", "))
		b.WriteString("#else\n")
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s);\n", wm.Name, strings.Join(names, ", "))
		b.WriteString("#endif\n")
	} else {
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s);\n", wm.Name, strings.Join(names, ", "))
	}
	b.WriteString("}\n")
	fmt.Fprintf(&b, "\ninline void %s_run(%s, cudaStream_t stream = nullptr) {\n    %s_launch(%s, stream);\n}\n",
		wm.Name, strings.Join(params, ", "), wm.Name, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns a self-contained CUDA translation unit for wm ([Prelude],
// [ReadyPrelude], warp-specialized TMA/mbarrier/PDL helpers, stage device
// functions, the persistent megakernel, and host launchers).
func (wm *WarpSpecializedMegakernel) Source() (string, error) {
	if wm == nil {
		return "", fmt.Errorf("warpspec megakernel: nil megakernel")
	}
	l, err := wm.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + wm.cudaSrc + "\n" + l, nil
}

func (wm *WarpSpecializedMegakernel) buildCUDA() (string, error) {
	cfg := wm.Config
	var b strings.Builder
	b.WriteString(ReadyPrelude)
	b.WriteString("\n")
	b.WriteString(emitWarpSpecMegakernelPrelude(cfg))

	seenHelpers := make(map[string]bool)
	for _, st := range wm.Stages {
		if st.Kernel.Row != nil && st.Kernel.Row.Slots > 0 && !seenHelpers["cluster_prelude"] {
			seenHelpers["cluster_prelude"] = true
			b.WriteString("\n")
			b.WriteString(ClusterPrelude)
		}
		pre, fnBody, err := stageDeviceParts(st, seenHelpers)
		if err != nil {
			return "", err
		}
		b.WriteString("\n")
		b.WriteString(pre)
		b.WriteString(fnBody)
	}

	grid, _ := wm.Grid()
	fmt.Fprintf(&b, "\n// %s: warp-specialized %d-stage persistent megakernel (%d blocks, %d producer warps @ %d regs, %d consumer warps @ %d regs, %d-stage SMEM ring, griddepcontrol=%v).\n",
		wm.Name, len(wm.Stages), grid[0],
		cfg.ProducerWarps, cfg.ProducerMaxRegs,
		cfg.ConsumerWarps, cfg.ConsumerMaxRegs,
		cfg.RingBufferStages, cfg.EnableGridDepControl)

	b.WriteString(mega.EmitCUDALowerWarpSpecEntryHeader(wm.Name, wm.params()))
	fmt.Fprintf(&b, "    constexpr int EG_WS_PROD_WARPS = %d, EG_WS_CONS_WARPS = %d;\n",
		cfg.ProducerWarps, cfg.ConsumerWarps)
	fmt.Fprintf(&b, "    constexpr int EG_WS_PROD_REGS = %d, EG_WS_CONS_REGS = %d;\n",
		cfg.ProducerMaxRegs, cfg.ConsumerMaxRegs)
	fmt.Fprintf(&b, "    constexpr int EG_WS_RING_STAGES = %d, EG_WS_STAGE_BYTES = %d;\n",
		cfg.RingBufferStages, wm.StageTileBytes)
	b.WriteString("    (void)EG_WS_PROD_WARPS; (void)EG_WS_CONS_WARPS; (void)EG_WS_PROD_REGS; (void)EG_WS_CONS_REGS; (void)EG_WS_STAGE_BYTES;\n")
	b.WriteString("    const int eg_bid = blockIdx.x;\n")
	b.WriteString("    const int eg_warp = threadIdx.x >> 5;\n")
	b.WriteString("    __shared__ unsigned long long eg_ws_mbar_full[EG_WS_RING_STAGES];\n")
	b.WriteString("    __shared__ unsigned long long eg_ws_mbar_empty[EG_WS_RING_STAGES];\n")

	if cfg.EnableGridDepControl {
		b.WriteString("    // Programmatic Dependent Launch prologue: wait for upstream kernel writes.\n")
		b.WriteString("    eg_ws_griddepcontrol_wait();\n")
	}

	b.WriteString("    // Initialize N-stage SMEM mbarrier ring buffer and execute warp-specialized register handoff.\n")
	b.WriteString("    eg_ws_ring_init<EG_WS_RING_STAGES>(eg_ws_mbar_full, eg_ws_mbar_empty);\n")
	b.WriteString("    if (eg_warp < EG_WS_PROD_WARPS) {\n")
	fmt.Fprintf(&b, "        eg_ws_producer_reg_handoff<%d>();\n", cfg.ProducerMaxRegs)
	b.WriteString("    } else {\n")
	fmt.Fprintf(&b, "        eg_ws_consumer_reg_handoff<%d>();\n", cfg.ConsumerMaxRegs)
	b.WriteString("    }\n")

	fmt.Fprintf(&b, "    epoch = eg_ready_resolve_epoch(&ready[%d], epoch, %d);\n", wm.EpochSlot(), grid[0])
	fmt.Fprintf(&b, "    unsigned* const eg_abort = eg_ready_abort(ready, %d);\n", wm.AbortSlot())

	for i, st := range wm.Stages {
		gx, gy, gz := st.Grid[0], st.Grid[1], st.Grid[2]
		hint := wm.StageHints[i]
		fmt.Fprintf(&b, "    if (eg_bid < %d) {\n", st.BlockBase+st.Blocks)
		fmt.Fprintf(&b, "        // Stage %d (%s, %s): producer_regs=%d consumer_regs=%d ring_slot=%d/%d (prefetch stage %d -> compute stage %d)\n",
			i, st.Name, hint.StageKind, hint.ProducerRegs, hint.ConsumerRegs,
			i%cfg.RingBufferStages, cfg.RingBufferStages, i+1, i)
		if cfg.DynamicStageRegs {
			fmt.Fprintf(&b, "        eg_ws_stage_reg_hint<%d, %d>(eg_warp < EG_WS_PROD_WARPS);\n",
				hint.ProducerRegs, hint.ConsumerRegs)
		}
		fmt.Fprintf(&b, "        eg_ws_ring_step<EG_WS_RING_STAGES>(eg_ws_mbar_full, eg_ws_mbar_empty, %d, eg_warp < EG_WS_PROD_WARPS, %d);\n",
			i, hint.TileBytes)
		fmt.Fprintf(&b, "        const int eg_local = eg_bid - %d;\n", st.BlockBase)
		fmt.Fprintf(&b, "        const dim3 eg_bidx(eg_local %% %d, (eg_local / %d) %% %d, eg_local / %d);\n",
			gx, gx, gy, gx*gy)
		fmt.Fprintf(&b, "        const dim3 eg_gdim(%d, %d, %d);\n", gx, gy, gz)

		if len(st.WaitSlots) > 0 {
			b.WriteString(readyWaitCUDA("        ", wm.stageWaits(st)))
		}

		k := st.Kernel
		switch {
		case k.GEMM != nil:
			fmt.Fprintf(&b, "        %s_dev<%d>(eg_bidx, eg_gdim, %s);\n",
				st.Name, k.M, strings.Join(k.Args, ", "))
		case k.Tile != nil:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %d, %s);\n",
				st.Name, k.M, strings.Join(k.Args, ", "))
		case k.MMA != nil:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %d, %s);\n",
				st.Name, k.M, strings.Join(k.Args, ", "))
		case k.RoPE != nil:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %s);\n",
				st.Name, strings.Join(k.Args, ", "))
		case k.Attention != nil:
			args := slices.Clone(k.Args)
			if len(args) < len(k.Attention.params()) {
				if len(args) >= 4 {
					args = append(args[:4], append([]string{fmt.Sprint(k.MaxPages)}, args[4:]...)...)
				}
				if len(args) == len(k.Attention.params())-1 {
					args = append(args, "nullptr")
				}
			}
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %s);\n",
				st.Name, strings.Join(args, ", "))
		default:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %d, %s);\n",
				st.Name, k.Rows, strings.Join(k.Args, ", "))
		}

		if st.SignalSlot >= 0 {
			b.WriteString("        __syncthreads();\n        if (threadIdx.x == 0) {\n")
			for _, out := range st.Outputs {
				nbytes := size(out.Shape) * out.DType.Bits() / 8
				if nbytes > 0 {
					fmt.Fprintf(&b, "            EG_READY_STAGE(&ready[%d], epoch, %d, %s, %d);\n",
						st.SignalSlot, st.Blocks, out.Name, nbytes)
				}
			}
			fmt.Fprintf(&b, "            eg_ready_signal(&ready[%d], epoch, 1);\n", st.SignalSlot)
			b.WriteString("        }\n")
		} else if i == len(wm.Stages)-1 && cfg.EnableGridDepControl {
			b.WriteString("        __syncthreads();\n")
			b.WriteString("        if (threadIdx.x == 0) {\n")
			b.WriteString("            // Final stage output tile ready: trigger dependent kernel CTAs while epilogue drains.\n")
			b.WriteString("            eg_ws_griddepcontrol_launch_dependents();\n")
			b.WriteString("        }\n")
		}
		b.WriteString("        return;\n    }\n")
	}
	b.WriteString("}\n")
	return b.String(), nil
}

func emitWarpSpecMegakernelPrelude(cfg WarpSpecializedConfig) string {
	return mega.EmitCUDALowerWarpSpecPrelude(cfg.ProducerWarps, cfg.ProducerMaxRegs, cfg.ConsumerWarps, cfg.ConsumerMaxRegs)
}

func (wm *WarpSpecializedMegakernel) buildPTXPreview() string {
	cfg := wm.Config
	stages := make([]mega.WarpSpecStagePreview, len(wm.Stages))
	for i, st := range wm.Stages {
		hint := wm.StageHints[i]
		stages[i] = mega.WarpSpecStagePreview{
			Name:         st.Name,
			StageKind:    string(hint.StageKind),
			ProducerRegs: hint.ProducerRegs,
			ConsumerRegs: hint.ConsumerRegs,
			TileBytes:    hint.TileBytes,
		}
	}
	return mega.EmitCUDALowerWarpSpecPTXPreview(
		wm.Name,
		cfg.ProducerWarps, cfg.ProducerMaxRegs, cfg.ConsumerWarps, cfg.ConsumerMaxRegs, cfg.RingBufferStages,
		cfg.EnableGridDepControl, cfg.DynamicStageRegs,
		stages,
	)
}
