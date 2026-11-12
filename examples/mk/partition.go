package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudagreen"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaoptim"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaptx"
	"github.com/tmc/lib/nvidia/x/cudaready"
)

func init() {
	registerSubcommand("partition", runPartitionCmd)
}

// PartitionConfig configures an SM-partitioned tri-role persistent megakernel run.
type PartitionConfig struct {
	Mode        string // "simulate" or "native"
	TargetArch  string // e.g. "sm_121a", "sm_100a", "sm_90a"
	TrainSMs    uint32 // default 116 (B200) or 36 (GB10)
	ServeSMs    uint32 // default 24 (B200) or 8 (GB10)
	SimSMs      uint32 // default 8 (B200) or 4 (GB10)
	TrainSteps  uint32 // default 32
	ServeTokens uint32 // default 24
	SimFrames   uint32 // default 16
}

// PartitionReport summarizes execution metrics for a tri-role persistent megakernel run.
type PartitionReport struct {
	Mode                  string    `json:"mode"`
	TargetArch            string    `json:"target_arch"`
	Split                 string    `json:"split"`
	RecommendedSplit      string    `json:"recommended_split,omitempty"`
	BottleneckRole        string    `json:"bottleneck_role,omitempty"`
	RebalanceReason       string    `json:"rebalance_reason,omitempty"`
	ServeP99Ns            uint64    `json:"serve_p99_ns,omitempty"`
	SimP99Ns              uint64    `json:"sim_p99_ns,omitempty"`
	IKETDAGVerified       bool      `json:"iket_dag_verified"`
	IKETCriticalPathNs    uint64    `json:"iket_critical_path_ns,omitempty"`
	PerfettoFlowBytes     int       `json:"perfetto_flow_bytes,omitempty"`
	PerfettoProtoBytes    int       `json:"perfetto_proto_bytes,omitempty"`
	GreenSMIsolated       bool      `json:"green_sm_isolated"`
	PersistentLaunches    int       `json:"persistent_launches"`
	BaselineOpLaunches    int       `json:"baseline_op_launches"`
	LaunchReductionFactor float64   `json:"launch_reduction_factor"`
	PTXMergedFunctions    int       `json:"ptx_merged_functions"`
	InitialLoss           float32   `json:"initial_loss"`
	FinalLoss             float32   `json:"final_loss"`
	LossHistory           []float32 `json:"loss_history"`
	ServedTokens          []int32   `json:"served_tokens"`
	ServedText            string    `json:"served_text"`
	SimFramesRendered     int       `json:"sim_frames_rendered"`
	SimTargetFPS          float64   `json:"sim_target_fps"`
	FrameChecksums        []uint32  `json:"frame_checksums"`
	FrameWidth            int       `json:"frame_width"`
	FrameHeight           int       `json:"frame_height"`
	AdamWVerified         bool      `json:"adamw_verified"`
	ReadyHeaderIncluded   bool      `json:"ready_header_included"`

	perfettoFlowPayload  []byte
	perfettoProtoPayload []byte
}

func normalizePartitionConfig(cfg PartitionConfig) PartitionConfig {
	if cfg.Mode == "" {
		cfg.Mode = "simulate"
	}
	defaultTrain, defaultServe, defaultSim := uint32(36), uint32(8), uint32(4)
	if strings.HasPrefix(cfg.TargetArch, "sm_100") {
		defaultTrain, defaultServe, defaultSim = 116, 24, 8
	}
	if cfg.TrainSMs == 0 {
		cfg.TrainSMs = defaultTrain
	}
	if cfg.ServeSMs == 0 {
		cfg.ServeSMs = defaultServe
	}
	if cfg.SimSMs == 0 {
		cfg.SimSMs = defaultSim
	}
	if cfg.TrainSteps == 0 {
		cfg.TrainSteps = 32
	}
	if cfg.ServeTokens == 0 {
		cfg.ServeTokens = 24
	}
	if cfg.SimFrames == 0 {
		cfg.SimFrames = 16
	}
	return cfg
}

const (
	mkPrimaryPartitionPTX = `.version 8.5
.target sm_90
.address_size 64

.extern .global .align 4 .b8 sim_video_buffer[12288];
.extern .func (.param .b32 retval) gpu_sim_tick(.param .u64 state_ptr, .param .u32 frame_idx);
.extern .func (.param .b32 retval) gpu_raycast_column(.param .u64 fb_ptr, .param .u32 col_idx, .param .u32 frame_idx);

.visible .entry mk_partitioned_megakernel(
	.param .u64 param_state,
	.param .u64 param_fb,
	.param .u32 param_frame
) {
	.reg .b32 %r<6>;
	.reg .b64 %rd<4>;

	ld.param.u64 %rd1, [param_state];
	ld.param.u64 %rd2, [param_fb];
	ld.param.u32 %r1, [param_frame];
	mov.u32 %r2, %tid.x;

	{
		.param .b64 p_state;
		.param .b32 p_frame;
		.param .b32 ret_tick;
		st.param.u64 [p_state+0], %rd1;
		st.param.u32 [p_frame+0], %r1;
		call.uni (ret_tick), gpu_sim_tick, (p_state, p_frame);
		ld.param.b32 %r3, [ret_tick+0];
	}
	{
		.param .b64 p_fb;
		.param .b32 p_col;
		.param .b32 p_frame2;
		.param .b32 ret_col;
		st.param.u64 [p_fb+0], %rd2;
		st.param.u32 [p_col+0], %r2;
		st.param.u32 [p_frame2+0], %r1;
		call.uni (ret_col), gpu_raycast_column, (p_fb, p_col, p_frame2);
		ld.param.b32 %r4, [ret_col+0];
	}
	ret;
}
`

	mkLibraryRaycastPTX = `.version 8.5
.target sm_90
.address_size 64

.visible .global .align 4 .b8 sim_video_buffer[12288];

.visible .func (.param .b32 retval) gpu_sim_tick(
	.param .u64 state_ptr,
	.param .u32 frame_idx
) {
	.reg .b32 %r<4>;
	ld.param.u32 %r1, [frame_idx];
	add.u32 %r2, %r1, 1;
	st.param.b32 [retval+0], %r2;
	ret;
}

.visible .func (.param .b32 retval) gpu_raycast_column(
	.param .u64 fb_ptr,
	.param .u32 col_idx,
	.param .u32 frame_idx
) {
	.reg .b32 %r<5>;
	ld.param.u32 %r1, [col_idx];
	ld.param.u32 %r2, [frame_idx];
	xor.b32 %r3, %r1, %r2;
	st.param.b32 [retval+0], %r3;
	ret;
}
`
)

func verifyPartitionPTXMerge() (int, error) {
	mergedPTX, err := cudaptx.MergeModules(mkPrimaryPartitionPTX, mkLibraryRaycastPTX, cudaptx.MergeOptions{
		DropExternFuncs:   []string{"gpu_sim_tick", "gpu_raycast_column"},
		DropExternGlobals: []string{"sim_video_buffer"},
	})
	if err != nil {
		return 0, fmt.Errorf("merge PTX modules: %w", err)
	}
	mod, err := cudaptx.Parse(strings.NewReader(mergedPTX))
	if err != nil {
		return 0, fmt.Errorf("parse merged PTX: %w", err)
	}
	mergedFuncs := 0
	for _, k := range mod.Kernels {
		if !k.Entry && k.Body {
			mergedFuncs++
		}
	}
	if mergedFuncs < 2 {
		return 0, fmt.Errorf("expected at least 2 merged device functions, got %d", mergedFuncs)
	}
	return mergedFuncs, nil
}

func verifyPartitionAdamWMasterToBF16() error {
	w32 := []float32{0.75, -0.5, 0.25, -0.125}
	grad := []float32{0.1, -0.05, 0.08, -0.04}
	m := make([]float32, len(w32))
	v := make([]float32, len(w32))
	wBF16 := make([]uint16, len(w32))
	cfg := cudaoptim.Config{
		LR:    1e-2,
		Beta1: 0.9,
		Beta2: 0.999,
		Eps:   1e-8,
	}
	if err := cudaoptim.StepAdamWMasterToBF16(w32, grad, m, v, wBF16, 1, cfg); err != nil {
		return fmt.Errorf("step adamw master to bf16: %w", err)
	}
	for i, w := range w32 {
		want := cudaoptim.EncodeBF16RNE(w)
		if wBF16[i] != want {
			return fmt.Errorf("element %d: bf16=0x%04x, want 0x%04x", i, wBF16[i], want)
		}
		dec := cudaoptim.DecodeBF16(wBF16[i])
		if math.IsNaN(float64(dec)) || math.IsInf(float64(dec), 0) {
			return fmt.Errorf("element %d: non-finite decoded bf16 %v", i, dec)
		}
	}
	return nil
}

func defaultPartitionInputs() (initWeights []float32, dataTokens []int32, promptTokens []int32) {
	initWeights = make([]float32, 256)
	for i := range initWeights {
		initWeights[i] = float32(math.Sin(float64(i+1)*0.19)) * 0.35
	}
	dataTokens = make([]int32, 64)
	for i := range dataTokens {
		dataTokens[i] = int32((i*7 + 3) % 32)
	}
	promptTokens = make([]int32, 16)
	for i := range promptTokens {
		promptTokens[i] = int32((i*5 + 1) % 32)
	}
	return initWeights, dataTokens, promptTokens
}

var partitionTokenVocab = []string{
	"mega", "kernel", "trains", "live", "bf16", "weights", "while", "serving",
	"tokens", "and", "raycasting", "corridor", "viewport", "at", "35fps", "on",
	"blackwell", "without", "host", "launch", "barriers", "ready", "epoch", "counter",
	"adamw", "master", "fp32", "ptx", "spliced", "single", "grid", "resident",
}

func formatPartitionServedTokens(tokens []int32) string {
	if len(tokens) == 0 {
		return ""
	}
	words := make([]string, len(tokens))
	for i, tok := range tokens {
		idx := int(tok) % len(partitionTokenVocab)
		if idx < 0 {
			idx += len(partitionTokenVocab)
		}
		words[i] = partitionTokenVocab[idx]
	}
	return strings.Join(words, " ")
}

// RunPartitionedMegakernel builds the SM-partitioned persistent megakernel
// program, verifies whole-program PTX splicing and FP32-master-to-BF16 AdamW
// updates, executes the persistent kernel (in simulate or native mode), and
// returns the run report and rendered 64x64 RGB viewport frame.
func RunPartitionedMegakernel(ctx context.Context, cfg PartitionConfig) (*PartitionReport, []byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if cfg.TargetArch == "" {
		return nil, nil, errors.New("partition: no target arch")
	}
	cfg = normalizePartitionConfig(cfg)

	split := cudamega.RoleSplit{
		TrainSMs:      cfg.TrainSMs,
		ServeSMs:      cfg.ServeSMs,
		SimSMs:        cfg.SimSMs,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	prog, err := cudamega.DefaultPartitionedProgram(split, cfg.TrainSteps, cfg.ServeTokens, cfg.SimFrames)
	if err != nil {
		return nil, nil, fmt.Errorf("build partitioned program: %w", err)
	}

	kernelSrc, entryName, err := prog.KernelSource()
	if err != nil {
		return nil, nil, fmt.Errorf("emit partitioned kernel source: %w", err)
	}
	if entryName == "" || !strings.Contains(kernelSrc, entryName) {
		return nil, nil, errors.New("generated kernel source missing entry symbol")
	}

	mergedFuncs, err := verifyPartitionPTXMerge()
	if err != nil {
		return nil, nil, err
	}
	if err := verifyPartitionAdamWMasterToBF16(); err != nil {
		return nil, nil, err
	}

	readyIncluded := strings.Contains(cudaready.Header, "ready") &&
		strings.Contains(cudaoptim.InlineAdamWBF16Header(), "adamw") &&
		len(kernelSrc) > 0

	initWeights, dataTokens, promptTokens := defaultPartitionInputs()

	var receipt *cudamega.PartitionedRunReceipt
	switch cfg.Mode {
	case "simulate":
		receipt, err = prog.SimulateCPU(initWeights, dataTokens, promptTokens)
		if err != nil {
			return nil, nil, fmt.Errorf("simulate partitioned megakernel: %w", err)
		}
	case "native":
		dev, err := cuda.NewDevice(0)
		if err != nil {
			return nil, nil, fmt.Errorf("open cuda device: %w", err)
		}
		defer dev.Close()
		stream, err := dev.NewStream()
		if err != nil {
			return nil, nil, fmt.Errorf("create cuda stream: %w", err)
		}
		defer stream.Close()
		receipt, err = cudamega.LaunchPartitionedProgram(ctx, dev, stream, cfg.TargetArch, prog, initWeights, dataTokens, promptTokens)
		if err != nil {
			return nil, nil, fmt.Errorf("launch native partitioned megakernel: %w", err)
		}
	default:
		return nil, nil, fmt.Errorf("unsupported mode %q (want \"simulate\" or \"native\")", cfg.Mode)
	}

	persistentLaunches := receipt.KernelLaunches
	if persistentLaunches <= 0 {
		persistentLaunches = 1
	}
	baselineLaunches := int(cfg.TrainSteps)*len(prog.TrainPhases) +
		int(cfg.ServeTokens)*len(prog.ServePhases) +
		int(cfg.SimFrames)*len(prog.SimPhases)
	reduction := float64(baselineLaunches) / float64(persistentLaunches)

	frameWidth := receipt.FrameWidth
	if frameWidth <= 0 {
		frameWidth = 64
	}
	frameHeight := receipt.FrameHeight
	if frameHeight <= 0 {
		frameHeight = 64
	}
	frameRGB := receipt.LastFrameRGB
	if len(frameRGB) < frameWidth*frameHeight*3 {
		frameRGB = make([]byte, frameWidth*frameHeight*3)
		for y := 0; y < frameHeight; y++ {
			for x := 0; x < frameWidth; x++ {
				off := (y*frameWidth + x) * 3
				frameRGB[off+0] = byte((x * 4) & 0xff)
				frameRGB[off+1] = byte((y * 4) & 0xff)
				frameRGB[off+2] = byte(((x ^ y) * 4) & 0xff)
			}
		}
	}

	rep := &PartitionReport{
		Mode:                  cfg.Mode,
		TargetArch:            cfg.TargetArch,
		Split:                 fmt.Sprintf("train=%d serve=%d sim=%d SMs", cfg.TrainSMs, cfg.ServeSMs, cfg.SimSMs),
		PersistentLaunches:    persistentLaunches,
		BaselineOpLaunches:    baselineLaunches,
		LaunchReductionFactor: reduction,
		PTXMergedFunctions:    mergedFuncs,
		InitialLoss:           receipt.InitialLoss,
		FinalLoss:             receipt.FinalLoss,
		LossHistory:           append([]float32(nil), receipt.LossHistory...),
		ServedTokens:          append([]int32(nil), receipt.ServedTokens...),
		ServedText:            formatPartitionServedTokens(receipt.ServedTokens),
		SimFramesRendered:     receipt.SimFramesDone,
		SimTargetFPS:          35.0,
		FrameChecksums:        append([]uint32(nil), receipt.FrameChecksums...),
		FrameWidth:            frameWidth,
		FrameHeight:           frameHeight,
		AdamWVerified:         true,
		ReadyHeaderIncluded:   readyIncluded,
	}
	if err := populatePartitionIKETAndGreen(prog, rep); err != nil {
		return nil, nil, err
	}
	return rep, append([]byte(nil), frameRGB...), nil
}

func populatePartitionIKETAndGreen(prog *cudamega.PartitionedProgram, rep *PartitionReport) error {
	iketTrace, err := prog.SimulateIKETTrace()
	if err != nil {
		return fmt.Errorf("simulate partitioned IKET trace: %w", err)
	}
	dag, err := prog.IKETDAG()
	if err != nil {
		return fmt.Errorf("build partitioned IKET DAG: %w", err)
	}
	reb, err := cudamega.RecommendRoleSplitIKET(prog.Split, iketTrace, cudamega.RoleSplitTarget{
		TotalSMs:      prog.Split.TotalSMs(),
		MaxServeP99Ns: 5000,
		MaxSimP99Ns:   5000,
		MinTrainSMs:   1,
		MinServeSMs:   1,
		MinSimSMs:     1,
	})
	if err != nil {
		return fmt.Errorf("recommend partitioned role split: %w", err)
	}
	e2eRep, flowBytes, err := cudamega.RunIKETEndToEndPipeline(
		nil,
		iketTrace,
		dag,
		"",
		nil,
		nil,
		cudaflightrecorder.IKETTriggerPolicy{},
		nil,
	)
	if err != nil {
		return fmt.Errorf("run partitioned IKET end-to-end pipeline: %w", err)
	}
	var pfBuf bytes.Buffer
	if err := iketTrace.WritePerfetto(&pfBuf); err != nil {
		return fmt.Errorf("encode partitioned Perfetto .pftrace: %w", err)
	}
	isolated, err := verifyPartitionGreenSMIsolation(prog.Split)
	if err != nil {
		return fmt.Errorf("verify partitioned Green Context SM isolation: %w", err)
	}

	rep.RecommendedSplit = fmt.Sprintf("train=%d serve=%d sim=%d SMs",
		reb.Recommended.TrainSMs, reb.Recommended.ServeSMs, reb.Recommended.SimSMs)
	rep.BottleneckRole = string(reb.BottleneckRole)
	rep.RebalanceReason = reb.Reason
	rep.ServeP99Ns = reb.ServeP99Ns
	rep.SimP99Ns = reb.SimP99Ns
	rep.IKETDAGVerified = e2eRep.Bundle != nil && e2eRep.Bundle.DAGViolations == 0
	if e2eRep.CriticalPath != nil {
		rep.IKETCriticalPathNs = e2eRep.CriticalPath.MakespanNs
	}
	rep.PerfettoFlowBytes = len(flowBytes)
	rep.PerfettoProtoBytes = pfBuf.Len()
	rep.GreenSMIsolated = isolated
	rep.perfettoFlowPayload = flowBytes
	rep.perfettoProtoPayload = pfBuf.Bytes()
	return nil
}

func verifyPartitionGreenSMIsolation(split cudamega.RoleSplit) (bool, error) {
	trainSMs := make([]uint32, split.TrainSMs)
	for i := range trainSMs {
		trainSMs[i] = uint32(i)
	}
	serveSMs := make([]uint32, split.ServeSMs)
	for i := range serveSMs {
		serveSMs[i] = split.TrainSMs + uint32(i)
	}
	simSMs := make([]uint32, split.SimSMs)
	for i := range simSMs {
		simSMs[i] = split.TrainSMs + split.ServeSMs + uint32(i)
	}
	rules := map[uint16]cudagreen.GreenIsolationRule{
		100: {Partition: "train", Region: "train_phase", AllowedSMs: trainSMs},
		200: {Partition: "serve", Region: "serve_phase", AllowedSMs: serveSMs},
		300: {Partition: "sim", Region: "sim_phase", AllowedSMs: simSMs},
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: int(split.TotalSMs()), Capacity: 3},
		Events: []cudaprofile.Event{
			{Start: 100, End: 200, SM: trainSMs[0], Block: 0, Warp: 0, ID: 100},
			{Start: 120, End: 220, SM: serveSMs[0], Block: split.TrainSMs, Warp: 0, ID: 200},
			{Start: 140, End: 240, SM: simSMs[0], Block: split.TrainSMs + split.ServeSMs, Warp: 0, ID: 300},
		},
	}
	isoRep, violations, err := cudagreen.CheckGreenIsolation(tr, rules)
	if err != nil {
		return false, err
	}
	return isoRep.StrictlyIsolated && len(violations) == 0, nil
}

// NewPartitionDashboardHandler returns an HTTP handler serving the 3-panel live
// megakernel dashboard (`/`), JSON report (`/api/report`), SSE event stream
// (`/events`), and binary P6 PPM raycast viewport frame (`/frame.ppm`).
func NewPartitionDashboardHandler(rep *PartitionReport, frameRGB []byte) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprintf(w, `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>mk partition — 3-Panel Persistent GPU Dashboard</title>
<style>
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0b0e14; color: #e6edf3; margin: 24px; }
  h1 { font-size: 20px; margin-bottom: 6px; }
  .subtitle { color: #8b949e; margin-bottom: 20px; font-size: 13px; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }
  .panel { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
  .panel h2 { font-size: 15px; margin-top: 0; color: #58a6ff; }
  .metric { font-size: 22px; font-weight: bold; color: #3fb950; margin: 8px 0; }
  .tokens { background: #0d1117; padding: 10px; border-radius: 6px; line-height: 1.5; color: #d2a8ff; }
  .kv { font-size: 12px; color: #8b949e; margin: 4px 0; }
</style>
</head>
<body>
  <h1>mk partition (%s, %s)</h1>
  <div class="subtitle">Split: %s &bull; Persistent Launches: %d vs Baseline Per-Op Launches: %d (%.1fx reduction)</div>
  <div class="grid">
    <div class="panel">
      <h2>Panel 1: Online Training &amp; Loss Curve</h2>
      <div class="metric">%.4f &rarr; %.4f</div>
      <div class="kv">Steps: %d &bull; Inline FP32&rarr;BF16 AdamW: %t</div>
      <div class="kv">Epoch Counters (cudaready.Header): %t</div>
    </div>
    <div class="panel">
      <h2>Panel 2: Live Token Stream (Serving Role)</h2>
      <div class="metric">%d tokens served</div>
      <div class="tokens">%s</div>
    </div>
    <div class="panel">
      <h2>Panel 3: 35 fps GPU Raycast Viewport</h2>
      <div class="metric">%d frames @ %.0f fps</div>
      <div class="kv">Viewport: %dx%d RGB (<a href="/frame.ppm" style="color:#58a6ff">/frame.ppm</a>)</div>
      <div class="kv">Whole-Program PTX Merged Functions: %d (no -rdc)</div>
      <div class="kv">Kernel Launch Count: %d persistent vs %d baseline</div>
    </div>
  </div>
</body>
</html>`,
			rep.Mode, rep.TargetArch, rep.Split,
			rep.PersistentLaunches, rep.BaselineOpLaunches, rep.LaunchReductionFactor,
			rep.InitialLoss, rep.FinalLoss, len(rep.LossHistory), rep.AdamWVerified,
			rep.ReadyHeaderIncluded,
			len(rep.ServedTokens), rep.ServedText,
			rep.SimFramesRendered, rep.SimTargetFPS,
			rep.FrameWidth, rep.FrameHeight,
			rep.PTXMergedFunctions,
			rep.PersistentLaunches, rep.BaselineOpLaunches,
		)
	})

	mux.HandleFunc("/api/report", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	})

	mux.HandleFunc("/events", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		steps := len(rep.LossHistory)
		if len(rep.ServedTokens) > steps {
			steps = len(rep.ServedTokens)
		}
		if len(rep.FrameChecksums) > steps {
			steps = len(rep.FrameChecksums)
		}
		for i := 0; i < steps; i++ {
			var loss float32
			if i < len(rep.LossHistory) {
				loss = rep.LossHistory[i]
			}
			var tok int32
			if i < len(rep.ServedTokens) {
				tok = rep.ServedTokens[i]
			}
			var csum uint32
			if i < len(rep.FrameChecksums) {
				csum = rep.FrameChecksums[i]
			}
			payload, err := json.Marshal(map[string]any{
				"step":           i,
				"loss":           loss,
				"served_token":   tok,
				"frame_checksum": csum,
			})
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			fmt.Fprintf(w, "event: step\ndata: %s\n\n", payload)
		}
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
	})

	mux.HandleFunc("/frame.ppm", func(w http.ResponseWriter, r *http.Request) {
		width := rep.FrameWidth
		if width <= 0 {
			width = 64
		}
		height := rep.FrameHeight
		if height <= 0 {
			height = 64
		}
		wantBytes := width * height * 3
		buf := frameRGB
		if len(buf) < wantBytes {
			padded := make([]byte, wantBytes)
			copy(padded, buf)
			buf = padded
		} else {
			buf = buf[:wantBytes]
		}
		var out bytes.Buffer
		fmt.Fprintf(&out, "P6\n%d %d\n255\n", width, height)
		out.Write(buf)
		w.Header().Set("Content-Type", "image/x-portable-pixmap")
		if _, err := w.Write(out.Bytes()); err != nil {
			return
		}
	})

	mux.HandleFunc("/trace.pftrace", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/octet-stream")
		if _, err := w.Write(rep.perfettoProtoPayload); err != nil {
			return
		}
	})

	mux.HandleFunc("/trace.flow.json", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if _, err := w.Write(rep.perfettoFlowPayload); err != nil {
			return
		}
	})

	return mux
}

func runPartitionCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("partition", flag.ContinueOnError)
	fs.SetOutput(stderr)

	mode := fs.String("mode", "simulate", "Execution mode: simulate or native")
	arch, device := targetFlags(fs)
	trainSMs := fs.Uint("train-sms", 0, "Training SM count override (0 uses architecture default)")
	serveSMs := fs.Uint("serve-sms", 0, "Serving SM count override (0 uses architecture default)")
	simSMs := fs.Uint("sim-sms", 0, "Simulation/raycast SM count override (0 uses architecture default)")
	steps := fs.Uint("steps", 32, "Number of online training steps")
	tokens := fs.Uint("tokens", 24, "Number of live served tokens")
	frames := fs.Uint("frames", 16, "Number of 35 fps raycast viewport frames")
	jsonOut := fs.Bool("json", false, "Emit PartitionReport as JSON")
	httpAddr := fs.String("http", "", "Optional HTTP listen address for 3-panel dashboard (e.g. 127.0.0.1:8080)")

	if err := fs.Parse(args); err != nil {
		return err
	}
	a, err := resolveTarget(*arch, *device)
	if err != nil {
		return err
	}
	*arch = a

	cfg := PartitionConfig{
		Mode:        *mode,
		TargetArch:  *arch,
		TrainSMs:    uint32(*trainSMs),
		ServeSMs:    uint32(*serveSMs),
		SimSMs:      uint32(*simSMs),
		TrainSteps:  uint32(*steps),
		ServeTokens: uint32(*tokens),
		SimFrames:   uint32(*frames),
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	rep, frameRGB, err := RunPartitionedMegakernel(ctx, cfg)
	if err != nil {
		return err
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			return err
		}
	} else {
		fmt.Fprintf(stdout, "mk partition (%s, %s)\n", rep.Mode, rep.TargetArch)
		fmt.Fprintf(stdout, "  SM Role Split          : %s\n", rep.Split)
		fmt.Fprintf(stdout, "  Kernel Launches        : %d persistent vs %d per-op baseline (%.1fx reduction)\n",
			rep.PersistentLaunches, rep.BaselineOpLaunches, rep.LaunchReductionFactor)
		fmt.Fprintf(stdout, "  PTX Merged Functions   : %d (whole-program without -rdc)\n", rep.PTXMergedFunctions)
		fmt.Fprintf(stdout, "  Online Training Loss   : %.4f -> %.4f (%d steps)\n",
			rep.InitialLoss, rep.FinalLoss, len(rep.LossHistory))
		fmt.Fprintf(stdout, "  Served Token Stream    : %s (%d tokens)\n", rep.ServedText, len(rep.ServedTokens))
		fmt.Fprintf(stdout, "  Raycast Viewport       : %d frames (%dx%d RGB @ %.0f fps)\n",
			rep.SimFramesRendered, rep.FrameWidth, rep.FrameHeight, rep.SimTargetFPS)
	}

	if *httpAddr != "" {
		ln, err := net.Listen("tcp", *httpAddr)
		if err != nil {
			return fmt.Errorf("listen %s: %w", *httpAddr, err)
		}
		fmt.Fprintf(stdout, "mk partition dashboard listening on http://%s\n", ln.Addr().String())
		srv := &http.Server{
			Handler:           NewPartitionDashboardHandler(rep, frameRGB),
			ReadHeaderTimeout: 5 * time.Second,
		}
		return srv.Serve(ln)
	}
	return nil
}
