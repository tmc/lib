//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalineinfo"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/cuptipcsampling"
)

// TestServeIKETPCSampleStallAttribution runs a prefill and a decode step
// with IKET sub-stages under CUPTI PC sampling, joins the samples onto the
// steps' IKET spans, and writes the trace to LLAMA_SERVE_PCSAMPLE_OUT as
// JSONL. It runs only when that variable is set. LLAMA_SERVE_PCSAMPLE_PERIOD
// sets the sampling period exponent (default 12).
//
// The attribution is of a second compilation of the step's module: the
// same source and options, which NVRTC compiles to the same image. The test
// checks that by CUPTI's CRC of the image against the CRC every serve
// kernel's PCs carry, so the module that ran is the module disassembled.
func TestServeIKETPCSampleStallAttribution(t *testing.T) {
	out := os.Getenv("LLAMA_SERVE_PCSAMPLE_OUT")
	if out == "" {
		t.Skip("LLAMA_SERVE_PCSAMPLE_OUT not set")
	}
	period := uint32(12)
	if v := os.Getenv("LLAMA_SERVE_PCSAMPLE_PERIOD"); v != "" {
		n, err := strconv.ParseUint(v, 10, 32)
		if err != nil {
			t.Fatalf("LLAMA_SERVE_PCSAMPLE_PERIOD: %v", err)
		}
		period = uint32(n)
	}
	settings := *defaultServeSettingsSnapshot()
	settings.Tracing.IKETEnabled = true
	settings.Tracing.IKETOTLPOut = t.TempDir() + "/unused.jsonl"
	settings.Tracing.IKETSubStages = true
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	checkServePhysicalLinesSameCode(t, dev)
	t.Setenv("LLAMA_INFER_SERVE_PHYSICAL_LINES", "1")
	src := serveCompileSource()
	step, err := newServeStepWithSettings(dev, tracker, weights, cfg, 4, &settings)
	if err != nil {
		t.Fatalf("newServeStep: %v", err)
	}
	defer step.close()
	if step.iket == nil || !step.iket.subStages {
		t.Fatal("fixture did not enable IKET substages")
	}
	tsBracket, err := newServeTimestampBracket(dev, step.arena)
	if err != nil {
		t.Fatalf("newServeTimestampBracket: %v", err)
	}
	defer tsBracket.close()
	cal, err := calibrateDeviceGlobaltimer(dev, step.stream, tsBracket)
	if err != nil {
		t.Fatalf("calibrateDeviceGlobaltimer: %v", err)
	}

	resolver, crc := serveLineResolver(t, src, func() ([]byte, string, error) {
		cm, err := compileServeKernels(dev, false)
		if err != nil {
			return nil, "", err
		}
		return cm.CUBIN(), cm.PTX(), nil
	})

	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer cuCtx.Release()
	inv, err := serveStallReasons(cuCtx.Raw())
	if err != nil {
		t.Fatalf("stall reasons: %v", err)
	}

	type phase struct {
		name  string
		rows  []serveRow
		outs  []int
		trace string
	}
	prefill := make([]serveRow, 16)
	for i := range prefill {
		prefill[i] = serveRow{token: int32(10 + i), slot: 0, pos: i}
	}
	phases := []phase{
		{"prefill", prefill, []int{15}, "llama_serve_prefill_step"},
		{"decode", []serveRow{{token: 42, slot: 0, pos: 16}}, []int{0}, "llama_serve_decode_step"},
	}
	traceID := deriveServeHexID("llama-infer-pcsample:"+time.Now().Format(time.RFC3339Nano), 16)
	var spans []cudaotlp.Span
	pcfg := servePCSamplingConfig(len(inv.Reasons), period)
	for _, r := range inv.Reasons {
		pcfg.ReasonIDs = append(pcfg.ReasonIDs, r.Index)
	}
	report, err := cuptipcsampling.CapturePhase(context.Background(), cuCtx.Raw(),
		cuptipcsampling.PhaseConfig{
			Config: pcfg,
			Limits: cuptipcsampling.PhaseLimits{MaxBatches: 1 << 12, DrainTimeout: 30 * time.Second, PollInterval: 5 * time.Millisecond},
		},
		cuCtx.Synchronize,
		func(context.Context) error {
			for i, ph := range phases {
				sh, err := step.layout(ph.rows, ph.outs)
				if err != nil {
					return err
				}
				if _, err := step.run(context.Background(), ph.rows, ph.outs); err != nil {
					return err
				}
				tr, err := step.drainIKET(ph.trace)
				if err != nil {
					return err
				}
				s, _, err := step.stepHierarchyToOTLP(sh, tr, &ServeStepOTLPOptions{
					TraceID: traceID, SessionSpanID: "00f067aa0ba90200", StepIndex: i,
					Phase: ph.name, BatchRows: len(ph.rows), Calibration: cal,
				})
				if err != nil {
					return err
				}
				spans = append(spans, s...)
			}
			return nil
		})
	if err == nil {
		err = errors.Join(report.WorkloadErr, report.ConsumerErr)
	}
	if err != nil {
		t.Fatalf("capture: %v", err)
	}
	t.Logf("pc sampling: period 2^%d, %d batches, %d samples, %d dropped, %d PC records remaining, drain limited %t, hardware full %t",
		period, len(report.Batches), report.TotalSamples, report.DroppedSamples, report.RemainingPCs, report.DrainLimited, report.HardwareFull)
	if report.DrainLimited || report.HardwareFull {
		t.Fatalf("sampling lost records (drain limited %t, hardware full %t); raise LLAMA_SERVE_PCSAMPLE_PERIOD above %d", report.DrainLimited, report.HardwareFull, period)
	}

	samples, stats := servePCSampleLines(report.Batches, inv, resolver, crc)
	t.Logf("serve PCs: %d samples, %d resolved to %s, %d in images with another CRC", stats.serve, stats.resolved, serveSourceName, stats.foreignCRC)
	if stats.foreignCRC > 0 {
		t.Fatalf("%d serve kernel samples carry a CRC other than the disassembled image's %#x: the module that ran is not the one attributed", stats.foreignCRC, crc)
	}
	if stats.serve == 0 || stats.resolved != stats.serve {
		t.Fatalf("%d of %d serve kernel samples resolved to a line", stats.resolved, stats.serve)
	}

	joined, err := attachServePCSamples(spans, src, samples)
	if err != nil {
		t.Fatalf("attach: %v", err)
	}
	t.Logf("joined %d samples onto %d spans; %d in kernels with no span (cuBLASLt)", joined.Samples, joined.Spans, joined.Unmatched)

	for _, want := range []struct{ kernel, stage string }{
		{"ServeRMSNorm", "rmsnorm.load_sum_sq"},
		{step.attentionKernelName(), "decode_attn.kv_loop_softmax"},
	} {
		var found bool
		for _, sp := range spans {
			a := sp.Attrs
			if a["span_kind"] != cudaotlp.SpanKindIKETStage || a["kernel_name"] != want.kernel || a["stage_name"] != want.stage {
				continue
			}
			found = true
			n, _ := a["pcsamp.total_samples"].(int64)
			reason, _ := a["pcsamp.top_stall_reason"].(string)
			if n == 0 || reason == "" {
				t.Errorf("%s %s: pcsamp.total_samples %v, top_stall_reason %q", want.kernel, want.stage, a["pcsamp.total_samples"], reason)
			} else {
				t.Logf("%s %s: %d samples, top %s %.1f%%, line %v", want.kernel, want.stage, n, reason, a["pcsamp.top_stall_pct"], a["pcsamp.top_source_line"])
			}
			break
		}
		if !found {
			t.Errorf("no %s stage span in %s", want.stage, want.kernel)
		}
	}
	checkServePCSamplePartition(t, spans)

	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaotlp.WriteSpansJSONL(f, spans); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote %d spans to %s", len(spans), out)
}

// checkServePhysicalLinesSameCode checks that blanking serve.cu's #line
// directive changes line information only: the IKET module compiled from
// either text disassembles, without line comments, to the same instructions.
func checkServePhysicalLinesSameCode(t *testing.T, dev *cuda.Device) {
	t.Helper()
	var sass [2][]byte
	for i, physical := range []string{"", "1"} {
		t.Setenv("LLAMA_INFER_SERVE_PHYSICAL_LINES", physical)
		cm, err := compileServeKernels(dev, false)
		if err != nil {
			t.Fatalf("compile serve.cu (physical lines %q): %v", physical, err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		res, err := cudasass.Disassembler{TempDir: t.TempDir()}.Disassemble(ctx, cm.CUBIN(), cudasass.Options{PrintCode: true})
		cancel()
		if err != nil {
			t.Fatalf("nvdisasm: %v", err)
		}
		sass[i] = res.Stdout
	}
	if !bytes.Equal(sass[0], sass[1]) {
		t.Fatalf("serve.cu compiles to different code without #line (%d and %d bytes of SASS)", len(sass[0]), len(sass[1]))
	}
	t.Logf("serve.cu with and without #line: identical SASS (%d bytes)", len(sass[0]))
}

// attentionKernelName names the decode attention kernel the step launches.
func (s *serveStep) attentionKernelName() string {
	if s.attention == s.k.Attention4 {
		return "ServeAttention4"
	}
	return "ServeAttention8"
}

// checkServePCSamplePartition checks that every kernel span's samples are
// its stages' samples plus its unstaged ones: no sample is counted twice or
// lost between the levels.
func checkServePCSamplePartition(t *testing.T, spans []cudaotlp.Span) {
	t.Helper()
	type key struct{ parent, stage string }
	stageTotals := make(map[key]int64)
	for _, sp := range spans {
		a := sp.Attrs
		if a["span_kind"] != cudaotlp.SpanKindIKETStage || a["iket_depth"] != 0 {
			continue
		}
		if n, ok := a["pcsamp.total_samples"].(int64); ok {
			stageTotals[key{sp.ParentID, a["stage_name"].(string)}] = n
		}
	}
	for _, sp := range spans {
		a := sp.Attrs
		total, ok := a["pcsamp.total_samples"].(int64)
		if a["span_kind"] != cudaotlp.SpanKindKernel || !ok {
			continue
		}
		sum, _ := a["pcsamp.unstaged_samples"].(int64)
		for k, n := range stageTotals {
			if k.parent == sp.SpanID {
				sum += n
			}
		}
		if sum != total {
			t.Errorf("%s: %d samples, stages and unstaged sum to %d", sp.Name, total, sum)
		}
	}
}

// serveLineResolver compiles serve.cu as the step does, disassembles the
// image, and returns a resolver from its PCs to lines of src with the
// image's CUPTI CRC.
func serveLineResolver(t *testing.T, src string, compile func() ([]byte, string, error)) (*cudalineinfo.Resolver, uint64) {
	t.Helper()
	cubin, ptx, err := compile()
	if err != nil {
		t.Fatalf("compile serve.cu: %v", err)
	}
	id, err := cuptipcsampling.IdentifyCubin(cubin, len(cubin))
	if err != nil {
		t.Fatalf("identify cubin: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	res, err := cudasass.Disassembler{TempDir: t.TempDir()}.Disassemble(ctx, cubin, cudasass.Options{PrintCode: true, SourceLines: true})
	if err != nil {
		t.Fatalf("nvdisasm: %v", err)
	}
	dis, err := cudasass.ParseString(string(res.Stdout))
	if err != nil {
		t.Fatalf("parse disassembly: %v", err)
	}
	var kernels []string
	typ := reflect.TypeFor[serveKernels]()
	for i := range typ.NumField() {
		if name := typ.Field(i).Tag.Get("cuda"); name != "" {
			kernels = append(kernels, name)
		}
	}
	unit := cudalineinfo.Unit{Name: strings.TrimSuffix(serveSourceName, ".cu"), Source: src, Kernels: kernels}
	r, err := cudalineinfo.NewResolver(cudalineinfo.Attribute(unit, ptx, dis), cubin)
	if err != nil {
		t.Fatalf("resolver: %v", err)
	}
	r.CRC = id.CRC
	return r, id.CRC
}

type servePCSampleStats struct {
	serve, resolved, foreignCRC uint64
}

// servePCSampleLines resolves the samples of batches to lines. Serve
// kernels are those whose names start with "Serve"; their samples are
// counted in stats.
func servePCSampleLines(batches []cuptipcsampling.Batch, inv cuptipcsampling.ReasonInventory, r *cudalineinfo.Resolver, crc uint64) ([]cudaotlp.PCSampleLine, servePCSampleStats) {
	var out []cudaotlp.PCSampleLine
	var stats servePCSampleStats
	for _, b := range batches {
		if !b.Valid {
			continue
		}
		for _, pc := range b.PCs {
			s := cudaotlp.PCSampleLine{Function: pc.Name, Reasons: make(map[string]uint64)}
			for _, rs := range pc.Reasons {
				name := inv.Lookup(rs.Index)
				s.Reasons[name] += uint64(rs.Samples)
				if !strings.HasSuffix(strings.ToLower(name), "_not_issued") {
					s.Samples += uint64(rs.Samples)
				}
			}
			if s.Samples == 0 {
				continue
			}
			loc := r.ResolvePC(cuptipcsampling.ModuleID{CRC: pc.CRC}, pc.Name, pc.Offset)
			if loc.Resolved {
				s.File, s.Line = loc.SourceFile, int(loc.SourceLine)
				for _, in := range loc.InlinedAt {
					s.InlinedAt = append(s.InlinedAt, cudaotlp.SourceLine{File: in.File, Line: in.Line})
				}
			}
			if strings.HasPrefix(pc.Name, "Serve") {
				stats.serve += s.Samples
				if pc.CRC != crc {
					stats.foreignCRC += s.Samples
				}
				if loc.Resolved && strings.HasSuffix(s.File, serveSourceName) {
					stats.resolved += s.Samples
				}
			}
			out = append(out, s)
		}
	}
	return out, stats
}

// serveStallReasons reads the native reason inventory, which is readable
// only while sampling is enabled on the context.
func serveStallReasons(cuCtx driver.Context) (inv cuptipcsampling.ReasonInventory, err error) {
	disable, err := cuptipcsampling.Enable(cuCtx)
	if disable != nil {
		defer func() { err = errors.Join(err, disable()) }()
	}
	if err != nil {
		return inv, err
	}
	return cuptipcsampling.StallReasons(cuCtx, 1<<10)
}

// servePCSamplingConfig sizes the collector as examples/nvidia/laya-infer
// does for a whole request: two output buffers of 64 bytes per PC plus 8 per
// reason, for every serve kernel and every cuBLASLt kernel a step runs.
func servePCSamplingConfig(reasons int, period uint32) cuptipcsampling.Config {
	const outputBytes = 8 << 20
	stride := uint64(64) + uint64(reasons)*8
	capacity := min((outputBytes/2-80)/stride, 1<<14)
	return cuptipcsampling.Config{
		Period:            period,
		WorkerSleepMS:     5,
		MaxReasons:        reasons,
		ScratchBytes:      32 << 20,
		HardwareBytes:     32 << 20,
		MaxNativeBytes:    128 << 20,
		PCsPerBuffer:      int(capacity),
		MaxOutputBytes:    outputBytes,
		MaxReads:          1 << 14,
		MaxNames:          1 << 16,
		MaxNameBytes:      256,
		MaxTotalNameBytes: 1 << 16 * 256,
	}
}
