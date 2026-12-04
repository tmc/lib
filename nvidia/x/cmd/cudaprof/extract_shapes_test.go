package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestExtractShapesAggregationAndSorting(t *testing.T) {
	cfgA := &LaunchConfig{Grid: [3]uint32{8, 1, 1}, Block: [3]uint32{128, 1, 1}, SharedMemory: 0}
	cfgB := &LaunchConfig{Grid: [3]uint32{16, 1, 1}, Block: [3]uint32{128, 1, 1}, SharedMemory: 4096}
	cfgC := &LaunchConfig{Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{256, 1, 1}, SharedMemory: 0}

	recs := []rec{
		// gemm_f16 shape A: two launches, 100 + 200 = 300ns
		{subtype: "kernel", name: "cutlass_gemm_f16", start: 1000, end: 1100, config: cfgA},
		{subtype: "kernel", name: "cutlass_gemm_f16", start: 1200, end: 1400, config: cfgA},
		// gemm_f16 shape B (different grid & dynamic_smem): 1 launch, 500ns
		{subtype: "kernel", name: "cutlass_gemm_f16", start: 1500, end: 2000, config: cfgB},
		// rms_norm shape C: 1 launch, 100ns
		{subtype: "kernel", name: "rms_norm_kernel", start: 2100, end: 2200, config: cfgC},
		// memcpy should be excluded from shapes
		{subtype: "memcpy", name: "HtoD", start: 2300, end: 2400, bytes: 1024},
	}
	cap := compareCapture(recs, completeStatus())

	report, err := extractShapesFromCapture(cap, extractShapesOptions{top: 0, format: "json"})
	if err != nil {
		t.Fatalf("extractShapesFromCapture: %v", err)
	}
	if report.Schema != "cudaprof-shapes/v1" {
		t.Errorf("schema = %q, want cudaprof-shapes/v1", report.Schema)
	}
	if report.TotalKernels != 4 {
		t.Errorf("total_kernels = %d, want 4", report.TotalKernels)
	}
	if report.TotalShapes != 3 {
		t.Errorf("total_shapes = %d, want 3", report.TotalShapes)
	}
	if report.TotalExclusiveNS != 900 {
		t.Errorf("total_exclusive_ns = %d, want 900", report.TotalExclusiveNS)
	}
	if len(report.Shapes) != 3 {
		t.Fatalf("len(shapes) = %d, want 3", len(report.Shapes))
	}

	// Shape 0: cutlass_gemm_f16 cfgB (500ns)
	s0 := report.Shapes[0]
	if s0.Kernel != "cutlass_gemm_f16" || s0.Family != "gemm" || s0.Grid != [3]int{16, 1, 1} || s0.DynamicSmem != 4096 || s0.Launches != 1 || s0.ExclusiveNS != 500 || s0.MeanNS != 500 {
		t.Errorf("shapes[0] = %+v, unexpected", s0)
	}
	// Shape 1: cutlass_gemm_f16 cfgA (300ns, 2 launches, mean 150ns)
	s1 := report.Shapes[1]
	if s1.Kernel != "cutlass_gemm_f16" || s1.Family != "gemm" || s1.Grid != [3]int{8, 1, 1} || s1.DynamicSmem != 0 || s1.Launches != 2 || s1.ExclusiveNS != 300 || s1.MeanNS != 150 {
		t.Errorf("shapes[1] = %+v, unexpected", s1)
	}
	// Shape 2: rms_norm_kernel cfgC (100ns)
	s2 := report.Shapes[2]
	if s2.Kernel != "rms_norm_kernel" || s2.Family != "layernorm" || s2.Launches != 1 || s2.ExclusiveNS != 100 {
		t.Errorf("shapes[2] = %+v, unexpected", s2)
	}

	// Verify -top 2 truncates shapes while preserving total_shapes.
	top2, err := extractShapesFromCapture(cap, extractShapesOptions{top: 2, format: "json"})
	if err != nil {
		t.Fatalf("extractShapesFromCapture(-top 2): %v", err)
	}
	if top2.TotalShapes != 3 || len(top2.Shapes) != 2 {
		t.Errorf("top 2: total_shapes=%d len(shapes)=%d, want 3 and 2", top2.TotalShapes, len(top2.Shapes))
	}
}

func syntheticCubinWithFrame(kernel string, textBytes, sharedBytes, regCount, frameBytes int) []byte {
	type sec struct {
		name string
		typ  elf.SectionType
		data []byte
	}
	strtab := append([]byte{0}, append([]byte(kernel), 0)...)
	symtab := make([]byte, 2*24)
	binary.LittleEndian.PutUint32(symtab[24:28], 1)
	symtab[24+4] = byte(elf.STT_FUNC)

	var nvinfo bytes.Buffer
	regRec := make([]byte, 12)
	regRec[0] = elfinspect.FormatSVal
	regRec[1] = elfinspect.AttrRegCount
	binary.LittleEndian.PutUint16(regRec[2:4], 8)
	binary.LittleEndian.PutUint32(regRec[4:8], 1)
	binary.LittleEndian.PutUint32(regRec[8:12], uint32(regCount))
	nvinfo.Write(regRec)

	frameRec := make([]byte, 12)
	frameRec[0] = elfinspect.FormatSVal
	frameRec[1] = elfinspect.AttrFrameSize
	binary.LittleEndian.PutUint16(frameRec[2:4], 8)
	binary.LittleEndian.PutUint32(frameRec[4:8], 1)
	binary.LittleEndian.PutUint32(frameRec[8:12], uint32(frameBytes))
	nvinfo.Write(frameRec)

	secs := []sec{
		{typ: elf.SHT_NULL},
		{name: ".shstrtab", typ: elf.SHT_STRTAB},
		{name: ".strtab", typ: elf.SHT_STRTAB, data: strtab},
		{name: ".symtab", typ: elf.SHT_SYMTAB, data: symtab},
		{name: ".text." + kernel, typ: elf.SHT_PROGBITS, data: make([]byte, textBytes)},
		{name: ".nv.shared." + kernel, typ: elf.SHT_PROGBITS, data: make([]byte, sharedBytes)},
		{name: ".nv.info", typ: elf.SHT_PROGBITS, data: nvinfo.Bytes()},
	}

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOff := make([]uint32, len(secs))
	for i := 1; i < len(secs); i++ {
		nameOff[i] = uint32(shstr.Len())
		shstr.WriteString(secs[i].name + "\x00")
	}
	secs[1].data = shstr.Bytes()

	b := make([]byte, 64)
	copy(b, elf.ELFMAG)
	b[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	b[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	b[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	b[elf.EI_OSABI] = 0x33
	b[elf.EI_ABIVERSION] = 7
	binary.LittleEndian.PutUint16(b[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(b[18:20], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(b[20:24], 1)
	binary.LittleEndian.PutUint16(b[52:54], 64)
	binary.LittleEndian.PutUint16(b[58:60], 64)
	binary.LittleEndian.PutUint16(b[60:62], uint16(len(secs)))
	binary.LittleEndian.PutUint16(b[62:64], 1)

	shoff := uint64(64)
	dataOff := shoff + uint64(len(secs)*64)
	binary.LittleEndian.PutUint64(b[40:48], shoff)

	shdrs := make([]byte, len(secs)*64)
	var dataBuf bytes.Buffer
	for i, s := range secs {
		off := i * 64
		binary.LittleEndian.PutUint32(shdrs[off:off+4], nameOff[i])
		binary.LittleEndian.PutUint32(shdrs[off+4:off+8], uint32(s.typ))
		if len(s.data) > 0 {
			binary.LittleEndian.PutUint64(shdrs[off+24:off+32], dataOff+uint64(dataBuf.Len()))
			binary.LittleEndian.PutUint64(shdrs[off+32:off+40], uint64(len(s.data)))
			dataBuf.Write(s.data)
		}
		if s.typ == elf.SHT_SYMTAB {
			binary.LittleEndian.PutUint32(shdrs[off+40:off+44], 2) // link to .strtab
			binary.LittleEndian.PutUint64(shdrs[off+56:off+64], 24)
		}
	}
	b = append(b, shdrs...)
	b = append(b, dataBuf.Bytes()...)
	return b
}

func TestExtractShapesGraphAndELFAndPythonStacks(t *testing.T) {
	const (
		pid        = 4242
		generation = uint64(1)
	)
	jb := newJournalBuilder()
	sessionID := hex.EncodeToString(jb.session[:])

	// External correlation for correlation 1 -> python stack 77.
	jb.append(wire.KindExternal, map[string]any{
		"kind":          "external",
		"external_kind": uint32(cupti.ExternalCorrelationKindCustom2),
		"external_id":   uint64(77),
		"correlation":   uint32(1),
	})
	// Graph-captured kernel with module 5 and correlation 1.
	jb.append(wire.KindActivity, map[string]any{
		"kind":                  "activity",
		"subtype":               "kernel",
		"name":                  "flash_attention_fwd",
		"valid":                 true,
		"start":                 uint64(1000),
		"end":                   uint64(1600),
		"stream":                uint32(1),
		"graph_id":              uint32(9),
		"graph_node_id":         uint64(123),
		"module_id":             uint32(5),
		"correlation":           uint32(1),
		"grid_x":                uint32(32),
		"grid_y":                uint32(4),
		"grid_z":                uint32(1),
		"block_x":               uint32(128),
		"block_y":               uint32(1),
		"block_z":               uint32(1),
		"dynamic_shared_memory": uint32(16384),
	})
	// Non-graph kernel without cubin or python stack.
	jb.append(wire.KindActivity, map[string]any{
		"kind":        "activity",
		"subtype":     "kernel",
		"name":        "add_residual",
		"valid":       true,
		"start":       uint64(2000),
		"end":         uint64(2400),
		"stream":      uint32(1),
		"correlation": uint32(2),
		"grid_x":      uint32(16),
		"grid_y":      uint32(1),
		"grid_z":      uint32(1),
		"block_x":     uint32(256),
		"block_y":     uint32(1),
		"block_z":     uint32(1),
	})

	var stackBuf bytes.Buffer
	sr := cudaprof.StackRecord{
		Version:      1,
		Process:      "worker-0",
		PID:          pid,
		Session:      sessionID,
		Generation:   generation,
		Language:     "python",
		Attribution:  "submission",
		ExternalKind: uint32(cupti.ExternalCorrelationKindCustom2),
		ExternalID:   77,
		Status:       "attached",
		Frames: []cudaprof.StackFrame{
			{Function: "forward", File: "sglang/srt/layers/attention.py", Line: 214},
			{Function: "decode_step", File: "sglang/srt/model_runner.py", Line: 88},
		},
	}
	if err := cudaprof.NewJournal(&stackBuf, cudaprof.StackLimits{}).Record(sr); err != nil {
		t.Fatalf("record stack: %v", err)
	}

	cubin := syntheticCubinWithFrame("flash_attention_fwd", 4096, 2048, 96, 128)
	cap := testCapture(map[string][]byte{
		"capture.journal":     jb.finalize(),
		"stacks-python.jsonl": stackBuf.Bytes(),
		"mod5.cubin":          cubin,
	}, completeStatus())
	cap.Modules = []cudaprof.Module{
		{DriverID: 5, Code: cudaprof.CodeFiles{CUBIN: "mod5.cubin"}},
	}

	report, err := extractShapesFromCapture(cap, extractShapesOptions{top: 10, format: "json"})
	if err != nil {
		t.Fatalf("extractShapesFromCapture: %v", err)
	}
	if len(report.Shapes) != 2 {
		t.Fatalf("len(shapes) = %d, want 2", len(report.Shapes))
	}

	s0 := report.Shapes[0]
	if s0.Kernel != "flash_attention_fwd" {
		t.Fatalf("shapes[0].kernel = %q, want flash_attention_fwd", s0.Kernel)
	}
	if s0.Family != "attention" {
		t.Errorf("shapes[0].family = %q, want attention", s0.Family)
	}
	if !s0.GraphCaptured {
		t.Errorf("shapes[0].graph_captured = false, want true")
	}
	if s0.PythonCaller != "sglang/srt/layers/attention.py:214" {
		t.Errorf("shapes[0].python_caller = %q, want sglang/srt/layers/attention.py:214", s0.PythonCaller)
	}
	if s0.HostCaller != "sglang/srt/layers/attention.py:214" {
		t.Errorf("shapes[0].host_caller = %q, want sglang/srt/layers/attention.py:214", s0.HostCaller)
	}
	if s0.Regs == nil || *s0.Regs != 96 {
		t.Errorf("shapes[0].regs = %v, want 96", s0.Regs)
	}
	if s0.StaticSmemBytes == nil || *s0.StaticSmemBytes != 2048 {
		t.Errorf("shapes[0].static_smem_bytes = %v, want 2048", s0.StaticSmemBytes)
	}
	if s0.TextBytes == nil || *s0.TextBytes != 4096 {
		t.Errorf("shapes[0].text_bytes = %v, want 4096", s0.TextBytes)
	}
	if s0.FrameBytes == nil || *s0.FrameBytes != 128 {
		t.Errorf("shapes[0].frame_bytes = %v, want 128", s0.FrameBytes)
	}

	s1 := report.Shapes[1]
	if s1.Kernel != "add_residual" || s1.GraphCaptured {
		t.Errorf("shapes[1] = %+v, want add_residual with graph_captured=false", s1)
	}
	if s1.PythonCaller != "" || s1.Regs != nil || s1.TextBytes != nil {
		t.Errorf("shapes[1] unexpectedly populated optional metadata: %+v", s1)
	}
}

func TestExtractShapesCLIOutputAndTable(t *testing.T) {
	cfg := &LaunchConfig{Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, SharedMemory: 512}
	cap := compareCapture([]rec{
		{subtype: "kernel", name: "nvjet_tst_128x128", start: 100, end: 500, graphID: 3, config: cfg},
	}, completeStatus())

	dir := t.TempDir()
	capPath := filepath.Join(dir, "sample.pprof")
	f, err := os.Create(capPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	// Write JSON to -o file.
	outJSON := filepath.Join(dir, "shapes.json")
	var stdout bytes.Buffer
	if err := runExtractShapesCommand([]string{"-top", "5", "-o", outJSON, capPath}, &stdout); err != nil {
		t.Fatalf("runExtractShapesCommand(-o): %v", err)
	}
	if stdout.Len() != 0 {
		t.Errorf("expected empty stdout with -o, got %q", stdout.String())
	}
	raw, err := os.ReadFile(outJSON)
	if err != nil {
		t.Fatalf("read shapes.json: %v", err)
	}
	var got ExtractShapesReport
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("unmarshal shapes.json: %v", err)
	}
	if got.Schema != "cudaprof-shapes/v1" || len(got.Shapes) != 1 || got.Shapes[0].Family != "gemm" || !got.Shapes[0].GraphCaptured {
		t.Errorf("unexpected JSON output: %+v", got)
	}

	// Emit table format to stdout.
	stdout.Reset()
	if err := runExtractShapesCommand([]string{"-format", "table", capPath}, &stdout); err != nil {
		t.Fatalf("runExtractShapesCommand(-format table): %v", err)
	}
	table := stdout.String()
	for _, want := range []string{"KERNEL", "FAMILY", "nvjet_tst_128x128", "gemm", "4x1x1", "128x1x1", "512", "yes"} {
		if !strings.Contains(table, want) {
			t.Errorf("table output missing %q:\n%s", want, table)
		}
	}

	// Invalid flags.
	if err := runExtractShapesCommand([]string{"-format", "xml", capPath}, &stdout); err == nil {
		t.Error("expected error for invalid -format")
	}
	if err := runExtractShapesCommand([]string{"-top", "-1", capPath}, &stdout); err == nil {
		t.Error("expected error for negative -top")
	}
}

func TestExtractShapesRealCaptureSmoke(t *testing.T) {
	realCapture := os.Getenv("CUDAPROF_REAL_CAPTURE")
	if realCapture == "" {
		t.Skip("set CUDAPROF_REAL_CAPTURE to run real capture smoke test")
	}
	if _, err := os.Stat(realCapture); err != nil {
		t.Skipf("real capture fixture not present: %v", err)
	}
	var jsonBuf bytes.Buffer
	if err := runExtractShapesCommand([]string{"-top", "10", "-format", "json", realCapture}, &jsonBuf); err != nil {
		t.Fatalf("extract-shapes json on %s: %v", realCapture, err)
	}
	var report ExtractShapesReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal real capture shapes json: %v", err)
	}
	if report.Schema != "cudaprof-shapes/v1" {
		t.Errorf("schema = %q, want cudaprof-shapes/v1", report.Schema)
	}
	if report.TotalKernels == 0 || report.TotalShapes == 0 || len(report.Shapes) == 0 {
		t.Fatalf("expected non-empty shapes from real capture, got %+v", report)
	}
	for i := 1; i < len(report.Shapes); i++ {
		if report.Shapes[i].ExclusiveNS > report.Shapes[i-1].ExclusiveNS {
			t.Errorf("shapes not sorted by exclusive_ns desc at index %d: %d > %d",
				i, report.Shapes[i].ExclusiveNS, report.Shapes[i-1].ExclusiveNS)
		}
	}

	var tableBuf bytes.Buffer
	if err := runExtractShapesCommand([]string{"-top", "5", "-format", "table", realCapture}, &tableBuf); err != nil {
		t.Fatalf("extract-shapes table on %s: %v", realCapture, err)
	}
	if !strings.Contains(tableBuf.String(), "KERNEL") {
		t.Errorf("table output missing header:\n%s", tableBuf.String())
	}
}

func TestExtractShapesWindowAndRankFilters(t *testing.T) {
	// Build a multi-process capture with TP0 (pid 4100) and TP1 (pid 4101),
	// each running warmup kernels (1000..1500) and steady-state kernels (3000..4000).
	buildRankJournal := func(pid uint64, steadyKernel string, gridX uint32) []byte {
		b := newProcessJournalBuilder(pid, 1)
		// Warmup kernel outside steady window.
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "warmup_init_kernel", "start": uint64(1000), "end": uint64(1500),
			"stream": uint32(1), "grid_x": uint32(2), "grid_y": uint32(1), "grid_z": uint32(1),
			"block_x": uint32(64), "block_y": uint32(1), "block_z": uint32(1),
		})
		// Steady-state kernel inside [2500, 4500].
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": steadyKernel, "start": uint64(3000), "end": uint64(3800),
			"stream": uint32(1), "grid_x": gridX, "grid_y": uint32(1), "grid_z": uint32(1),
			"block_x": uint32(128), "block_y": uint32(1), "block_z": uint32(1),
			"dynamic_shared_memory": uint32(4096),
		})
		return b.finalize()
	}

	status := map[string]any{
		"status":       "complete",
		"complete":     true,
		"journal_mode": "cdw1",
		"capability":   map[string]any{"clocks_unified": true},
		"process_completeness": map[string]any{
			"generations": []map[string]any{
				{"process": 4100, "generation": 1, "role": "child", "selected": true, "command": "sglang::scheduler_TP0"},
				{"process": 4101, "generation": 1, "role": "child", "selected": true, "command": "sglang::scheduler_TP1"},
			},
		},
	}
	cap := testCapture(map[string][]byte{
		"worker-process-4100-1-capture.journal": buildRankJournal(4100, "moe_fused_gemm_tp0", 32),
		"worker-process-4101-1-capture.journal": buildRankJournal(4101, "moe_fused_gemm_tp1", 64),
	}, status)

	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp2.pprof")
	f, err := os.Create(capPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("steady 2500 4500\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Named -window + -window-file + -rank + -rank-pattern.
	var buf bytes.Buffer
	if err := runExtractShapesCommand([]string{
		"-window", "steady",
		"-window-file", winFile,
		"-rank", "TP1",
		"-rank-pattern", `TP\d+`,
		capPath,
	}, &buf); err != nil {
		t.Fatalf("extract-shapes -window steady -rank TP1: %v", err)
	}
	var rep ExtractShapesReport
	if err := json.Unmarshal(buf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if rep.Rank != "TP1" || rep.Process != 4101 {
		t.Errorf("rank/process = (%q, %d), want (TP1, 4101)", rep.Rank, rep.Process)
	}
	if rep.Window != "steady" || rep.WindowNanos != 2000 || rep.WindowCount != 1 {
		t.Errorf("window = (%q, %d, %d), want (steady, 2000, 1)", rep.Window, rep.WindowNanos, rep.WindowCount)
	}
	if rep.TotalKernels != 1 || rep.TotalShapes != 1 || len(rep.Shapes) != 1 {
		t.Fatalf("expected 1 filtered kernel/shape, got %+v", rep)
	}
	s := rep.Shapes[0]
	if s.Kernel != "moe_fused_gemm_tp1" || s.Grid != [3]int{64, 1, 1} || s.Block != [3]int{128, 1, 1} || s.DynamicSmem != 4096 {
		t.Errorf("unexpected shape: %+v", s)
	}
	// Verify no fabricated MoE scalar args appear in JSON.
	raw := buf.String()
	for _, forbidden := range []string{`"top_k"`, `"num_experts"`, `"moe_m"`} {
		if strings.Contains(raw, forbidden) {
			t.Errorf("JSON output must not fabricate MoE scalar field %s", forbidden)
		}
	}

	// 2. Numeric START:END -window + -process PID.
	buf.Reset()
	if err := runExtractShapesCommand([]string{
		"-window", "2500:4500",
		"-process", "4100",
		capPath,
	}, &buf); err != nil {
		t.Fatalf("extract-shapes -window 2500:4500 -process 4100: %v", err)
	}
	var rep2 ExtractShapesReport
	if err := json.Unmarshal(buf.Bytes(), &rep2); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if rep2.Process != 4100 || len(rep2.Shapes) != 1 || rep2.Shapes[0].Kernel != "moe_fused_gemm_tp0" || rep2.Shapes[0].Grid != [3]int{32, 1, 1} {
		t.Errorf("unexpected -process 4100 output: %+v", rep2)
	}

	// 3. Invalid combinations fail cleanly.
	if err := runExtractShapesCommand([]string{"-process", "4100", "-rank", "TP0", capPath}, &buf); err == nil {
		t.Error("expected error combining -process and -rank")
	}
	if err := runExtractShapesCommand([]string{"-rank", "TP9", capPath}, &buf); err == nil {
		t.Error("expected error for unmatched -rank TP9")
	}
	if err := runExtractShapesCommand([]string{"-window", "5000:4000", capPath}, &buf); err == nil {
		t.Error("expected error for inverted -window")
	}
}

func TestExtractShapesBatchMHistogram(t *testing.T) {
	jb := newJournalBuilder()
	type stepSpec struct {
		start  uint64
		marker string
	}
	specs := []stepSpec{
		// Warmup step outside [2000, 9000] window.
		{500, "sglang:tp_worker.forward_batch_generation mode=extend bs=1 num_tokens=256 cuda_graph=false"},
		// Steady steps inside [2000, 9000].
		{2500, "sglang:tp_worker.forward_batch_generation mode=decode bs=8 num_tokens=8 cuda_graph=true"},
		{4500, "sglang:tp_worker.forward_batch_generation mode=decode bs=32 num_tokens=32 cuda_graph=true"},
		{6500, "sglang:tp_worker.forward_batch_generation mode=decode bs=8 num_tokens=8 cuda_graph=true"},
		// Unannotated step (no token count).
		{8000, "decode_step_unannotated"},
	}
	for i, sp := range specs {
		corr := uint32(i + 1)
		jb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true,
			"marker_flags": uint32(timeline.MarkerStart), "name": sp.marker,
			"start": sp.start - 50, "end": sp.start - 50,
			"marker_id": uint32(i + 1), "thread": uint32(7),
		})
		jb.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "cbid": uint32(cupti.DriverCBIDCuGraphLaunch),
			"start": sp.start - 20, "end": sp.start - 10,
			"correlation": corr, "thread": uint32(7),
		})
		jb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true,
			"start": sp.start, "end": sp.start + 400,
			"graph_id": uint32(1), "correlation": corr, "device": uint32(0),
		})
		jb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "moe_gemm_bf16", "start": sp.start + 10, "end": sp.start + 350,
			"stream": uint32(1), "graph_id": uint32(1), "correlation": corr,
			"grid_x": uint32(32), "grid_y": uint32(1), "grid_z": uint32(1),
			"block_x": uint32(128), "block_y": uint32(1), "block_z": uint32(1),
		})
		jb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true,
			"marker_flags": uint32(timeline.MarkerEnd), "name": sp.marker,
			"start": sp.start + 50, "end": sp.start + 50,
			"marker_id": uint32(i + 1), "thread": uint32(7),
		})
	}

	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	cap := testCapture(map[string][]byte{"capture.journal": jb.finalize()}, status)
	dir := t.TempDir()
	capPath := filepath.Join(dir, "batch_m.pprof")
	f, err := os.Create(capPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("steady 2000 9000\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. JSON output with -batch-hist and -window steady.
	var jsonBuf bytes.Buffer
	if err := runExtractShapesCommand([]string{"-batch-hist", "-window", "steady", "-window-file", winFile, capPath}, &jsonBuf); err != nil {
		t.Fatalf("extract-shapes -batch-hist json: %v", err)
	}
	var rep ExtractShapesReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if rep.BatchMHistogram == nil {
		t.Fatal("expected non-nil BatchMHistogram")
	}
	h := rep.BatchMHistogram
	if h.Window != "steady" || h.TotalSteps != 4 || h.KnownSteps != 3 || h.UnknownSteps != 1 {
		t.Fatalf("unexpected histogram counts: %+v", h)
	}
	if len(h.UniqueM) != 2 || h.UniqueM[0] != 8 || h.UniqueM[1] != 32 {
		t.Errorf("UniqueM = %v, want [8 32]", h.UniqueM)
	}
	if h.P50M != 8 || h.P95M != 32 || h.MaxM != 32 {
		t.Errorf("percentiles = (%d, %d, %d), want (8, 32, 32)", h.P50M, h.P95M, h.MaxM)
	}

	// 2. Table output with -batch-hist prints histogram prominently BEFORE the kernel table.
	var tableBuf bytes.Buffer
	if err := runExtractShapesCommand([]string{"-batch-hist", "-format", "table", "-window", "steady", "-window-file", winFile, capPath}, &tableBuf); err != nil {
		t.Fatalf("extract-shapes -batch-hist table: %v", err)
	}
	table := tableBuf.String()
	for _, want := range []string{"Batch-M (per-step token count) histogram [window: steady]", "unique_m: [8, 32]", "p50=8 p95=32 max=32", "unknown"} {
		if !strings.Contains(table, want) {
			t.Errorf("table missing %q:\n%s", want, table)
		}
	}
	histIdx := strings.Index(table, "Batch-M (per-step token count) histogram")
	kernIdx := strings.Index(table, "KERNEL")
	if histIdx < 0 || kernIdx < 0 || histIdx > kernIdx {
		t.Errorf("expected Batch-M histogram before KERNEL table (histIdx=%d, kernIdx=%d):\n%s", histIdx, kernIdx, table)
	}
}

func TestExtractShapesBatchMHistogramZeroKnownStepsNotice(t *testing.T) {
	// Capture with 2 decode steps (graph replays) but zero token-count markers.
	jb := newJournalBuilder()
	for i := 0; i < 2; i++ {
		start := uint64(2000 + i*1000)
		corr := uint32(i + 1)
		jb.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "cbid": uint32(cupti.DriverCBIDCuGraphLaunch),
			"start": start - 20, "end": start - 10,
			"correlation": corr, "thread": uint32(7),
		})
		jb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true,
			"start": start, "end": start + 400,
			"graph_id": uint32(1), "correlation": corr, "device": uint32(0),
		})
		jb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "moe_gemm_bf16", "start": start + 10, "end": start + 350,
			"stream": uint32(1), "graph_id": uint32(1), "correlation": corr,
			"grid_x": uint32(32), "grid_y": uint32(1), "grid_z": uint32(1),
			"block_x": uint32(128), "block_y": uint32(1), "block_z": uint32(1),
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	cap := testCapture(map[string][]byte{"capture.journal": jb.finalize()}, status)

	dir := t.TempDir()
	capPath := filepath.Join(dir, "no_tokens.pprof")
	f, err := os.Create(capPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	var tableBuf bytes.Buffer
	if err := runExtractShapesCommand([]string{"-batch-hist", "-format", "table", capPath}, &tableBuf); err != nil {
		t.Fatalf("extract-shapes -batch-hist table (0 known steps): %v", err)
	}
	table := tableBuf.String()
	wantNotice := "Batch M Histogram: 0 steps with token-count metadata (unknown_steps=2)"
	if !strings.Contains(table, wantNotice) {
		t.Errorf("table missing notice %q:\n%s", wantNotice, table)
	}
	noticeIdx := strings.Index(table, wantNotice)
	kernIdx := strings.Index(table, "KERNEL")
	if noticeIdx < 0 || kernIdx < 0 || noticeIdx > kernIdx {
		t.Errorf("expected notice before KERNEL table (noticeIdx=%d, kernIdx=%d):\n%s", noticeIdx, kernIdx, table)
	}
}
