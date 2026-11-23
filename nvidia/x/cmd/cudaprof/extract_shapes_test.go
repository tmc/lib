package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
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
		sessionID  = "sess-shapes-1"
		pid        = 4242
		generation = uint64(1)
	)
	jb := newJournalBuilder()
	jb.id = wire.Identity{Session: sessionID, Process: pid, Generation: generation}

	// External correlation for correlation 1 -> python stack 77.
	jb.append(wire.KindActivity, map[string]any{
		"kind":          "activity",
		"subtype":       "external_correlation",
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
	const realCapture = "/Users/tmc/tmp/ds4-min/20261120-resume/dspark-grouped.pprof"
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
