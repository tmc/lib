package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func writeReproTestCapture(t *testing.T, path string, cap *cudaprof.Capture) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create %s: %v", path, err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatalf("write capture %s: %v", path, err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close %s: %v", path, err)
	}
}

// syntheticCubinForRepro builds a minimal valid CUDA ELF cubin with SM arch,
// register count, static shared memory, frame size, and EIATTR_KPARAM_INFO.
func syntheticCubinForRepro(kernel string, sm uint32, textBytes, sharedBytes, regCount, frameBytes int, paramSizes []int) []byte {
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

	var perKernelNVInfo bytes.Buffer
	offset := 0
	for ord, sz := range paramSizes {
		rec := make([]byte, 16)
		rec[0] = elfinspect.FormatSVal
		rec[1] = elfinspect.AttrKParamInfo
		binary.LittleEndian.PutUint16(rec[2:4], 12)
		binary.LittleEndian.PutUint32(rec[4:8], 0) // index
		binary.LittleEndian.PutUint16(rec[8:10], uint16(ord))
		binary.LittleEndian.PutUint16(rec[10:12], uint16(offset))
		binary.LittleEndian.PutUint32(rec[12:16], uint32(sz)<<18)
		perKernelNVInfo.Write(rec)
		offset += sz
	}
	if offset > 0 {
		rec := make([]byte, 4)
		rec[0] = elfinspect.FormatHVal
		rec[1] = elfinspect.AttrCBankParamSize
		binary.LittleEndian.PutUint16(rec[2:4], uint16(offset))
		perKernelNVInfo.Write(rec)
	}

	secs := []sec{
		{typ: elf.SHT_NULL},
		{name: ".shstrtab", typ: elf.SHT_STRTAB},
		{name: ".strtab", typ: elf.SHT_STRTAB, data: strtab},
		{name: ".symtab", typ: elf.SHT_SYMTAB, data: symtab},
		{name: ".text." + kernel, typ: elf.SHT_PROGBITS, data: make([]byte, textBytes)},
		{name: ".nv.shared." + kernel, typ: elf.SHT_PROGBITS, data: make([]byte, sharedBytes)},
		{name: ".nv.info", typ: elf.SHT_PROGBITS, data: nvinfo.Bytes()},
	}
	if perKernelNVInfo.Len() > 0 {
		secs = append(secs, sec{name: ".nv.info." + kernel, typ: elf.SHT_PROGBITS, data: perKernelNVInfo.Bytes()})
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
	b[elf.EI_ABIVERSION] = 8 // CUDA 13 ABI: SM in e_flags bits 8-15
	binary.LittleEndian.PutUint16(b[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(b[18:20], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(b[20:24], 1)
	binary.LittleEndian.PutUint32(b[48:52], sm<<8)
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
			binary.LittleEndian.PutUint32(shdrs[off+40:off+44], 2)
			binary.LittleEndian.PutUint64(shdrs[off+56:off+64], 24)
		}
	}
	b = append(b, shdrs...)
	b = append(b, dataBuf.Bytes()...)
	return b
}

func checkPythonSyntax(t *testing.T, scriptPath string) {
	t.Helper()
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Logf("python3 not in PATH; skipping py_compile check")
		return
	}
	cmd := exec.Command(py, "-m", "py_compile", scriptPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("python3 -m py_compile %s failed: %v\n%s", scriptPath, err, out)
	}
}

func TestReproKernelWithEmbeddedCUBIN(t *testing.T) {
	jb := newJournalBuilder()
	// Two shapes of the same kernel; the second is hotter (longer total duration) and should be selected.
	jb.append(wire.KindActivity, map[string]any{
		"kind":                  "activity",
		"subtype":               "kernel",
		"name":                  "cutlass_moe_gemm_f16",
		"valid":                 true,
		"start":                 uint64(1000),
		"end":                   uint64(1200),
		"stream":                uint32(1),
		"module_id":             uint32(7),
		"grid_x":                uint32(8),
		"grid_y":                uint32(1),
		"grid_z":                uint32(1),
		"block_x":               uint32(128),
		"block_y":               uint32(1),
		"block_z":               uint32(1),
		"dynamic_shared_memory": uint32(4096),
	})
	jb.append(wire.KindActivity, map[string]any{
		"kind":                  "activity",
		"subtype":               "kernel",
		"name":                  "cutlass_moe_gemm_f16",
		"valid":                 true,
		"start":                 uint64(2000),
		"end":                   uint64(3500),
		"stream":                uint32(1),
		"module_id":             uint32(7),
		"graph_id":              uint32(4),
		"grid_x":                uint32(64),
		"grid_y":                uint32(2),
		"grid_z":                uint32(1),
		"block_x":               uint32(256),
		"block_y":               uint32(1),
		"block_z":               uint32(1),
		"dynamic_shared_memory": uint32(65536),
	})

	cubin := syntheticCubinForRepro("cutlass_moe_gemm_f16", 121, 8192, 4096, 128, 64, []int{8, 8, 8, 4})
	cap := testCapture(map[string][]byte{
		"capture.journal": jb.finalize(),
		"mod7.cubin":      cubin,
	}, completeStatus())
	cap.Modules = []cudaprof.Module{
		{ID: "mod-7", Generation: 1, DriverID: 7, Code: cudaprof.CodeFiles{CUBIN: "mod7.cubin"}},
	}

	tmp := t.TempDir()
	capPath := filepath.Join(tmp, "capture.pprof")
	writeReproTestCapture(t, capPath, cap)
	outDir := filepath.Join(tmp, "harness")

	var stdout bytes.Buffer
	err := runReproKernelCommand([]string{
		"-kernel", "moe_gemm",
		"-out", outDir,
		"-iters", "30",
		"-warmup", "7",
		"-json",
		capPath,
	}, &stdout)
	if err != nil {
		t.Fatalf("runReproKernelCommand: %v", err)
	}

	var report ReproKernelReport
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("decode json report: %v\n%s", err, stdout.String())
	}
	if report.Schema != reproKernelSchema {
		t.Errorf("schema = %q, want %q", report.Schema, reproKernelSchema)
	}
	if report.Kernel != "cutlass_moe_gemm_f16" {
		t.Errorf("kernel = %q, want cutlass_moe_gemm_f16", report.Kernel)
	}
	if report.Grid != [3]int{64, 2, 1} {
		t.Errorf("grid = %v, want [64 2 1]", report.Grid)
	}
	if report.Block != [3]int{256, 1, 1} {
		t.Errorf("block = %v, want [256 1 1]", report.Block)
	}
	if report.DynamicSharedMemoryBytes != 65536 {
		t.Errorf("dynamic_shared_memory_bytes = %d, want 65536", report.DynamicSharedMemoryBytes)
	}
	if report.StaticSharedMemoryBytes == nil || *report.StaticSharedMemoryBytes != 4096 {
		t.Errorf("static_shared_memory_bytes = %v, want 4096", report.StaticSharedMemoryBytes)
	}
	if report.RegistersPerThread == nil || *report.RegistersPerThread != 128 {
		t.Errorf("registers_per_thread = %v, want 128", report.RegistersPerThread)
	}
	if report.FrameBytes == nil || *report.FrameBytes != 64 {
		t.Errorf("frame_bytes = %v, want 64", report.FrameBytes)
	}
	if report.DeviceArch != "sm_121" {
		t.Errorf("device_arch = %q, want sm_121", report.DeviceArch)
	}
	if report.CUBINMissing {
		t.Errorf("cubin_missing = true, want false")
	}
	if report.CUBINBytes != len(cubin) {
		t.Errorf("cubin_bytes = %d, want %d", report.CUBINBytes, len(cubin))
	}
	wantSum := sha256.Sum256(cubin)
	if report.CUBINSHA256 != hex.EncodeToString(wantSum[:]) {
		t.Errorf("cubin_sha256 = %q, want %x", report.CUBINSHA256, wantSum)
	}
	if report.Iters != 30 || report.Warmup != 7 {
		t.Errorf("iters=%d warmup=%d, want 30 and 7", report.Iters, report.Warmup)
	}
	if report.Source.MatchedShapes != 2 || !report.Source.GraphCaptured {
		t.Errorf("source = %+v, want matched_shapes=2 graph_captured=true", report.Source)
	}
	if len(report.Params) != 4 || report.Params[3].Size != 4 || report.ParamBytes != 28 {
		t.Errorf("params = %+v param_bytes=%d, want 4 params totaling 28 bytes", report.Params, report.ParamBytes)
	}

	// Verify emitted kernel.cubin matches byte-for-byte.
	gotCubin, err := os.ReadFile(filepath.Join(outDir, "kernel.cubin"))
	if err != nil {
		t.Fatalf("read kernel.cubin: %v", err)
	}
	if !bytes.Equal(gotCubin, cubin) {
		t.Errorf("emitted kernel.cubin bytes differ from capture cubin")
	}

	// Verify launch_config.json parses cleanly and never fabricates MoE scalar args.
	cfgData, err := os.ReadFile(filepath.Join(outDir, "launch_config.json"))
	if err != nil {
		t.Fatalf("read launch_config.json: %v", err)
	}
	for _, forbidden := range []string{`"top_k"`, `"num_experts"`, `"moe_m"`} {
		if strings.Contains(string(cfgData), forbidden) {
			t.Errorf("launch_config.json must not fabricate MoE scalar field %s", forbidden)
		}
	}
	var diskCfg ReproKernelConfig
	if err := json.Unmarshal(cfgData, &diskCfg); err != nil {
		t.Fatalf("unmarshal launch_config.json: %v", err)
	}
	if diskCfg.Kernel != "cutlass_moe_gemm_f16" || diskCfg.CUBINMissing {
		t.Errorf("disk launch_config.json = %+v, unexpected", diskCfg)
	}

	// Verify repro.py syntax with python3 -m py_compile.
	reproPy := filepath.Join(outDir, "repro.py")
	checkPythonSyntax(t, reproPy)

	// Verify run_ncu.sh content and executable permissions.
	ncuPath := filepath.Join(outDir, "run_ncu.sh")
	info, err := os.Stat(ncuPath)
	if err != nil {
		t.Fatalf("stat run_ncu.sh: %v", err)
	}
	if info.Mode()&0o111 == 0 {
		t.Errorf("run_ncu.sh mode %o is not executable", info.Mode())
	}
	ncuBytes, err := os.ReadFile(ncuPath)
	if err != nil {
		t.Fatalf("read run_ncu.sh: %v", err)
	}
	ncuStr := string(ncuBytes)
	for _, want := range []string{"--set full", "--kernel-name", "cutlass_moe_gemm_f16", "--launch-skip 7", "--launch-count 30", "repro.py"} {
		if !strings.Contains(ncuStr, want) {
			t.Errorf("run_ncu.sh missing %q:\n%s", want, ncuStr)
		}
	}
}

func TestReproKernelMissingCUBIN(t *testing.T) {
	jb := newJournalBuilder()
	jb.append(wire.KindActivity, map[string]any{
		"kind":                  "activity",
		"subtype":               "kernel",
		"name":                  "rms_norm_bf16",
		"valid":                 true,
		"start":                 uint64(5000),
		"end":                   uint64(5400),
		"stream":                uint32(1),
		"grid_x":                uint32(128),
		"grid_y":                uint32(1),
		"grid_z":                uint32(1),
		"block_x":               uint32(256),
		"block_y":               uint32(1),
		"block_z":               uint32(1),
		"dynamic_shared_memory": uint32(1024),
		"registers_per_thread":  uint32(48),
		"static_shared_bytes":   uint32(512),
	})
	cap := testCapture(map[string][]byte{
		"capture.journal": jb.finalize(),
	}, completeStatus())

	tmp := t.TempDir()
	capPath := filepath.Join(tmp, "no_cubin.pprof")
	writeReproTestCapture(t, capPath, cap)
	outDir := filepath.Join(tmp, "harness-missing")

	var stdout bytes.Buffer
	if err := runReproKernelCommand([]string{"-kernel", "^rms_norm", "-out", outDir, capPath}, &stdout); err != nil {
		t.Fatalf("runReproKernelCommand: %v", err)
	}
	if !strings.Contains(stdout.String(), "MISSING") || !strings.Contains(stdout.String(), "--cubin") {
		t.Errorf("text output missing CUBIN guidance:\n%s", stdout.String())
	}

	if _, err := os.Stat(filepath.Join(outDir, "kernel.cubin")); !os.IsNotExist(err) {
		t.Errorf("expected kernel.cubin to be absent when CUBIN is missing, got err=%v", err)
	}

	cfgData, err := os.ReadFile(filepath.Join(outDir, "launch_config.json"))
	if err != nil {
		t.Fatalf("read launch_config.json: %v", err)
	}
	var cfg ReproKernelConfig
	if err := json.Unmarshal(cfgData, &cfg); err != nil {
		t.Fatalf("unmarshal launch_config.json: %v", err)
	}
	if !cfg.CUBINMissing {
		t.Errorf("cubin_missing = false, want true")
	}
	if !strings.Contains(cfg.CUBINInstructions, "--cubin") {
		t.Errorf("cubin_instructions = %q, want --cubin guidance", cfg.CUBINInstructions)
	}
	if cfg.RegistersPerThread == nil || *cfg.RegistersPerThread != 48 {
		t.Errorf("registers_per_thread = %v, want 48", cfg.RegistersPerThread)
	}
	if cfg.StaticSharedMemoryBytes == nil || *cfg.StaticSharedMemoryBytes != 512 {
		t.Errorf("static_shared_memory_bytes = %v, want 512", cfg.StaticSharedMemoryBytes)
	}
	if cfg.Iters != 20 || cfg.Warmup != 5 {
		t.Errorf("defaults iters=%d warmup=%d, want 20 and 5", cfg.Iters, cfg.Warmup)
	}

	reproPy := filepath.Join(outDir, "repro.py")
	checkPythonSyntax(t, reproPy)

	// Verify repro.py exits with a clear --cubin error before attempting to load libcuda.
	if py, err := exec.LookPath("python3"); err == nil {
		cmd := exec.Command(py, reproPy)
		out, err := cmd.CombinedOutput()
		if err == nil {
			t.Fatalf("expected repro.py to fail when CUBIN is missing, but exited 0:\n%s", out)
		}
		if !strings.Contains(string(out), "--cubin") {
			t.Errorf("repro.py stderr missing --cubin instruction:\n%s", out)
		}
	}
}

func TestReproKernelWindowAndRankFiltering(t *testing.T) {
	buildRankJournal := func(pid uint64, steadyGridX, steadyBlockX uint32) []byte {
		b := newProcessJournalBuilder(pid, 1)
		// Warmup launch outside [2500, 4500] with longer duration so window filtering is exercised.
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "name": "target_kernel", "valid": true,
			"start": uint64(1000), "end": uint64(2200), "stream": uint32(1),
			"grid_x": uint32(4), "grid_y": uint32(1), "grid_z": uint32(1),
			"block_x": uint32(64), "block_y": uint32(1), "block_z": uint32(1),
		})
		// Steady-state launch inside [2500, 4500].
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "name": "target_kernel", "valid": true,
			"start": uint64(3000), "end": uint64(3600), "stream": uint32(1),
			"grid_x": steadyGridX, "grid_y": uint32(1), "grid_z": uint32(1),
			"block_x": steadyBlockX, "block_y": uint32(1), "block_z": uint32(1),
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
		"worker-process-4100-1-capture.journal": buildRankJournal(4100, 16, 128),
		"worker-process-4101-1-capture.journal": buildRankJournal(4101, 32, 256),
	}, status)

	tmp := t.TempDir()
	capPath := filepath.Join(tmp, "tp.pprof")
	writeReproTestCapture(t, capPath, cap)

	winFile := filepath.Join(tmp, "windows.txt")
	if err := os.WriteFile(winFile, []byte("steady 2500 4500\n"), 0o644); err != nil {
		t.Fatalf("write windows.txt: %v", err)
	}

	// Filter by -window steady -window-file ... -rank TP1 -> must pick grid 32, block 256.
	var out1 bytes.Buffer
	err := runReproKernelCommand([]string{
		"-kernel", "target_kernel",
		"-window", "steady",
		"-window-file", winFile,
		"-rank", "TP1",
		"-rank-pattern", `TP\d+`,
		"-out", filepath.Join(tmp, "tp1"),
		"-json",
		capPath,
	}, &out1)
	if err != nil {
		t.Fatalf("repro-kernel -window steady -rank TP1: %v", err)
	}
	var rep1 ReproKernelReport
	if err := json.Unmarshal(out1.Bytes(), &rep1); err != nil {
		t.Fatalf("decode rep1: %v", err)
	}
	if rep1.Grid != [3]int{32, 1, 1} || rep1.Block != [3]int{256, 1, 1} {
		t.Errorf("TP1 steady grid=%v block=%v, want [32 1 1] [256 1 1]", rep1.Grid, rep1.Block)
	}
	if rep1.Source.Window != "steady" || rep1.Source.Rank != "TP1" || rep1.Source.Process != 4101 {
		t.Errorf("TP1 source = %+v, unexpected", rep1.Source)
	}

	// Filter by -window 2500:4500 -process 4100 -> must pick grid 16 (not grid 4 outside window).
	var out2 bytes.Buffer
	err = runReproKernelCommand([]string{
		"-kernel", "target_kernel",
		"-window", "2500:4500",
		"-process", "4100",
		"-out", filepath.Join(tmp, "p4100"),
		"-json",
		capPath,
	}, &out2)
	if err != nil {
		t.Fatalf("repro-kernel -window 2500:4500 -process 4100: %v", err)
	}
	var rep2 ReproKernelReport
	if err := json.Unmarshal(out2.Bytes(), &rep2); err != nil {
		t.Fatalf("decode rep2: %v", err)
	}
	if rep2.Grid != [3]int{16, 1, 1} || rep2.Block != [3]int{128, 1, 1} {
		t.Errorf("pid 4100 window grid=%v block=%v, want [16 1 1] [128 1 1]", rep2.Grid, rep2.Block)
	}
	if rep2.Source.Process != 4100 {
		t.Errorf("pid 4100 source.process = %d, want 4100", rep2.Source.Process)
	}
}

func TestReproKernelValidationAndDispatch(t *testing.T) {
	if _, ok := lookupCommand("repro-kernel"); !ok {
		t.Fatal("lookupCommand(\"repro-kernel\") = false, want true")
	}

	var helpOut bytes.Buffer
	if err := runReproKernelCommand([]string{"-h"}, &helpOut); err != nil {
		t.Fatalf("-h returned error: %v", err)
	}
	if !strings.Contains(helpOut.String(), "cudaprof repro-kernel") {
		t.Errorf("-h output missing usage:\n%s", helpOut.String())
	}

	cases := []struct {
		name string
		args []string
		want string
	}{
		{"missing kernel", []string{"-out", "/tmp/x", "a.pprof"}, "specify one of -kernel or -launch-idx"},
		{"missing out", []string{"-kernel", "foo", "a.pprof"}, "-out directory is required"},
		{"bad regex", []string{"-kernel", "[unclosed", "-out", "/tmp/x", "a.pprof"}, "-kernel"},
		{"bad iters", []string{"-kernel", "foo", "-out", "/tmp/x", "-iters", "0", "a.pprof"}, "-iters must be > 0"},
		{"bad warmup", []string{"-kernel", "foo", "-out", "/tmp/x", "-warmup", "-1", "a.pprof"}, "-warmup must be >= 0"},
		{"no positional", []string{"-kernel", "foo", "-out", "/tmp/x"}, "usage: cudaprof repro-kernel"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runReproKernelCommand(tc.args, &out)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}

	// No matching kernel in capture.
	jb := newJournalBuilder()
	jb.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "name": "other_kernel", "valid": true,
		"start": uint64(1000), "end": uint64(1500), "stream": uint32(1),
		"grid_x": uint32(1), "grid_y": uint32(1), "grid_z": uint32(1),
		"block_x": uint32(32), "block_y": uint32(1), "block_z": uint32(1),
	})
	cap := testCapture(map[string][]byte{"capture.journal": jb.finalize()}, completeStatus())
	tmp := t.TempDir()
	capPath := filepath.Join(tmp, "cap.pprof")
	writeReproTestCapture(t, capPath, cap)
	var out bytes.Buffer
	err := runReproKernelCommand([]string{"-kernel", "nonexistent_symbol", "-out", filepath.Join(tmp, "out"), capPath}, &out)
	if err == nil || !strings.Contains(err.Error(), "no kernel matching") {
		t.Errorf("expected no kernel matching error, got %v", err)
	}
}
