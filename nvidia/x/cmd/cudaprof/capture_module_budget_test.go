package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

// minimalCubinELF builds a minimal 64-bit little-endian ELF image containing
// .text.<name> sections for each kernel in kernels, padded to at least minSize
// bytes so tests can exercise both ELF symbol resolution and byte budgets.
func minimalCubinELF(kernels []string, minSize int) []byte {
	// Section table layout:
	//   0: SHT_NULL
	//   1: .shstrtab
	//   2..N: .text.<kernel>
	var shstr bytes.Buffer
	shstr.WriteByte(0)
	shstrNameOff := shstr.Len()
	shstr.WriteString(".shstrtab")
	shstr.WriteByte(0)

	nameOffs := make([]int, len(kernels))
	for i, k := range kernels {
		nameOffs[i] = shstr.Len()
		shstr.WriteString(".text.")
		shstr.WriteString(k)
		shstr.WriteByte(0)
	}

	const ehdrSize = 64
	const shdrSize = 64
	const textPayload = 16

	var body bytes.Buffer
	body.Write(make([]byte, ehdrSize))

	shstrOff := uint64(body.Len())
	body.Write(shstr.Bytes())

	textOffs := make([]uint64, len(kernels))
	for i := range kernels {
		textOffs[i] = uint64(body.Len())
		body.Write(make([]byte, textPayload))
	}

	numSections := 2 + len(kernels)
	shdrTotal := numSections * shdrSize
	if minData := minSize - shdrTotal; body.Len() < minData {
		body.Write(make([]byte, minData-body.Len()))
	}
	// 8-byte align section header table.
	for body.Len()%8 != 0 {
		body.WriteByte(0)
	}
	shoff := uint64(body.Len())

	writeShdr := func(name uint32, typ uint32, flags, addr, off, size uint64) {
		var h [shdrSize]byte
		binary.LittleEndian.PutUint32(h[0:4], name)
		binary.LittleEndian.PutUint32(h[4:8], typ)
		binary.LittleEndian.PutUint64(h[8:16], flags)
		binary.LittleEndian.PutUint64(h[16:24], addr)
		binary.LittleEndian.PutUint64(h[24:32], off)
		binary.LittleEndian.PutUint64(h[32:40], size)
		binary.LittleEndian.PutUint64(h[48:56], 1)
		body.Write(h[:])
	}
	// 0: SHT_NULL
	writeShdr(0, 0, 0, 0, 0, 0)
	// 1: .shstrtab (SHT_STRTAB = 3)
	writeShdr(uint32(shstrNameOff), 3, 0, 0, shstrOff, uint64(shstr.Len()))
	// 2..N: .text.<kernel> (SHT_PROGBITS = 1, SHF_ALLOC|SHF_EXECINSTR = 6)
	for i := range kernels {
		writeShdr(uint32(nameOffs[i]), 1, 6, 0, textOffs[i], textPayload)
	}

	out := body.Bytes()
	// Fill 64-bit little-endian ELF header.
	copy(out[0:4], "\x7fELF")
	out[4] = 2                                          // ELFCLASS64
	out[5] = 1                                          // ELFDATA2LSB
	out[6] = 1                                          // EV_CURRENT
	binary.LittleEndian.PutUint16(out[16:18], 2)        // ET_EXEC
	binary.LittleEndian.PutUint16(out[18:20], 190)      // EM_CUDA
	binary.LittleEndian.PutUint32(out[20:24], 1)        // EV_CURRENT
	binary.LittleEndian.PutUint64(out[40:48], shoff)    // e_shoff
	binary.LittleEndian.PutUint16(out[52:54], ehdrSize) // e_ehsize
	binary.LittleEndian.PutUint16(out[58:60], shdrSize) // e_shentsize
	binary.LittleEndian.PutUint16(out[60:62], uint16(numSections))
	binary.LittleEndian.PutUint16(out[62:64], 1) // e_shstrndx = .shstrtab
	return out
}

func makeModuleScratch(t *testing.T, specs []struct {
	id      uint32
	kernels []string
	size    int
}) (string, []captureModule) {
	t.Helper()
	scratch := t.TempDir()
	modDir := filepath.Join(scratch, "process-1000-1", "modules")
	if err := os.MkdirAll(modDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var mods []captureModule
	for i, sp := range specs {
		name := fmt.Sprintf("module-%04d-id%d.cubin", i, sp.id)
		data := minimalCubinELF(sp.kernels, sp.size)
		if err := os.WriteFile(filepath.Join(modDir, name), data, 0o600); err != nil {
			t.Fatal(err)
		}
		mods = append(mods, captureModule{
			ID:     sp.id,
			Size:   uint64(len(data)),
			File:   name,
			Stored: true,
		})
	}
	return scratch, mods
}

// TestModuleCodeBudgetFlags pins CLI parsing and agent env wiring for
// --module-code-budget, --module-code-max-entry, --module-filter /
// --code-kernel-filter, and --capture-active-modules-only.
func TestModuleCodeBudgetFlags(t *testing.T) {
	o, err := parseCaptureArgs([]string{
		"--module-code-budget=256M",
		"--module-code-max-entry=32MiB",
		"--module-filter=flash_attn|moe",
		"--capture-active-modules-only",
		"--", "true",
	})
	if err != nil {
		t.Fatalf("parse valid flags: %v", err)
	}
	if o.ModuleCodeBudget != 256<<20 {
		t.Errorf("ModuleCodeBudget = %d, want %d", o.ModuleCodeBudget, 256<<20)
	}
	if o.ModuleCodeMaxEntry != 32<<20 {
		t.Errorf("ModuleCodeMaxEntry = %d, want %d", o.ModuleCodeMaxEntry, 32<<20)
	}
	if o.ModuleFilter != "flash_attn|moe" {
		t.Errorf("ModuleFilter = %q, want flash_attn|moe", o.ModuleFilter)
	}
	if !o.CaptureActiveModules {
		t.Error("CaptureActiveModules = false, want true")
	}

	// Alias --code-kernel-filter works identically to --module-filter.
	o2, err := parseCaptureArgs([]string{"--code-kernel-filter=paged_attn", "--", "true"})
	if err != nil {
		t.Fatalf("parse --code-kernel-filter: %v", err)
	}
	if o2.ModuleFilter != "paged_attn" {
		t.Errorf("ModuleFilter via --code-kernel-filter = %q, want paged_attn", o2.ModuleFilter)
	}

	// Invalid values are rejected at parse time.
	for _, bad := range []string{
		"--module-code-budget=0",
		"--module-code-budget=-1",
		"--module-code-budget=nope",
		"--module-code-max-entry=0",
		"--module-filter=[unclosed",
		"--code-kernel-filter=",
	} {
		if _, err := parseCaptureArgs([]string{bad, "--", "true"}); err == nil {
			t.Errorf("%s was accepted, want error", bad)
		}
	}

	// Agent environment wiring:
	// 1. Default leaves CUDAPROF_MODULE_TOTAL_BYTES at 128 MiB.
	envDef := captureEnvironment(captureOptions{Env: []string{"CUDAPROF_MODULE_TOTAL_BYTES=999"}}, "s", "d")
	if got := lookupEnv(envDef, "CUDAPROF_MODULE_TOTAL_BYTES"); got != strconv.FormatInt(defaultModuleCodeBudget, 10) {
		t.Errorf("default CUDAPROF_MODULE_TOTAL_BYTES = %q, want %d", got, defaultModuleCodeBudget)
	}
	// 2. Explicit --module-code-budget and --module-code-max-entry override agent env.
	envRaised := captureEnvironment(captureOptions{
		Env:                []string{"CUDAPROF_MODULE_TOTAL_BYTES=1", "CUDAPROF_MODULE_FILE_BYTES=1"},
		ModuleCodeBudget:   512 << 20,
		ModuleCodeMaxEntry: 64 << 20,
	}, "s", "d")
	if got := lookupEnv(envRaised, "CUDAPROF_MODULE_TOTAL_BYTES"); got != strconv.FormatInt(512<<20, 10) {
		t.Errorf("raised CUDAPROF_MODULE_TOTAL_BYTES = %q, want %d", got, 512<<20)
	}
	if got := lookupEnv(envRaised, "CUDAPROF_MODULE_FILE_BYTES"); got != strconv.FormatInt(64<<20, 10) {
		t.Errorf("raised CUDAPROF_MODULE_FILE_BYTES = %q, want %d", got, 64<<20)
	}
	// 3. Selective/active retention stages above 128 MiB in scratch so late hot modules aren't lost in the agent.
	envActive := captureEnvironment(captureOptions{CaptureActiveModules: true}, "s", "d")
	stageVal, err := strconv.ParseInt(lookupEnv(envActive, "CUDAPROF_MODULE_TOTAL_BYTES"), 10, 64)
	if err != nil || stageVal < defaultModuleStageBytes {
		t.Errorf("active-only staging CUDAPROF_MODULE_TOTAL_BYTES = %d (err=%v), want >= %d", stageVal, err, defaultModuleStageBytes)
	}
}

// TestModuleCodeDefaultBudgetDropsExcessModules reproduces the 584-module
// overflow shape: when total loaded module bytes exceed the budget, excess
// modules are dropped and recorded transparently in status.ModuleCode and
// status.Modules with zero silent drops.
func TestModuleCodeDefaultBudgetDropsExcessModules(t *testing.T) {
	// 40 modules x 4 KiB = 160 KiB against a 40 KiB budget => ~10 stored, ~30 dropped.
	var specs []struct {
		id      uint32
		kernels []string
		size    int
	}
	for i := uint32(1); i <= 40; i++ {
		specs = append(specs, struct {
			id      uint32
			kernels []string
			size    int
		}{id: i, kernels: []string{fmt.Sprintf("cold_kernel_%d", i)}, size: 4096})
	}
	scratch, mods := makeModuleScratch(t, specs)
	out := filepath.Join(t.TempDir(), "overflow.pprof")
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
	}
	budget := captureArtifactBudget{ModuleCodeBudget: 40 * 1024}
	if _, err := writeCapture(out, res, budget); err != nil {
		t.Fatalf("writeCapture: %v", err)
	}
	c, status := readWrittenCapture(t, out)
	if len(c.Modules) == 0 || len(c.Modules) >= 40 {
		t.Fatalf("stored modules = %d, want between 1 and 39", len(c.Modules))
	}
	mc := status.ModuleCode
	if mc == nil {
		t.Fatal("status.ModuleCode is nil, want exact accounting")
	}
	if mc.BudgetBytes != 40*1024 {
		t.Errorf("BudgetBytes = %d, want %d", mc.BudgetBytes, 40*1024)
	}
	if mc.TotalModules != 40 {
		t.Errorf("TotalModules = %d, want 40", mc.TotalModules)
	}
	if mc.StoredModules != len(c.Modules) {
		t.Errorf("StoredModules = %d, want %d", mc.StoredModules, len(c.Modules))
	}
	if mc.SkippedByBudgetModules != 40-len(c.Modules) {
		t.Errorf("SkippedByBudgetModules = %d, want %d", mc.SkippedByBudgetModules, 40-len(c.Modules))
	}
	if mc.StoredBytes > 40*1024 {
		t.Errorf("StoredBytes = %d, exceeds budget %d", mc.StoredBytes, 40*1024)
	}
	if mc.StoredBytes+mc.SkippedByBudgetBytes != mc.TotalBytes {
		t.Errorf("byte accounting mismatch: stored %d + skipped_budget %d != total %d", mc.StoredBytes, mc.SkippedByBudgetBytes, mc.TotalBytes)
	}
	missing := capturefiles.MissingModuleCode(c)
	if len(missing) != mc.SkippedByBudgetModules {
		t.Errorf("MissingModuleCode count = %d, want %d", len(missing), mc.SkippedByBudgetModules)
	}

	// Reproducing the exact 584-module SGLang overflow shape (83 stored within
	// default 128 MiB budget, 501 dropped over total module budget) at agent
	// census scale with zero silent drops.
	var sglangMods []captureModule
	var totalBytes int64
	for i := uint32(1); i <= 584; i++ {
		const sz = 1_316_780 // ~769 MB across 584 modules
		totalBytes += sz
		if i <= 83 {
			sglangMods = append(sglangMods, captureModule{ID: i, Size: sz, File: fmt.Sprintf("module-%04d-id%d.cubin", i-1, i), Stored: true})
		} else {
			sglangMods = append(sglangMods, captureModule{ID: i, Size: sz, Stored: false, Reason: "over total module budget"})
		}
	}
	out584 := filepath.Join(t.TempDir(), "sglang-584.pprof")
	res584 := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		Modules:        sglangMods,
	}
	if _, err := writeCapture(out584, res584, captureArtifactBudget{}); err != nil {
		t.Fatalf("writeCapture 584: %v", err)
	}
	c584, st584 := readWrittenCapture(t, out584)
	if st584.ModuleCode == nil {
		t.Fatal("584-module capture missing status.ModuleCode")
	}
	if st584.ModuleCode.BudgetBytes != defaultModuleCodeBudget ||
		st584.ModuleCode.TotalModules != 584 ||
		st584.ModuleCode.StoredModules != 83 ||
		st584.ModuleCode.SkippedByBudgetModules != 501 ||
		st584.ModuleCode.TotalBytes != totalBytes {
		t.Errorf("584-module accounting = %+v", st584.ModuleCode)
	}
	if gotMissing := capturefiles.MissingModuleCode(c584); len(gotMissing) != 501 {
		t.Errorf("584-module MissingModuleCode = %d, want 501", len(gotMissing))
	}
}

// TestModuleCodeBudgetRaisedRetainsModules pins that raising ModuleCodeBudget
// retains modules up to the configured cap, and ModuleCodeMaxEntry bounds
// individual oversized modules.
func TestModuleCodeBudgetRaisedRetainsModules(t *testing.T) {
	var specs []struct {
		id      uint32
		kernels []string
		size    int
	}
	for i := uint32(1); i <= 20; i++ {
		sz := 4096
		if i == 20 {
			sz = 32768 // oversized single entry
		}
		specs = append(specs, struct {
			id      uint32
			kernels []string
			size    int
		}{id: i, kernels: []string{fmt.Sprintf("k_%d", i)}, size: sz})
	}
	scratch, mods := makeModuleScratch(t, specs)

	// 1. Raised total budget retains all 20 modules.
	outAll := filepath.Join(t.TempDir(), "all.pprof")
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
	}
	if _, err := writeCapture(outAll, res, captureArtifactBudget{ModuleCodeBudget: 512 * 1024}); err != nil {
		t.Fatalf("writeCapture all: %v", err)
	}
	cAll, stAll := readWrittenCapture(t, outAll)
	if len(cAll.Modules) != 20 {
		t.Fatalf("raised budget retained %d modules, want 20", len(cAll.Modules))
	}
	if stAll.ModuleCode == nil || stAll.ModuleCode.StoredModules != 20 || stAll.ModuleCode.SkippedByBudgetModules != 0 {
		t.Errorf("raised budget accounting = %+v", stAll.ModuleCode)
	}

	// 2. Per-module max entry drops only module 20 (32 KiB > 16 KiB).
	outEntry := filepath.Join(t.TempDir(), "entry.pprof")
	if _, err := writeCapture(outEntry, res, captureArtifactBudget{
		ModuleCodeBudget:   512 * 1024,
		ModuleCodeMaxEntry: 16 * 1024,
	}); err != nil {
		t.Fatalf("writeCapture entry: %v", err)
	}
	cEntry, stEntry := readWrittenCapture(t, outEntry)
	if len(cEntry.Modules) != 19 {
		t.Fatalf("max-entry retained %d modules, want 19", len(cEntry.Modules))
	}
	if stEntry.ModuleCode == nil || stEntry.ModuleCode.MaxEntryBytes != 16*1024 || stEntry.ModuleCode.SkippedByBudgetModules != 1 {
		t.Errorf("max-entry accounting = %+v", stEntry.ModuleCode)
	}
}

// TestModuleCodeActiveModulesOnlyKeepsHotModulesPastColdOverflow reproduces the
// SGLang 584-module scenario: 250 cold modules load first and vastly exceed the
// budget, followed by 5 hot modules actually launched (including a CUDA-graph
// kernel whose launch record carries ModuleID == 0 and is matched via ELF
// .text.<kernel>). --capture-active-modules-only must retain ALL 5 hot modules
// and skip the 250 cold modules cleanly without failing partialCapture.
func TestModuleCodeActiveModulesOnlyKeepsHotModulesPastColdOverflow(t *testing.T) {
	var specs []struct {
		id      uint32
		kernels []string
		size    int
	}
	for i := uint32(1); i <= 250; i++ {
		specs = append(specs, struct {
			id      uint32
			kernels []string
			size    int
		}{id: i, kernels: []string{fmt.Sprintf("cold_autotune_candidate_%d", i)}, size: 4096})
	}
	hotNames := []string{"flash_attn_fwd", "moe_grouped_gemm", "rmsnorm_fp8", "kv_cache_write", "graph_decode_step"}
	for j, name := range hotNames {
		specs = append(specs, struct {
			id      uint32
			kernels []string
			size    int
		}{id: 251 + uint32(j), kernels: []string{name}, size: 4096})
	}
	scratch, mods := makeModuleScratch(t, specs)

	activities := []captureActivity{
		{Subtype: "kernel", Name: "flash_attn_fwd", Valid: true, Start: 1000, End: 5000, ModuleID: 251},
		{Subtype: "kernel", Name: "moe_grouped_gemm", Valid: true, Start: 5000, End: 9000, ModuleID: 252},
		{Subtype: "kernel", Name: "rmsnorm_fp8", Valid: true, Start: 9000, End: 10000, ModuleID: 253},
		{Subtype: "kernel", Name: "kv_cache_write", Valid: true, Start: 10000, End: 11000, ModuleID: 254},
		// Unnamed CUDA graph launch (ModuleID == 0) matched by ELF .text.graph_decode_step.
		{Subtype: "kernel", Name: "graph_decode_step", Valid: true, Start: 11000, End: 13000, ModuleID: 0, GraphID: 7},
	}

	out := filepath.Join(t.TempDir(), "active.pprof")
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
		Activities:     activities,
	}
	// Budget is 32 KiB (holds ~8 modules), while the 250 cold modules total 1 MiB!
	budget := captureArtifactBudget{
		ModuleCodeBudget:     32 * 1024,
		CaptureActiveModules: true,
	}
	omitted, err := writeCapture(out, res, budget)
	if err != nil {
		t.Fatalf("writeCapture active-only: %v", err)
	}
	if len(omitted) != 0 {
		t.Fatalf("active-only put filtered modules into OmittedFiles: %+v", omitted)
	}
	res.OmittedFiles = omitted
	if err := partialCapture(res); err != nil {
		t.Fatalf("active-only triggered partialCapture error: %v", err)
	}

	c, status := readWrittenCapture(t, out)
	if len(c.Modules) != 5 {
		t.Fatalf("stored modules = %d, want all 5 active modules", len(c.Modules))
	}
	gotIDs := map[uint32]bool{}
	for _, m := range c.Modules {
		gotIDs[m.DriverID] = true
	}
	for id := uint32(251); id <= 255; id++ {
		if !gotIDs[id] {
			t.Errorf("active module %d was not retained", id)
		}
	}
	mc := status.ModuleCode
	if mc == nil {
		t.Fatal("status.ModuleCode is nil")
	}
	if !mc.ActiveModulesOnly || mc.TotalModules != 255 || mc.StoredModules != 5 || mc.SkippedByFilterModules != 250 || mc.SkippedByBudgetModules != 0 {
		t.Errorf("active-only accounting = %+v", mc)
	}
	if len(capturefiles.MissingModuleCode(c)) != 0 {
		t.Errorf("active-only reported budget MissingModuleCode: %+v", capturefiles.MissingModuleCode(c))
	}
}

// TestModuleCodeFilterKeepsMatchingModulesPastColdOverflow pins that
// --module-filter / --code-kernel-filter retains targeted modules even when
// hundreds of non-matching cold modules precede them and exceed the budget.
func TestModuleCodeFilterKeepsMatchingModulesPastColdOverflow(t *testing.T) {
	var specs []struct {
		id      uint32
		kernels []string
		size    int
	}
	for i := uint32(1); i <= 200; i++ {
		specs = append(specs, struct {
			id      uint32
			kernels []string
			size    int
		}{id: i, kernels: []string{fmt.Sprintf("unrelated_kernel_%d", i)}, size: 4096})
	}
	specs = append(specs,
		struct {
			id      uint32
			kernels []string
			size    int
		}{id: 201, kernels: []string{"flash_attn_fwd_sm120"}, size: 4096},
		struct {
			id      uint32
			kernels []string
			size    int
		}{id: 202, kernels: []string{"moe_gemm_fp8"}, size: 4096},
	)
	scratch, mods := makeModuleScratch(t, specs)
	out := filepath.Join(t.TempDir(), "filtered.pprof")
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
	}
	budget := captureArtifactBudget{
		ModuleCodeBudget: 16 * 1024, // 16 KiB, whereas 200 cold modules = 800 KiB
		ModuleFilter:     "flash_attn|moe_gemm",
	}
	if _, err := writeCapture(out, res, budget); err != nil {
		t.Fatalf("writeCapture filtered: %v", err)
	}
	c, status := readWrittenCapture(t, out)
	if len(c.Modules) != 2 {
		t.Fatalf("stored modules = %d, want 2 matching modules", len(c.Modules))
	}
	mc := status.ModuleCode
	if mc == nil {
		t.Fatal("status.ModuleCode is nil")
	}
	if mc.Filter != "flash_attn|moe_gemm" || mc.StoredModules != 2 || mc.SkippedByFilterModules != 200 || mc.SkippedByBudgetModules != 0 {
		t.Errorf("filtered accounting = %+v", mc)
	}
}

// TestModuleCodeHotPriorityUnderBudgetWithoutFilter verifies that even without
// --capture-active-modules-only, launched/hot modules are retained BEFORE cold
// unlaunched modules when the module code budget overflows.
func TestModuleCodeHotPriorityUnderBudgetWithoutFilter(t *testing.T) {
	var specs []struct {
		id      uint32
		kernels []string
		size    int
	}
	for i := uint32(1); i <= 100; i++ {
		specs = append(specs, struct {
			id      uint32
			kernels []string
			size    int
		}{id: i, kernels: []string{fmt.Sprintf("cold_%d", i)}, size: 4096})
	}
	specs = append(specs,
		struct {
			id      uint32
			kernels []string
			size    int
		}{id: 101, kernels: []string{"hot_primary"}, size: 4096},
		struct {
			id      uint32
			kernels []string
			size    int
		}{id: 102, kernels: []string{"hot_secondary"}, size: 4096},
	)
	scratch, mods := makeModuleScratch(t, specs)
	out := filepath.Join(t.TempDir(), "priority.pprof")
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
		Activities: []captureActivity{
			{Subtype: "kernel", Name: "hot_primary", Valid: true, Start: 1000, End: 9000, ModuleID: 101},
			{Subtype: "kernel", Name: "hot_secondary", Valid: true, Start: 9000, End: 11000, ModuleID: 102},
		},
	}
	// Budget holds 4 modules (16 KiB): must keep BOTH hot modules (101, 102) + 2 cold ones.
	if _, err := writeCapture(out, res, captureArtifactBudget{ModuleCodeBudget: 16 * 1024}); err != nil {
		t.Fatalf("writeCapture priority: %v", err)
	}
	c, status := readWrittenCapture(t, out)
	if len(c.Modules) != 4 {
		t.Fatalf("stored modules = %d, want 4", len(c.Modules))
	}
	gotIDs := map[uint32]bool{}
	for _, m := range c.Modules {
		gotIDs[m.DriverID] = true
	}
	if !gotIDs[101] || !gotIDs[102] {
		t.Errorf("hot modules 101 and 102 were not prioritized: got %v", gotIDs)
	}
	if status.ModuleCode == nil || status.ModuleCode.SkippedByBudgetModules != 98 {
		t.Errorf("accounting = %+v, want 98 skipped by budget", status.ModuleCode)
	}
}

// TestModuleCodeReportingAcrossTopKernelsAdvise checks that top
// (reportMissingModuleCode), kernels (KernelReport), and advise (advise.Report)
// all expose exact transparent coverage for both budget-dropped and
// filter-skipped captures.
func TestModuleCodeReportingAcrossTopKernelsAdvise(t *testing.T) {
	// Build a real capture with a journal + 10 modules (2 active, 8 cold),
	// first with budget drop, then with active-only filter.
	scratch, mods := makeModuleScratch(t, []struct {
		id      uint32
		kernels []string
		size    int
	}{
		{id: 1, kernels: []string{"cold_a"}, size: 4096},
		{id: 2, kernels: []string{"cold_b"}, size: 4096},
		{id: 3, kernels: []string{"cold_c"}, size: 4096},
		{id: 4, kernels: []string{"hot_kernel"}, size: 4096},
	})
	journalPath := filepath.Join(scratch, "process-1000-1", "capture.journal")
	appendRecords(t, journalPath, moduleSessionID(t), 1000, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","modules":"collected"}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"hot_kernel","valid":true,"start":1000,"end":5000,"device":0,"correlation":1,"module_id":4}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
	})

	baseRes := captureResult{
		Protocol:        1,
		Session:         moduleSession,
		State:           captureStateFinalized,
		Outcome:         captureOutcomeCollected,
		RunCompleteness: runComplete,
		CaptureSuccess:  true,
		TransportReady:  true,
		TargetPID:       1000,
		ScratchDir:      scratch,
		Modules:         mods,
		Activities:      []captureActivity{{Subtype: "kernel", Name: "hot_kernel", Valid: true, Start: 1000, End: 5000, ModuleID: 4}},
		ActivityRecords: 1,
	}

	// Case 1: Active-only filter skips 3 cold modules, keeps hot_kernel.
	outFiltered := filepath.Join(t.TempDir(), "filtered-report.pprof")
	if _, err := writeCapture(outFiltered, baseRes, captureArtifactBudget{
		ModuleCodeBudget:     8 * 1024,
		CaptureActiveModules: true,
	}); err != nil {
		t.Fatal(err)
	}
	cFilt, _ := readWrittenCapture(t, outFiltered)

	var topBuf bytes.Buffer
	reportMissingModuleCode(&topBuf, cFilt)
	if !strings.Contains(topBuf.String(), "skipped 3 by filter") || !strings.Contains(topBuf.String(), "stored 1/4") {
		t.Errorf("top reportMissingModuleCode = %q, want stored 1/4 and skipped 3 by filter", topBuf.String())
	}

	kr, err := kernelReport(cFilt, regexp.MustCompile(""), compareOptions{phase: -1, allowUnresolved: true}, kernelOptions{sort: "time"})
	if err != nil {
		t.Fatalf("kernelReport: %v", err)
	}
	if kr.ModuleCode == nil || kr.ModuleCode.SkippedByFilterModules != 3 || kr.ModuleCode.StoredModules != 1 {
		t.Errorf("kernels ModuleCode = %+v", kr.ModuleCode)
	}
	if !strings.Contains(strings.Join(kr.Coverage, "\n"), "skipped 3 by filter") {
		t.Errorf("kernels Coverage = %q, want skipped 3 by filter", kr.Coverage)
	}

	ar, err := advise.Analyze(cFilt)
	if err != nil {
		t.Fatalf("advise.Analyze filtered: %v", err)
	}
	if ar.ModuleCode == nil || ar.ModuleCode.SkippedByFilterModules != 3 {
		t.Errorf("advise ModuleCode = %+v", ar.ModuleCode)
	}
	if !strings.Contains(ar.Markdown(), "Module code coverage") || !strings.Contains(ar.Markdown(), "skipped 3 by filter") {
		t.Errorf("advise Markdown missing coverage note:\n%s", ar.Markdown())
	}
	for _, it := range ar.Items {
		if it.Rule == "missing-module-code" {
			t.Errorf("active-only capture with 100%% active code emitted false missing-module-code alarm: %+v", it)
		}
	}

	// Case 2: Budget overflow drops 2 modules (only 8 KiB budget for 4x4 KiB modules).
	outBudget := filepath.Join(t.TempDir(), "budget-report.pprof")
	if _, err := writeCapture(outBudget, baseRes, captureArtifactBudget{
		ModuleCodeBudget: 8 * 1024,
	}); err != nil {
		t.Fatal(err)
	}
	cBud, _ := readWrittenCapture(t, outBudget)

	topBuf.Reset()
	reportMissingModuleCode(&topBuf, cBud)
	if !strings.Contains(topBuf.String(), "skipped 2 by budget") {
		t.Errorf("top reportMissingModuleCode (budget) = %q, want skipped 2 by budget", topBuf.String())
	}

	kr2, err := kernelReport(cBud, regexp.MustCompile(""), compareOptions{phase: -1, allowUnresolved: true}, kernelOptions{sort: "time"})
	if err != nil {
		t.Fatalf("kernelReport budget: %v", err)
	}
	if kr2.ModuleCode == nil || kr2.ModuleCode.SkippedByBudgetModules != 2 {
		t.Errorf("kernels ModuleCode (budget) = %+v", kr2.ModuleCode)
	}
	if !strings.Contains(strings.Join(kr2.Coverage, "\n"), "skipped 2 by budget") {
		t.Errorf("kernels Coverage (budget) = %q, want skipped 2 by budget", kr2.Coverage)
	}

	ar2, err := advise.Analyze(cBud)
	if err != nil {
		t.Fatalf("advise.Analyze budget: %v", err)
	}
	if ar2.ModuleCode == nil || ar2.ModuleCode.SkippedByBudgetModules != 2 {
		t.Errorf("advise ModuleCode (budget) = %+v", ar2.ModuleCode)
	}
	foundMissing := false
	for _, it := range ar2.Items {
		if it.Rule == "missing-module-code" {
			foundMissing = true
			if !strings.Contains(it.ActionableRecommendation, "--module-code-budget") {
				t.Errorf("recommendation = %q, want --module-code-budget", it.ActionableRecommendation)
			}
		}
	}
	if !foundMissing {
		t.Errorf("advise did not emit missing-module-code item on budget overflow")
	}
}

// TestAgentModuleTotalBudgetStub drives the real C agent stub with 20 modules
// (16 bytes each = 320 bytes): a 64-byte budget drops 16 modules, while raising
// --module-code-budget to 512 bytes retains all 20, with zero NativeKnobMismatch.
func TestAgentModuleTotalBudgetStub(t *testing.T) {
	target := stubAgentTarget(t)
	for _, tc := range []struct {
		name        string
		budget      int64
		wantStored  int
		wantOmitted int
	}{
		{"tight budget drops excess", 64, 4, 16},
		{"raised budget retains all", 512, 20, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := runCapture(t.Context(), captureOptions{
				command:          []string{target, "modules", "20", "1"},
				Env:              []string{"PATH=" + os.Getenv("PATH")},
				NoInject:         true,
				ModuleCodeBudget: tc.budget,
				Stdout:           io.Discard,
				DrainTimeout:     time.Second,
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(res.NativeKnobMismatch) != 0 {
				t.Errorf("NativeKnobMismatch = %q", res.NativeKnobMismatch)
			}
			var stored, omitted int
			for _, m := range res.Modules {
				if m.Stored {
					stored++
				} else if m.Reason == "over total module budget" {
					omitted++
				}
			}
			if stored != tc.wantStored || omitted != tc.wantOmitted {
				t.Errorf("stored=%d omitted=%d, want %d / %d", stored, omitted, tc.wantStored, tc.wantOmitted)
			}
		})
	}
}

// TestWriteCapturePersistsModuleCodeToCallerAndStdout verifies that
// writeCaptureWithProgress writes ModuleCode and filtered Modules back onto the
// caller's *captureResult so projectionNotes(result) and stdout status JSON
// both surface module code accounting.
func TestWriteCapturePersistsModuleCodeToCallerAndStdout(t *testing.T) {
	scratch, mods := makeModuleScratch(t, []struct {
		id      uint32
		kernels []string
		size    int
	}{
		{id: 1, kernels: []string{"hot_k"}, size: 4096},
		{id: 2, kernels: []string{"cold_k"}, size: 4096},
	})
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
		Activities: []captureActivity{
			{Subtype: "kernel", Name: "hot_k", ModuleID: 1, Start: 1000, End: 2000, Valid: true},
		},
	}
	out := filepath.Join(t.TempDir(), "persist.pprof")
	budget := captureArtifactBudget{CaptureActiveModules: true, ModuleCodeBudget: 64 * 1024}
	if _, err := writeCaptureWithProgress(out, &res, budget, nil); err != nil {
		t.Fatalf("writeCaptureWithProgress: %v", err)
	}
	if res.ModuleCode == nil {
		t.Fatal("caller result.ModuleCode is nil after writeCaptureWithProgress")
	}
	if res.ModuleCode.StoredModules != 1 || res.ModuleCode.SkippedByFilterModules != 1 {
		t.Fatalf("caller result.ModuleCode = %+v, want 1 stored / 1 skipped by filter", res.ModuleCode)
	}
	if res.Modules[1].Stored {
		t.Errorf("caller result.Modules[1].Stored = true, want false after active-module filter")
	}
	notes := projectionNotes(res)
	if !strings.Contains(notes, "module code coverage:") || !strings.Contains(notes, "skipped 1 by filter") {
		t.Errorf("projectionNotes(res) = %q, want module code coverage note", notes)
	}
	var stdout bytes.Buffer
	if err := json.NewEncoder(&stdout).Encode(compactCaptureStatus(res)); err != nil {
		t.Fatal(err)
	}
	var decoded struct {
		ModuleCode *capturefiles.ModuleCodeAccounting `json:"module_code"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
		t.Fatalf("unmarshal stdout status: %v", err)
	}
	if decoded.ModuleCode == nil || decoded.ModuleCode.StoredModules != 1 || decoded.ModuleCode.SkippedByFilterModules != 1 {
		t.Fatalf("stdout status module_code = %+v, want 1 stored / 1 skipped by filter", decoded.ModuleCode)
	}
}

// TestOverFileBytesCubinNotDoubleCountedInMissingModuleCode verifies that a
// cubin exceeding budget.FileBytes is reported once (not twice) by
// capturefiles.MissingModuleCode even though it appears in both status.Modules
// and status.OmittedFiles.
func TestOverFileBytesCubinNotDoubleCountedInMissingModuleCode(t *testing.T) {
	scratch, mods := makeModuleScratch(t, []struct {
		id      uint32
		kernels []string
		size    int
	}{
		{id: 1, kernels: []string{"small_k"}, size: 512},
		{id: 2, kernels: []string{"big_k"}, size: 8192},
	})
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
	}
	out := filepath.Join(t.TempDir(), "over-file-bytes.pprof")
	omitted, err := writeCaptureWithProgress(out, &res, captureArtifactBudget{
		FileBytes:        4096,
		TotalBytes:       1 << 20,
		ModuleCodeBudget: 1 << 20,
	}, nil)
	if err != nil {
		t.Fatalf("writeCaptureWithProgress: %v", err)
	}
	if len(omitted) != 1 {
		t.Fatalf("omitted = %+v, want 1 over-FileBytes cubin", omitted)
	}
	c, status := readWrittenCapture(t, out)
	missing := capturefiles.MissingModuleCode(c)
	if len(missing) != 1 {
		t.Fatalf("MissingModuleCode count = %d (%+v), want exact count 1 (not double-counted)", len(missing), missing)
	}
	if status.ModuleCode == nil || status.ModuleCode.SkippedByBudgetModules != 1 || status.ModuleCode.StoredModules != 1 {
		t.Fatalf("ModuleCode = %+v, want 1 stored / 1 skipped by budget", status.ModuleCode)
	}
}

// TestModuleCodeBudgetEnvAndMaxEntryAlignment verifies:
//  1. CUDAPROF_MODULE_FILE_BYTES exported by captureEnvironment matches
//     captureArtifactBudget{}.effective().ModuleCodeMaxEntry, and when an agent
//     capability reports a lower module_file_bytes (e.g. C agent 16 MiB default),
//     capture-status.json records that effective 16 MiB limit rather than 1 GiB.
//  2. CUDAPROF_MODULE_TOTAL_BYTES from the environment is honored when
//     --module-code-budget is unset so selectModuleAttachments does not truncate
//     back down to 128 MiB, while an explicit --module-code-budget flag wins.
func TestModuleCodeBudgetEnvAndMaxEntryAlignment(t *testing.T) {
	// 1a. Default captureEnvironment exports CUDAPROF_MODULE_FILE_BYTES equal to effective ModuleCodeMaxEntry.
	eff := captureArtifactBudget{}.effective()
	env := captureEnvironment(captureOptions{}, "s", "d")
	if got := lookupEnv(env, "CUDAPROF_MODULE_FILE_BYTES"); got != strconv.FormatInt(eff.ModuleCodeMaxEntry, 10) {
		t.Errorf("default CUDAPROF_MODULE_FILE_BYTES = %q, want %d", got, eff.ModuleCodeMaxEntry)
	}

	// 1b. When agent capability reports 16 MiB module_file_bytes, status.ModuleCode.MaxEntryBytes reconciles to 16 MiB.
	const agentDefault16MiB = 16 << 20
	scratch, mods := makeModuleScratch(t, []struct {
		id      uint32
		kernels []string
		size    int
	}{
		{id: 1, kernels: []string{"k1"}, size: 1024},
	})
	res := captureResult{
		Protocol:       1,
		Session:        moduleSession,
		State:          captureStateFinalized,
		Outcome:        captureOutcomeCollected,
		CaptureSuccess: true,
		TransportReady: true,
		TargetPID:      1000,
		ScratchDir:     scratch,
		Modules:        mods,
		Capability:     json.RawMessage(fmt.Sprintf(`{"kind":"capability","module_file_bytes":%d,"module_total_bytes":%d}`, agentDefault16MiB, defaultModuleCodeBudget)),
	}
	out := filepath.Join(t.TempDir(), "cap-reconcile.pprof")
	if _, err := writeCaptureWithProgress(out, &res, captureArtifactBudget{}, nil); err != nil {
		t.Fatalf("writeCaptureWithProgress: %v", err)
	}
	if res.ModuleCode == nil || res.ModuleCode.MaxEntryBytes != agentDefault16MiB {
		t.Fatalf("ModuleCode.MaxEntryBytes = %+v, want %d (reconciled with agent capability)", res.ModuleCode, agentDefault16MiB)
	}

	// 2. CUDAPROF_MODULE_TOTAL_BYTES is honored when --module-code-budget is unset.
	t.Setenv("CUDAPROF_MODULE_TOTAL_BYTES", "512MiB")
	oEnv, err := parseCaptureArgs([]string{"--", "true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs with CUDAPROF_MODULE_TOTAL_BYTES: %v", err)
	}
	if oEnv.ModuleCodeBudget != 512<<20 {
		t.Fatalf("ModuleCodeBudget from env = %d, want %d", oEnv.ModuleCodeBudget, 512<<20)
	}
	envFromParsed := captureEnvironment(oEnv, "s", "d")
	if got := lookupEnv(envFromParsed, "CUDAPROF_MODULE_TOTAL_BYTES"); got != strconv.FormatInt(512<<20, 10) {
		t.Errorf("captureEnvironment CUDAPROF_MODULE_TOTAL_BYTES = %q, want %d", got, 512<<20)
	}
	// Explicit --module-code-budget overrides CUDAPROF_MODULE_TOTAL_BYTES.
	oFlag, err := parseCaptureArgs([]string{"--module-code-budget=256M", "--", "true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs with flag overriding env: %v", err)
	}
	if oFlag.ModuleCodeBudget != 256<<20 {
		t.Errorf("ModuleCodeBudget from flag = %d, want %d", oFlag.ModuleCodeBudget, 256<<20)
	}
	// Invalid env value fails clearly.
	t.Setenv("CUDAPROF_MODULE_TOTAL_BYTES", "not-a-size")
	if _, err := parseCaptureArgs([]string{"--", "true"}); err == nil {
		t.Errorf("parseCaptureArgs accepted invalid CUDAPROF_MODULE_TOTAL_BYTES")
	}
}

// TestSelectModuleAttachmentsInt64OverflowGuard verifies that summing large
// attachment sizes against ModuleCodeBudget cannot overflow signed int64.
func TestSelectModuleAttachmentsInt64OverflowGuard(t *testing.T) {
	raw := []captureAttachment{
		{name: "worker-process-1-module-0000-id1.cubin", size: math.MaxInt64 - 100},
		{name: "worker-process-1-module-0001-id2.cubin", size: 200},
	}
	res := &captureResult{}
	budget := captureArtifactBudget{
		FileBytes:          math.MaxInt64,
		TotalBytes:         math.MaxInt64,
		ModuleCodeBudget:   math.MaxInt64,
		ModuleCodeMaxEntry: math.MaxInt64,
	}
	_, selected, _, acc, err := selectModuleAttachments(raw, res, budget, true)
	if err != nil {
		t.Fatalf("selectModuleAttachments: %v", err)
	}
	if len(selected) != 1 || selected[0].name != raw[0].name {
		t.Fatalf("selected = %+v, want only first module (second would overflow int64)", selected)
	}
	if acc == nil || acc.StoredModules != 1 || acc.SkippedByBudgetModules != 1 {
		t.Fatalf("acc = %+v, want 1 stored / 1 skipped by budget", acc)
	}
}
