package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// A registerLaunch is one launch of a kernel with the given registers per
// thread and threads per block; zero registers leaves them unrecorded.
type registerLaunch struct {
	kernel             string
	registers, threads uint32
}

func registerCapture(ls ...registerLaunch) *cudaprof.Capture {
	j := newCaseJournal()
	at := int64(1000 * us)
	for i, l := range ls {
		rec := map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": l.kernel,
			"start": at, "end": at + 10*us, "correlation": i + 1,
			"grid_x": 4, "grid_y": 1, "grid_z": 1, "block_x": l.threads, "block_y": 1, "block_z": 1,
			"dynamic_shared_memory": 0, "static_shared_bytes": 0,
		}
		if l.registers != 0 {
			rec["registers_per_thread"] = l.registers
		}
		j.b.append(wire.KindActivity, rec)
		at += 11 * us
	}
	return j.capture(phaseStatus(999*us, uint64(at)))
}

// TestCaseCompareRegisters is the register budget across two captures on a
// device with 65,536 registers, 48 warps and at most 24 blocks per SM.
//
//	k1  32 -> 64 regs at 256 threads: 8,192 -> 16,384 a block; 6 blocks (warps) -> 4 (registers)
//	k2  64 -> 32 regs at 512 threads: 32,768 -> 16,384 a block; 2 blocks -> 3 (warps)
//	k3  24 -> 26 regs at 32 threads: the block limit holds both
//	k4  60 -> 70 regs at 1024 threads: 61,440 -> 71,680 a block, more than an SM has
//	k5  40 regs at 128 threads in both
//	k6  registers not recorded
//	k7  base only
func TestCaseCompareRegisters(t *testing.T) {
	dir := t.TempDir()
	base := writeCaseCapture(t, dir, "base.pprof", registerCapture(
		registerLaunch{"k1", 32, 256}, registerLaunch{"k2", 64, 512}, registerLaunch{"k3", 24, 32}, registerLaunch{"k4", 60, 1024},
		registerLaunch{"k5", 40, 128}, registerLaunch{"k6", 0, 128}, registerLaunch{"k7", 16, 64}))
	target := writeCaseCapture(t, dir, "target.pprof", registerCapture(
		registerLaunch{"k1", 64, 256}, registerLaunch{"k2", 32, 512}, registerLaunch{"k3", 26, 32}, registerLaunch{"k4", 70, 1024},
		registerLaunch{"k5", 40, 128}, registerLaunch{"k6", 0, 128}))

	var out bytes.Buffer
	if err := runCompareCommand([]string{"-json", "-arch", "sm_121", base, target}, &out); err != nil {
		t.Fatal(err)
	}
	var c Comparison
	if err := json.Unmarshal(out.Bytes(), &c); err != nil {
		t.Fatal(err)
	}
	reg := c.Registers
	if reg == nil {
		t.Fatal("no register comparison")
	}
	if reg.Arch != "sm_121" || reg.RegistersPerSM != 65536 || reg.Unchanged != 1 || reg.Unrecorded != 1 {
		t.Errorf("arch %s, %d registers per SM, %d unchanged, %d unrecorded; want sm_121, 65536, 1, 1", reg.Arch, reg.RegistersPerSM, reg.Unchanged, reg.Unrecorded)
	}
	type row struct {
		op, status         string
		baseFile, file     int64
		baseBlocks, blocks int
	}
	want := []row{
		{"k4", registersExceeds, 61440, 71680, 1, 0},
		{"k1", registersDropped, 8192, 16384, 6, 4},
		{"k2", registersRose, 32768, 16384, 2, 3},
		{"k3", registersChanged, 768, 832, 24, 24},
	}
	if len(reg.Ops) != len(want) {
		t.Fatalf("%d register rows, want %d: %+v", len(reg.Ops), len(want), reg.Ops)
	}
	for i, w := range want {
		o := reg.Ops[i]
		if o.Base.RegisterFile == nil || o.Target.RegisterFile == nil || o.Base.BlocksPerSM == nil || o.Target.BlocksPerSM == nil {
			t.Errorf("row %d (%s) has an unknown: %+v", i, o.Op, o)
			continue
		}
		got := row{o.Op, o.Status, *o.Base.RegisterFile, *o.Target.RegisterFile, *o.Base.BlocksPerSM, *o.Target.BlocksPerSM}
		if got != w {
			t.Errorf("row %d = %+v, want %+v", i, got, w)
		}
		if o.Target.Exceeds != (w.status == registersExceeds) || o.Base.Exceeds {
			t.Errorf("%s: exceeds base %v target %v", o.Op, o.Base.Exceeds, o.Target.Exceeds)
		}
	}

	var text bytes.Buffer
	if err := runCompareCommand([]string{"-arch", "sm_121", base, target}, &text); err != nil {
		t.Fatal(err)
	}
	at := strings.Index(text.String(), "\nregisters, base -> target")
	if at < 0 {
		t.Fatalf("no register section:\n%s", text.String())
	}
	section, _, _ := strings.Cut(text.String()[at+1:], "\n\n")
	checkGolden(t, filepath.Join("testdata", "kernels", "compare-registers.txt"), []byte(section+"\n"))

	// A device with no probed table is unknown: no limit is assumed for it.
	out.Reset()
	if err := runCompareCommand([]string{"-json", "-arch", "sm_90", base, target}, &out); err != nil {
		t.Fatal(err)
	}
	c = Comparison{}
	if err := json.Unmarshal(out.Bytes(), &c); err != nil {
		t.Fatal(err)
	}
	if reg := c.Registers; reg.RegistersPerSM != 0 || len(reg.Ops) != 4 {
		t.Fatalf("sm_90: %d registers per SM, %d rows; want 0 and the 4 changed ops", reg.RegistersPerSM, len(reg.Ops))
	}
	for _, o := range c.Registers.Ops {
		if o.Status != registersChanged || o.Target.BlocksPerSM != nil || o.Target.Exceeds {
			t.Errorf("sm_90 %s: status %s, blocks %v, exceeds %v; want CHANGED with blocks unknown", o.Op, o.Status, o.Target.BlocksPerSM, o.Target.Exceeds)
		}
	}
}

// TestCaseCompareRegistersSM103Probed verifies compare_registers against probed
// GB300 Max-Q sm_103 / sm_103a limits: 65536 regs/SM, 64 warps/SM, 32 blocks/SM,
// EXCEEDS_SM / BLOCKS_DROPPED / BLOCKS_ROSE / CHANGED classification, and <=N
// TMEM upper-bound rendering instead of "no probed device table holds sm_103".
func TestCaseCompareRegistersSM103Probed(t *testing.T) {
	registerGB300MaxQProbed(t)

	dir := t.TempDir()
	baseCap := registerCapture(
		registerLaunch{"k1", 32, 256}, registerLaunch{"k2", 64, 512}, registerLaunch{"k3", 24, 32}, registerLaunch{"k4", 60, 1024},
		registerLaunch{"k5", 40, 128}, registerLaunch{"k6", 0, 128}, registerLaunch{"k7", 16, 64})
	baseCap.Files["capture-provenance.json"] = provenanceFile("sm_103a")
	targetCap := registerCapture(
		registerLaunch{"k1", 64, 256}, registerLaunch{"k2", 32, 512}, registerLaunch{"k3", 26, 32}, registerLaunch{"k4", 70, 1024},
		registerLaunch{"k5", 40, 128}, registerLaunch{"k6", 0, 128})
	targetCap.Files["capture-provenance.json"] = []byte(`{"compute_capability":"10.3"}`)
	base := writeCaseCapture(t, dir, "base.pprof", baseCap)
	target := writeCaseCapture(t, dir, "target.pprof", targetCap)

	var out bytes.Buffer
	if err := runCompareCommand([]string{"-json", base, target}, &out); err != nil {
		t.Fatal(err)
	}
	var c Comparison
	if err := json.Unmarshal(out.Bytes(), &c); err != nil {
		t.Fatal(err)
	}
	reg := c.Registers
	if reg == nil {
		t.Fatal("no register comparison")
	}
	if reg.Arch != "sm_103" || reg.RegistersPerSM != 65536 || reg.Unchanged != 1 || reg.Unrecorded != 1 {
		t.Errorf("arch %s, %d registers per SM, %d unchanged, %d unrecorded; want sm_103, 65536, 1, 1", reg.Arch, reg.RegistersPerSM, reg.Unchanged, reg.Unrecorded)
	}
	type row struct {
		op, status         string
		baseFile, file     int64
		baseBlocks, blocks int
		baseUpper, upper   bool
	}
	want := []row{
		{"k4", registersExceeds, 61440, 71680, 1, 0, true, false},
		{"k1", registersDropped, 8192, 16384, 8, 4, true, true},
		{"k2", registersRose, 32768, 16384, 2, 4, true, true},
		{"k3", registersChanged, 768, 832, 32, 32, true, true},
	}
	if len(reg.Ops) != len(want) {
		t.Fatalf("%d register rows, want %d: %+v", len(reg.Ops), len(want), reg.Ops)
	}
	for i, w := range want {
		o := reg.Ops[i]
		if o.Base.RegisterFile == nil || o.Target.RegisterFile == nil || o.Base.BlocksPerSM == nil || o.Target.BlocksPerSM == nil {
			t.Errorf("row %d (%s) has an unknown: %+v", i, o.Op, o)
			continue
		}
		got := row{o.Op, o.Status, *o.Base.RegisterFile, *o.Target.RegisterFile, *o.Base.BlocksPerSM, *o.Target.BlocksPerSM, o.Base.BlocksPerSMUpperBound, o.Target.BlocksPerSMUpperBound}
		if got != w {
			t.Errorf("row %d = %+v, want %+v", i, got, w)
		}
	}

	var text bytes.Buffer
	if err := runCompareCommand([]string{"-arch", "sm_103a", base, target}, &text); err != nil {
		t.Fatal(err)
	}
	gotText := text.String()
	if strings.Contains(gotText, "no probed device table holds") {
		t.Errorf("unexpected unknown-table message in sm_103a compare output:\n%s", gotText)
	}
	for _, wantSub := range []string{
		"sm_103 (from -arch) has 65536 registers per SM",
		"<=1",
		"<=8",
		"<=4",
		"<=2",
		"<=32",
		"EXCEEDS_SM",
		"BLOCKS_DROPPED",
	} {
		if !strings.Contains(gotText, wantSub) {
			t.Errorf("sm_103a compare text missing %q:\n%s", wantSub, gotText)
		}
	}
}

func TestRegisterSide(t *testing.T) {
	known := func(v uint32) cudaprof.Resource { return cudaprof.Resource{Value: v, Known: true} }
	blocks := func(n int) *int { return &n }
	const perSM = 65536
	for _, tt := range []struct {
		name    string
		res     KernelResources
		perSM   int
		file    int64 // -1 when unknown
		exceeds bool
	}{
		{name: "fits", res: KernelResources{BlocksPerSM: blocks(1), BlocksPerSMLimit: "registers"}, perSM: perSM, file: 61440},
		{name: "exactly an SM", res: KernelResources{Resources: cudaprof.Resources{RegistersPerThread: known(64)}}, perSM: perSM, file: 65536},
		// With resident blocks unknown the product alone decides.
		{name: "product over an SM, blocks unknown", res: KernelResources{Resources: cudaprof.Resources{RegistersPerThread: known(70)}}, perSM: perSM, file: 71680, exceeds: true},
		// The device rounds a warp's registers up: under the product, no block fits.
		{name: "no block fits after rounding", res: KernelResources{Resources: cudaprof.Resources{RegistersPerThread: known(63)}, BlocksPerSM: blocks(0), BlocksPerSMLimit: "registers"}, perSM: perSM, file: 64512, exceeds: true},
		{name: "no block fits for shared memory", res: KernelResources{BlocksPerSM: blocks(0), BlocksPerSMLimit: "shared_memory"}, perSM: perSM, file: 61440},
		{name: "no device table", res: KernelResources{Resources: cudaprof.Resources{RegistersPerThread: known(70)}}, file: 71680},
		{name: "registers vary", res: KernelResources{Resources: cudaprof.Resources{RegistersPerThread: cudaprof.Resource{Value: 70, Known: true, Varies: true}}}, perSM: perSM, file: -1},
		{name: "registers unknown", res: KernelResources{Resources: cudaprof.Resources{RegistersPerThread: cudaprof.Resource{}}}, perSM: perSM, file: -1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			res := tt.res
			if res.RegistersPerThread == (cudaprof.Resource{}) && tt.file >= 0 {
				res.RegistersPerThread = known(60)
			}
			res.ThreadsPerBlock = known(1024)
			got := registerSide(res, tt.perSM)
			file := int64(-1)
			if got.RegisterFile != nil {
				file = *got.RegisterFile
			}
			if file != tt.file || got.Exceeds != tt.exceeds {
				t.Errorf("registers per block %d, exceeds %v; want %d, %v", file, got.Exceeds, tt.file, tt.exceeds)
			}
		})
	}
}

// TestJoinRegistersArch checks that two captures of different devices are
// held against no register file.
func TestJoinRegistersArch(t *testing.T) {
	side := func(arch string) *CompareSide {
		return &CompareSide{arch: arch, archBasis: "capture provenance", resources: map[string]KernelResources{}}
	}
	if c := joinRegisters(side("sm_121"), side("sm_121")); c.Arch != "sm_121" || c.RegistersPerSM != 65536 {
		t.Errorf("same device: arch %q, %d registers per SM; want sm_121, 65536", c.Arch, c.RegistersPerSM)
	}
	if c := joinRegisters(side("sm_121"), side("sm_120")); c.Arch != "" || c.RegistersPerSM != 0 {
		t.Errorf("different devices: arch %q, %d registers per SM; want none", c.Arch, c.RegistersPerSM)
	}
}

func TestCompareStaticSharedChange(t *testing.T) {
	dir := t.TempDir()
	type launch struct {
		kernel string
		shared int // negative when unrecorded
	}
	capture := func(name string, launches ...launch) string {
		j := newCaseJournal()
		at := int64(1000 * us)
		for i, l := range launches {
			rec := map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": l.kernel,
				"start": at, "end": at + 10*us, "correlation": i + 1,
				"grid_x": 512, "grid_y": 1, "grid_z": 1,
				"block_x": 256, "block_y": 1, "block_z": 1,
				"registers_per_thread": 40, "dynamic_shared_memory": 0,
			}
			if l.shared >= 0 {
				rec["static_shared_bytes"] = l.shared
			}
			j.b.append(wire.KindActivity, rec)
			at += 11 * us
		}
		return writeCaseCapture(t, dir, name, j.capture(phaseStatus(999*us, uint64(at))))
	}

	base := capture("base.pprof", launch{"outb", 1024}, launch{"unknown", -1},
		launch{"varies", 128}, launch{"varies", 256}, launch{"equal", 0})
	target := capture("target.pprof", launch{"outb", 0}, launch{"unknown", 0}, launch{"varies", 0}, launch{"equal", 0})
	var out bytes.Buffer
	if err := runCompareCommand([]string{"-json", "-arch", "sm_121", base, target}, &out); err != nil {
		t.Fatal(err)
	}
	var got Comparison
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if got.Registers == nil {
		t.Fatal("no resource comparison")
	}
	changes := got.Registers.StaticSharedChanges
	want := StaticSharedChange{Op: "outb", BaseBytes: 1024, TargetBytes: 0}
	if len(changes) != 1 || changes[0] != want || len(got.Registers.Ops) != 0 {
		t.Fatalf("static shared changes %v, register rows %v; want [%+v] and no register rows", changes, got.Registers.Ops, want)
	}

	out.Reset()
	if err := runCompareCommand([]string{"-arch", "sm_121", base, target}, &out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "static shared memory bytes, base -> target:\n  outb: 1024 -> 0\n") {
		t.Fatalf("static shared change missing from text:\n%s", &out)
	}
}

func TestCompareImageStaticSharedChange(t *testing.T) {
	resources := cudaprof.Resources{RegistersPerThread: known(40), StaticSharedBytes: known(0)}
	baseBytes, targetBytes := 1024, 0
	base := &CompareSide{resources: map[string]KernelResources{
		"outb":     {Resources: resources, imageStaticShared: &baseBytes},
		"no image": {Resources: resources, imageStaticShared: &baseBytes},
	}}
	target := &CompareSide{resources: map[string]KernelResources{
		"outb":     {Resources: resources, imageStaticShared: &targetBytes},
		"no image": {Resources: resources},
	}}
	report := joinRegisters(base, target)
	want := StaticSharedChange{Op: "outb", BaseBytes: 1024, TargetBytes: 0}
	if changes := report.ImageStaticSharedChanges; len(changes) != 1 || changes[0] != want || len(report.StaticSharedChanges) != 0 {
		t.Fatalf("image bytes: %v, launch bytes: %v, want [%+v] and none", changes, report.StaticSharedChanges, want)
	}
	var out bytes.Buffer
	if err := report.write(&out); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "module image shared memory bytes, base -> target:\n  outb: 1024 -> 0\n") {
		t.Fatalf("image shared change missing from text:\n%s", &out)
	}
}
