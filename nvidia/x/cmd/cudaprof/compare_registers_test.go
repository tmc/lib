package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/kernelstat"
)

// A registerLaunch is one launch of a kernel with the given registers per
// thread and threads per block; zero registers leaves them unrecorded.
type registerLaunch struct {
	kernel             string
	registers, threads uint32
}

func registerCapture(ls ...registerLaunch) *cudacapture.Capture {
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
	if err := runCompareCommand([]string{"-json", "-arch", "sm_103", base, target}, &out); err != nil {
		t.Fatal(err)
	}
	c = Comparison{}
	if err := json.Unmarshal(out.Bytes(), &c); err != nil {
		t.Fatal(err)
	}
	if reg := c.Registers; reg.RegistersPerSM != 0 || len(reg.Ops) != 4 {
		t.Fatalf("sm_103: %d registers per SM, %d rows; want 0 and the 4 changed ops", reg.RegistersPerSM, len(reg.Ops))
	}
	for _, o := range c.Registers.Ops {
		if o.Status != registersChanged || o.Target.BlocksPerSM != nil || o.Target.Exceeds {
			t.Errorf("sm_103 %s: status %s, blocks %v, exceeds %v; want CHANGED with blocks unknown", o.Op, o.Status, o.Target.BlocksPerSM, o.Target.Exceeds)
		}
	}
}

func TestRegisterSide(t *testing.T) {
	known := func(v uint32) kernelstat.Resource { return kernelstat.Resource{Value: v, Known: true} }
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
		{name: "exactly an SM", res: KernelResources{Resources: kernelstat.Resources{RegistersPerThread: known(64)}}, perSM: perSM, file: 65536},
		// With resident blocks unknown the product alone decides.
		{name: "product over an SM, blocks unknown", res: KernelResources{Resources: kernelstat.Resources{RegistersPerThread: known(70)}}, perSM: perSM, file: 71680, exceeds: true},
		// The device rounds a warp's registers up: under the product, no block fits.
		{name: "no block fits after rounding", res: KernelResources{Resources: kernelstat.Resources{RegistersPerThread: known(63)}, BlocksPerSM: blocks(0), BlocksPerSMLimit: "registers"}, perSM: perSM, file: 64512, exceeds: true},
		{name: "no block fits for shared memory", res: KernelResources{BlocksPerSM: blocks(0), BlocksPerSMLimit: "shared_memory"}, perSM: perSM, file: 61440},
		{name: "no device table", res: KernelResources{Resources: kernelstat.Resources{RegistersPerThread: known(70)}}, file: 71680},
		{name: "registers vary", res: KernelResources{Resources: kernelstat.Resources{RegistersPerThread: kernelstat.Resource{Value: 70, Known: true, Varies: true}}}, perSM: perSM, file: -1},
		{name: "registers unknown", res: KernelResources{Resources: kernelstat.Resources{RegistersPerThread: kernelstat.Resource{}}}, perSM: perSM, file: -1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			res := tt.res
			if res.RegistersPerThread == (kernelstat.Resource{}) && tt.file >= 0 {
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
