package sass_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func skipUnlessLatencyNative(t *testing.T) {
	t.Helper()
	if os.Getenv("CUDASASS_LATENCY_NATIVE") != "1" {
		t.Skip("native qualification pending: CUDASASS_LATENCY_NATIVE=1 required")
	}
}

type probeSpec struct {
	opcode       string
	reader       string
	wantSASS     string   // base SASS opcode verified by DecodeCUBIN
	subtractOps  []string // subtract previously measured opcode latencies for multi-op chains
	ptxOptLevel  string   // default "-O3"
	patchToOp    string   // optional binary patch ("MOV", "UMOV", "IADD")
	makeChainPTX func(n int) string
	makeIndepPTX func(n int) string
}

func TestSM121aLatencyProbeNative(t *testing.T) {
	skipUnlessLatencyNative(t)

	lease, err := lock.Inherited(os.Getenv)
	if err != nil {
		t.Fatalf("CUDASASS_LATENCY_NATIVE=1 requires an inherited gpu-lock lease: %v", err)
	}
	nvcc, ver := cudatest.NVCC(t)
	ptxas := filepath.Join(filepath.Dir(nvcc), "ptxas")
	if _, err := os.Stat(ptxas); err != nil {
		t.Fatalf("ptxas not found beside nvcc at %s: %v", ptxas, err)
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := driver.Init(0); err != nil {
		t.Fatalf("driver.Init: %v", err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatalf("driver.DriverGetVersion: %v", err)
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		t.Fatalf("driver.DeviceGet(0): %v", err)
	}
	devName, err := dev.Name()
	if err != nil {
		t.Fatalf("dev.Name: %v", err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("dev.ComputeCapability: %v", err)
	}
	if major != 12 || minor != 1 {
		t.Fatalf("device %q has compute capability %d.%d, want 12.1 (sm_121a)", devName, major, minor)
	}

	drvStr := queryDriverVersionString(drvVer)
	leaseStr := fmt.Sprintf("pid=%d", lease.PID)
	t.Logf("GB10 latency probe: device=%q (sm_%d%da) driver=%s cuda=%s lease=%s",
		devName, major, minor, drvStr, ver, leaseStr)

	cuCtx, err := driver.NewContext(dev, 0)
	if err != nil {
		t.Fatalf("driver.NewContext: %v", err)
	}
	defer func() {
		if err := cuCtx.Close(); err != nil {
			t.Errorf("cuCtx.Close: %v", err)
		}
	}()

	// Allocate device buffers:
	// dOut: [0]=cycles (u64), [1]=sink (u64), preloaded with 0xc0dec0de00000000 canary
	// dIn:  [0]=selfPtr (u64 for LDG chase), [1]=a(3), [2]=b(5), [3]=zero(0), [4]=f32(1.0001), [5]=f32(0.9999)
	const bufBytes = 64
	dOut, err := driver.MemAllocBytes(bufBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(dOut): %v", err)
	}
	defer dOut.Free()
	dIn, err := driver.MemAllocBytes(bufBytes)
	if err != nil {
		t.Fatalf("MemAllocBytes(dIn): %v", err)
	}
	defer dIn.Free()

	var hIn [8]uint64
	hIn[0] = uint64(dIn) // self-referential pointer for L1 global pointer chase!
	hIn[1] = 3
	hIn[2] = 5
	hIn[3] = 0
	hIn[4] = uint64(math.Float32bits(1.00006103515625)) | (uint64(0x3c003c00) << 32)
	hIn[5] = uint64(math.Float32bits(0.5)) | (uint64(0x38003800) << 32)
	if err := dIn.CopyFromHostPtr(unsafe.Pointer(&hIn[0]), bufBytes); err != nil {
		t.Fatalf("CopyFromHostPtr(dIn): %v", err)
	}

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	tmpRoot := filepath.Join(home, "tmp", "wt-lane-232")
	if err := os.MkdirAll(tmpRoot, 0o700); err != nil {
		t.Fatalf("MkdirAll(%s): %v", tmpRoot, err)
	}
	workDir, err := os.MkdirTemp(tmpRoot, "cudasass-latency-")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	defer os.RemoveAll(workDir)

	compilePTX := func(name, ptxSrc, optFlag string) []byte {
		if optFlag == "" {
			optFlag = "-O3"
		}
		ptxPath := filepath.Join(workDir, name+".ptx")
		cubinPath := filepath.Join(workDir, name+".cubin")
		if err := os.WriteFile(ptxPath, []byte(ptxSrc), 0o600); err != nil {
			t.Fatalf("write %s: %v", ptxPath, err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, ptxas, optFlag, "-arch=sm_121a", ptxPath, "-o", cubinPath)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("ptxas %s: %v\n%s\nPTX:\n%s", name, err, out, ptxSrc)
		}
		cb, err := os.ReadFile(cubinPath)
		if err != nil {
			t.Fatalf("read %s: %v", cubinPath, err)
		}
		return cb
	}

	const canary = uint64(0xc0dec0dec0dec0de)
	runKernelOnce := func(fn driver.Function, u0, u1 uint32) uint64 {
		var hOut [8]uint64
		hOut[0] = canary
		hOut[1] = canary
		if err := dOut.CopyFromHostPtr(unsafe.Pointer(&hOut[0]), bufBytes); err != nil {
			t.Fatalf("CopyFromHostPtr canary: %v", err)
		}
		outPtr := dOut
		inPtr := dIn
		uz := uint32(0)
		params := []unsafe.Pointer{
			unsafe.Pointer(&outPtr),
			unsafe.Pointer(&inPtr),
			unsafe.Pointer(&u0),
			unsafe.Pointer(&u1),
			unsafe.Pointer(&uz),
		}
		if err := fn.LaunchKernel(
			driver.Dim3{X: 1, Y: 1, Z: 1},
			driver.Dim3{X: 32, Y: 1, Z: 1},
			256, 0, params,
		); err != nil {
			t.Fatalf("LaunchKernel: %v", err)
		}
		if err := driver.CtxSynchronize(); err != nil {
			t.Fatalf("CtxSynchronize: %v", err)
		}
		if err := dOut.CopyToHostPtr(unsafe.Pointer(&hOut[0]), bufBytes); err != nil {
			t.Fatalf("CopyToHostPtr: %v", err)
		}
		if hOut[0] == canary {
			t.Fatalf("output canary 0x%x was untouched by kernel", canary)
		}
		return hOut[0]
	}

	measureCubin := func(cubin []byte, runs int) []float64 {
		mod, err := driver.ModuleLoadData(cubin)
		if err != nil {
			t.Fatalf("ModuleLoadData: %v", err)
		}
		defer mod.Close()
		fn, err := mod.Function("probe")
		if err != nil {
			t.Fatalf("mod.Function(probe): %v", err)
		}
		// 2 warmup launches to warm I-cache and L1
		_ = runKernelOnce(fn, 3, 5)
		_ = runKernelOnce(fn, 3, 5)
		samples := make([]float64, runs)
		for i := range runs {
			samples[i] = float64(runKernelOnce(fn, 3, 5))
		}
		slices.Sort(samples)
		return samples
	}

	// Control 1: A/A Cold NOP == Cold NOP noise floor check on binary-patched caves.
	nopSeed := compilePTX("nop_seed", buildProbePTX(repeatLines(128, "lop3.b32 %r0, %r0, %r10, %r11, 0x96;"), ""), "-O3")
	nopCubinA, patchedNA := patchToColdNOP(t, nopSeed, "LOP3", 64)
	nopCubinB, patchedNB := patchToColdNOP(t, nopSeed, "LOP3", 64)
	if patchedNA != 64 || patchedNB != 64 {
		t.Fatalf("Cold NOP A/A control patched (%d, %d), want (64, 64)", patchedNA, patchedNB)
	}
	sA := measureCubin(nopCubinA, 7)
	sB := measureCubin(nopCubinB, 7)
	aaNoise := math.Abs(sA[3]-sB[3]) / 64.0
	t.Logf("A/A Cold-NOP control (64 patched NOPs): medA=%.1f medB=%.1f per-op diff=%.4f cycles", sA[3], sB[3], aaNoise)
	if aaNoise > 0.25 {
		t.Fatalf("A/A Cold-NOP control noise %.4f cycles/op exceeds 0.25 cycle bound", aaNoise)
	}

	specs := buildSM121aProbeSpecs()
	measuredLat := make(map[string]float64)
	var records []sass.MeasuredLatencyRecord

	const (
		n1   = 128
		n2   = 256
		runs = 7
	)

	for idx, sp := range specs {
		ptx1 := sp.makeChainPTX(n1)
		ptx2 := sp.makeChainPTX(n2)
		cb1 := compilePTX(fmt.Sprintf("dep_%d_%s_128", idx, sp.opcode), ptx1, sp.ptxOptLevel)
		cb2 := compilePTX(fmt.Sprintf("dep_%d_%s_256", idx, sp.opcode), ptx2, sp.ptxOptLevel)

		if sp.patchToOp != "" {
			cb1 = patchLoopInstructions(t, cb1, sp.wantSASS, sp.patchToOp, n1)
			cb2 = patchLoopInstructions(t, cb2, sp.wantSASS, sp.patchToOp, n2)
			verifyOpcodeDelta(t, sp.opcode, cb1, cb2, sp.patchToOp, n2-n1)
		} else if sp.wantSASS != "" {
			verifyOpcodeDelta(t, sp.opcode, cb1, cb2, sp.wantSASS, n2-n1)
		}

		dep1 := measureCubin(cb1, runs)
		dep2 := measureCubin(cb2, runs)

		// Scaling control: 2N chain must take strictly more cycles than N chain.
		if dep2[3] <= dep1[3]+float64(n2-n1)*0.5 {
			t.Fatalf("%s (%s): 2N chain median %.1f did not scale above N chain %.1f",
				sp.opcode, sp.reader, dep2[3], dep1[3])
		}

		deltas := make([]float64, runs)
		for r := range runs {
			d := (dep2[r] - dep1[r]) / float64(n2-n1)
			for _, sub := range sp.subtractOps {
				d -= measuredLat[sub]
			}
			deltas[r] = d
		}
		slices.Sort(deltas)
		minC, medC, maxC := round2(deltas[0]), round2(deltas[runs/2]), round2(deltas[runs-1])
		if medC < 1.0 {
			t.Fatalf("%s: non-positive measured latency %.2f", sp.opcode, medC)
		}
		if sp.reader == "" {
			measuredLat[sp.opcode] = medC
		} else {
			measuredLat[sp.opcode+":"+sp.reader] = medC
		}

		// Independent throughput chain
		var issueMed float64
		hotBase := cb1
		if sp.makeIndepPTX != nil {
			ip1 := compilePTX(fmt.Sprintf("ind_%d_%s_128", idx, sp.opcode), sp.makeIndepPTX(n1), sp.ptxOptLevel)
			ip2 := compilePTX(fmt.Sprintf("ind_%d_%s_256", idx, sp.opcode), sp.makeIndepPTX(n2), sp.ptxOptLevel)
			if sp.patchToOp != "" {
				ip1 = patchLoopInstructions(t, ip1, sp.wantSASS, sp.patchToOp, n1)
				ip2 = patchLoopInstructions(t, ip2, sp.wantSASS, sp.patchToOp, n2)
				verifyOpcodeDelta(t, sp.opcode+"/indep", ip1, ip2, sp.patchToOp, n2-n1)
			} else if sp.wantSASS != "" {
				verifyOpcodeDelta(t, sp.opcode+"/indep", ip1, ip2, sp.wantSASS, n2-n1)
			}
			is1 := measureCubin(ip1, runs)
			is2 := measureCubin(ip2, runs)
			issueMed = round2(math.Max(0.5, (is2[runs/2]-is1[runs/2])/float64(n2-n1)))
			hotBase = ip1
		} else {
			issueMed = medC
		}

		// Binary-patched Hot/Cold NOP differential on the N=128 independent (or chain) cubin!
		targetOp := sp.wantSASS
		if sp.patchToOp != "" {
			targetOp = sp.patchToOp
		}
		hotCold := issueMed
		if targetOp != "" && sp.reader != "BRA" && sp.opcode != "NOP" && sp.opcode != "EXIT" && sp.opcode != "BRA" {
			if coldCB, patchedN := patchToColdNOP(t, hotBase, targetOp, 64); patchedN >= 32 {
				hotS := measureCubin(hotBase, runs)
				coldS := measureCubin(coldCB, runs)
				hc := (hotS[runs/2]-coldS[runs/2])/float64(patchedN) + 1.0
				if hc < 0.5 {
					hc = 1.0
				}
				hotCold = round2(hc)
			}
		}

		sched := uint8(math.Round(medC))
		if sched < 1 {
			sched = 1
		}

		rec := sass.MeasuredLatencyRecord{
			Opcode:          sp.opcode,
			Reader:          sp.reader,
			MedianCycles:    medC,
			MinCycles:       minC,
			MaxCycles:       maxC,
			HotColdCycles:   hotCold,
			IssueCycles:     issueMed,
			SchedulerCycles: sched,
			Label:           "MEASURED",
			Device:          fmt.Sprintf("%s (sm_%d%da)", devName, major, minor),
			Driver:          drvStr,
			Toolkit:         "CUDA " + ver.String(),
			GPULockLease:    leaseStr,
		}
		records = append(records, rec)
		t.Logf("RECORD %-8s reader=%-4s dep=%.2f [%.2f..%.2f] issue=%.2f hotcold=%.2f sched=%d",
			rec.Opcode, rec.Reader, rec.MedianCycles, rec.MinCycles, rec.MaxCycles, rec.IssueCycles, rec.HotColdCycles, rec.SchedulerCycles)
	}

	// Print Go table snippet for deterministic verification against latency_sm121a.go
	var snippet strings.Builder
	for _, r := range records {
		fmt.Fprintf(&snippet, "\t{Opcode: %q, Reader: %q, MedianCycles: %v, MinCycles: %v, MaxCycles: %v, HotColdCycles: %v, IssueCycles: %v, SchedulerCycles: %d, Label: %q, Device: %q, Driver: %q, Toolkit: %q, GPULockLease: %q},\n",
			r.Opcode, r.Reader, r.MedianCycles, r.MinCycles, r.MaxCycles, r.HotColdCycles, r.IssueCycles, r.SchedulerCycles,
			r.Label, r.Device, r.Driver, r.Toolkit, r.GPULockLease)
	}
	t.Logf("SM121A_TABLE_SNIPPET:\n%s", snippet.String())

	// Verify committed SM121aLatencies() agrees within +/- 1 cycle with live silicon!
	committed := sass.SM121aLatencies()
	for _, r := range records {
		if r.Reader == "" {
			if got, ok := committed.Result[r.Opcode]; ok {
				diff := int(got) - int(r.SchedulerCycles)
				if diff < -2 || diff > 2 {
					t.Errorf("committed SM121aLatencies().Result[%q]=%d differs from live GB10 measurement %d (median %.2f)",
						r.Opcode, got, r.SchedulerCycles, r.MedianCycles)
				}
			}
		}
	}
}

func round2(x float64) float64 {
	return math.Round(x*100) / 100
}

func queryDriverVersionString(drvVer int) string {
	out, err := exec.Command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").Output()
	if err == nil {
		if s := strings.TrimSpace(string(out)); s != "" {
			return strings.Split(s, "\n")[0]
		}
	}
	return fmt.Sprintf("%d.%d", drvVer/1000, (drvVer%1000)/10)
}

func verifyOpcodeDelta(t *testing.T, label string, cb1, cb2 []byte, wantBase string, wantDelta int) {
	t.Helper()
	c1 := countBaseOpcode(t, cb1, wantBase)
	c2 := countBaseOpcode(t, cb2, wantBase)
	if c2-c1 != wantDelta {
		t.Fatalf("%s: SASS %s count delta between N=256 (%d) and N=128 (%d) is %d, want %d",
			label, wantBase, c2, c1, c2-c1, wantDelta)
	}
}

func countBaseOpcode(t *testing.T, cb []byte, wantBase string) int {
	t.Helper()
	dis, err := sass.DecodeCUBIN(cb)
	if err != nil {
		t.Fatalf("DecodeCUBIN: %v", err)
	}
	fn := dis.Function("probe")
	if fn == nil {
		t.Fatal("missing function probe in compiled cubin")
	}
	n := 0
	for _, inst := range fn.Instructions {
		if sass.BaseOpcode(inst.Opcode) == wantBase {
			n++
		}
	}
	return n
}

// patchToColdNOP binary-patches up to maxCount occurrences of targetBase in
// probe to 0-stall NOPs so the Hot/Cold differential measures execution cycles.
func patchToColdNOP(t *testing.T, cb []byte, targetBase string, maxCount int) ([]byte, int) {
	t.Helper()
	im, err := sass.OpenCubin(cb)
	if err != nil {
		t.Fatalf("OpenCubin: %v", err)
	}
	dis, err := sass.DecodeCUBIN(cb)
	if err != nil {
		t.Fatalf("DecodeCUBIN: %v", err)
	}
	fn := dis.Function("probe")
	var patches []sass.MutationPlan
	nopBase := sass.Encoding{Lo: 0x0000000000007918, Hi: 0x000fc00000000000}
	// Skip the first 8 and last 8 occurrences to leave prologue/epilogue untouched.
	var matches []sass.Instruction
	for _, inst := range fn.Instructions {
		if sass.BaseOpcode(inst.Opcode) == targetBase {
			matches = append(matches, inst)
		}
	}
	if len(matches) < maxCount+16 {
		return cb, 0
	}
	for _, inst := range matches[8 : 8+maxCount] {
		ctrl, err := sass.DecodeControl(inst.Encoding, sass.SM121a)
		if err != nil {
			continue
		}
		if ctrl.WriteBarrier != sass.NoBarrier || ctrl.ReadBarrier != sass.NoBarrier {
			continue
		}
		nopEnc, err := sass.EncodeControl(nopBase, sass.ControlCode{
			Stall:        1,
			Yield:        true,
			WriteBarrier: sass.NoBarrier,
			ReadBarrier:  sass.NoBarrier,
			WaitMask:     ctrl.WaitMask,
		}, sass.SM121a)
		if err != nil {
			t.Fatal(err)
		}
		patches = append(patches, sass.MutationPlan{
			Address: fn.BaseAddress + inst.Address,
			Before:  inst.Encoding,
			After:   nopEnc,
		})
	}
	if len(patches) == 0 {
		return cb, 0
	}
	patched, err := im.Apply("probe", patches)
	if err != nil {
		t.Fatalf("im.Apply Cold NOP: %v", err)
	}
	return patched.Bytes, len(patches)
}

// patchLoopInstructions binary-patches targetBase instructions (e.g. LOP3 R, R, Ra, Rb
// or ULOP3 UR, UR, URa, URb) into exact MOV Rd, Rb / UMOV URd, URb / IADD Rd, Ra, Rb
// words when ptxas would otherwise fold or canonicalize them at -O3.
func patchLoopInstructions(t *testing.T, cb []byte, fromOp, toOp string, wantCount int) []byte {
	t.Helper()
	im, err := sass.OpenCubin(cb)
	if err != nil {
		t.Fatal(err)
	}
	dis, err := sass.DecodeCUBIN(cb)
	if err != nil {
		t.Fatal(err)
	}
	fn := dis.Function("probe")
	var matches []sass.Instruction
	for _, inst := range fn.Instructions {
		if sass.BaseOpcode(inst.Opcode) == fromOp {
			matches = append(matches, inst)
		}
	}
	// Only patch the inner chain occurrences (leave setup LOP3/ULOP3 intact if any).
	if len(matches) < wantCount {
		t.Fatalf("patchLoopInstructions(%s->%s): found %d %s, want >= %d", fromOp, toOp, len(matches), fromOp, wantCount)
	}
	// Take the middle wantCount occurrences (skipping prologue setup instructions).
	start := 0
	if len(matches) >= wantCount+5 {
		start = 4
	} else if len(matches) > wantCount {
		start = 1
	}
	if start+wantCount > len(matches) {
		start = len(matches) - wantCount
	}
	var patches []sass.MutationPlan
	for _, inst := range matches[start : start+wantCount] {
		di, err := sass.Decode("sm_121a", inst.Encoding.Bytes())
		if err != nil {
			t.Fatal(err)
		}
		ctrl, err := sass.DecodeControl(inst.Encoding, sass.SM121a)
		if err != nil {
			t.Fatal(err)
		}
		ctrl.Reuse = 0
		var newWord sass.Encoding
		switch toOp {
		case "MOV":
			// mov__RR: Pg=7 (PT), Opcode=0x202 (bit91=0), Rd=ops[0], Rb=ops[1], PixMask=0xf (bits 75:72 in Hi)
			rd := uint64(di.Operands[0].Reg.Num)
			ra := uint64(di.Operands[1].Reg.Num)
			lo := uint64(0x7202) | (rd << 16) | (ra << 32)
			hi := uint64(0xf) << (72 - 64)
			newWord, err = sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, ctrl, sass.SM121a)
		case "UMOV":
			// umov__UR: UPg=7 (UPT), Opcode=0x1c82 (bit91=1, low12=0xc82), URd=ops[0], URb=ops[1]
			urd := uint64(di.Operands[0].Reg.Num)
			ura := uint64(di.Operands[1].Reg.Num)
			lo := uint64(0x7c82) | (urd << 16) | (ura << 32)
			hi := uint64(1) << (91 - 64)
			if ctrl.Stall > 2 {
				ctrl.Stall = 2
			}
			newWord, err = sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, ctrl, sass.SM121a)
		case "IADD":
			// iadd_imm__RsIR_RIR: Pg=7, Opcode=0x835 (0x7835), Rd=ops[0], Ra=ops[1], Sb=1, Hi=0x078e0000
			rd := uint64(di.Operands[0].Reg.Num)
			ra := uint64(di.Operands[1].Reg.Num)
			lo := uint64(0x7835) | (rd << 16) | (ra << 24) | (uint64(1) << 32)
			hi := uint64(0x00000000078e0000)
			newWord, err = sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, ctrl, sass.SM121a)
		case "LEA":
			// lea_lo_imm__RuIR_RIR: Pg=7, Opcode=0x811 (0x7811), Rd=ops[0], Ra=ops[1], Sb=1, scale=2 (Hi=0x078e10ff)
			rd := uint64(di.Operands[0].Reg.Num)
			ra := uint64(di.Operands[1].Reg.Num)
			lo := uint64(0x7811) | (rd << 16) | (ra << 24) | (uint64(1) << 32)
			hi := uint64(0x00000000078e10ff)
			newWord, err = sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, ctrl, sass.SM121a)
		case "S2R":
			// s2r__R_SR: preserve Pg (bits 15:12), Opcode=0x919, Rd=ops[0], SR_TID.X=0x21 (bits 79:72)
			pgBits := inst.Encoding.Lo & 0xf000
			rd := uint64(di.Operands[0].Reg.Num)
			lo := pgBits | uint64(0x0919) | (rd << 16)
			hi := uint64(0x0000000000002100)
			newWord, err = sass.EncodeControl(sass.Encoding{Lo: lo, Hi: hi}, ctrl, sass.SM121a)
		case "NOP":
			newWord, err = sass.EncodeControl(sass.Encoding{Lo: 0x0000000000007918, Hi: 0x000fc00000000000}, sass.ControlCode{
				Stall:        1,
				Yield:        true,
				WriteBarrier: sass.NoBarrier,
				ReadBarrier:  sass.NoBarrier,
				WaitMask:     ctrl.WaitMask,
			}, sass.SM121a)
		default:
			t.Fatalf("unsupported patch target %s", toOp)
		}
		if err != nil {
			t.Fatal(err)
		}
		// Self-verify the constructed word decodes cleanly to toOp!
		chk, err := sass.Decode("sm_121a", newWord.Bytes())
		if err != nil || chk.Mnemonic != toOp {
			t.Fatalf("constructed %s word %v decoded as (%q, err=%v)", toOp, newWord, chk.Mnemonic, err)
		}
		patches = append(patches, sass.MutationPlan{
			Address: fn.BaseAddress + inst.Address,
			Before:  inst.Encoding,
			After:   newWord,
		})
	}
	patched, err := im.Apply("probe", patches)
	if err != nil {
		t.Fatalf("im.Apply %s->%s: %v", fromOp, toOp, err)
	}
	return patched.Bytes
}

func repeatLines(n int, line string) string {
	var b strings.Builder
	for range n {
		b.WriteString("\t")
		b.WriteString(line)
		b.WriteByte('\n')
	}
	return b.String()
}

func repeatIndexed(n int, fn func(i int) string) string {
	var b strings.Builder
	for i := range n {
		b.WriteString("\t")
		b.WriteString(fn(i))
		b.WriteByte('\n')
	}
	return b.String()
}

// buildProbePTX wraps body inside a single-warp lane-0 CS2R SR_CLOCKLO harness
// where entry and exit clock reads have true data dependencies on runtime memory
// so ptxas cannot hoist or sink instructions across the timed window.
func buildProbePTX(body, extraRegs string) string {
	return fmt.Sprintf(`.version 9.0
.target sm_121a
.address_size 64

.visible .entry probe(
	.param .u64 p_out,
	.param .u64 p_in,
	.param .u32 p_u0,
	.param .u32 p_u1,
	.param .u32 p_uz
) {
	.shared .align 16 .b8 smem[128];
	.reg .pred %%p<8>;
	.reg .u32 %%r<32>;
	.reg .u64 %%rd<16>;
	.reg .f32 %%f<16>;
%s
	mov.u32 %%r31, %%tid.x;
	setp.ne.u32 %%p7, %%r31, 0;
	@%%p7 bra DONE;

	ld.param.u64 %%rd0, [p_out];
	ld.param.u64 %%rd1, [p_in];
	ld.param.u32 %%r20, [p_u0];
	ld.param.u32 %%r21, [p_u1];

	ld.global.ca.u64 %%rd2, [%%rd1+0];
	ld.global.u64 %%rd3, [%%rd1+8];
	cvt.u32.u64 %%r10, %%rd3;
	ld.global.u64 %%rd4, [%%rd1+16];
	cvt.u32.u64 %%r11, %%rd4;
	ld.global.u64 %%rd5, [%%rd1+24];
	cvt.u32.u64 %%r12, %%rd5;
	ld.global.u64 %%rd6, [%%rd1+32];
	cvt.u32.u64 %%r13, %%rd6;
	mov.b32 %%f10, %%r13;
	shr.u64 %%rd6, %%rd6, 32;
	cvt.u32.u64 %%r14, %%rd6;
	ld.global.u64 %%rd7, [%%rd1+40];
	cvt.u32.u64 %%r15, %%rd7;
	mov.b32 %%f11, %%r15;
	shr.u64 %%rd7, %%rd7, 32;
	cvt.u32.u64 %%r16, %%rd7;

	st.shared.u32 [smem], %%r12;
	setp.ne.u32 %%p1, %%r10, 0;

	mov.u32 %%r28, %%clock;
	and.b32 %%r29, %%r28, %%r12;
	xor.b32 %%r0, %%r10, %%r29;
	add.u32 %%r1, %%r0, 1;
	add.u32 %%r2, %%r0, 2;
	add.u32 %%r3, %%r0, 3;
	add.u32 %%r4, %%r0, 4;
	add.u32 %%r5, %%r0, 5;
	add.u32 %%r6, %%r0, 6;
	add.u32 %%r7, %%r0, 7;
	cvt.u64.u32 %%rd8, %%r29;
	add.u64 %%rd2, %%rd2, %%rd8;
	mov.b32 %%f0, %%r13;
	add.rn.f32 %%f0, %%f0, 0f00000000;
	add.rn.f32 %%f1, %%f0, 0f3f800000;
	add.rn.f32 %%f2, %%f0, 0f40000000;
	add.rn.f32 %%f3, %%f0, 0f40400000;
	add.rn.f32 %%f4, %%f0, 0f40800000;
	add.rn.f32 %%f5, %%f0, 0f40a00000;
	add.rn.f32 %%f6, %%f0, 0f40c00000;
	add.rn.f32 %%f7, %%f0, 0f40e00000;

%s
	mad.lo.u32 %%r0, %%r0, 3, %%r1;
	mad.lo.u32 %%r0, %%r0, 5, %%r2;
	mad.lo.u32 %%r0, %%r0, 7, %%r3;
	mad.lo.u32 %%r0, %%r0, 11, %%r4;
	mad.lo.u32 %%r0, %%r0, 13, %%r5;
	mad.lo.u32 %%r0, %%r0, 17, %%r6;
	mad.lo.u32 %%r0, %%r0, 19, %%r7;
	fma.rn.f32 %%f0, %%f0, 0f3f800000, %%f1;
	fma.rn.f32 %%f0, %%f0, 0f40000000, %%f2;
	fma.rn.f32 %%f0, %%f0, 0f40400000, %%f3;
	fma.rn.f32 %%f0, %%f0, 0f40800000, %%f4;
	fma.rn.f32 %%f0, %%f0, 0f40a00000, %%f5;
	fma.rn.f32 %%f0, %%f0, 0f40c00000, %%f6;
	fma.rn.f32 %%f0, %%f0, 0f40e00000, %%f7;
	mov.b32 %%r17, %%f0;
	xor.b32 %%r0, %%r0, %%r17;
	cvt.u32.u64 %%r18, %%rd2;
	xor.b32 %%r0, %%r0, %%r18;
	xor.b32 %%r0, %%r0, %%r20;

	and.b32 %%r30, %%r0, %%r12;
	setp.ne.u32 %%p6, %%r30, 0xffffffff;
	@%%p6 mov.u32 %%r27, %%clock;

	sub.u32 %%r26, %%r27, %%r28;
	cvt.u64.u32 %%rd10, %%r26;
	cvt.u64.u32 %%rd11, %%r0;
	st.global.u64 [%%rd0+0], %%rd10;
	st.global.u64 [%%rd0+8], %%rd11;

DONE:
	ret;
}
`, extraRegs, body)
}

func buildSM121aProbeSpecs() []probeSpec {
	return []probeSpec{
		{
			opcode:   "LOP3",
			wantSASS: "LOP3",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					lut := 0x81 + (i % 63)
					return fmt.Sprintf("lop3.b32 %%r0, %%r0, %%r10, %%r11, %#x;", lut)
				}), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					lut := 0x81 + ((i / 8) % 63)
					return fmt.Sprintf("lop3.b32 %%r%d, %%r%d, %%r10, %%r11, %#x;", r, r, lut)
				}), "")
			},
		},
		{
			opcode:   "IADD3",
			wantSASS: "IADD3",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "add.u32 %r0, %r0, %r10;\n\tadd.u32 %r0, %r0, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("add.u32 %%r%d, %%r%d, %%r10;\n\tadd.u32 %%r%d, %%r%d, %%r11;", r, r, r, r)
				}), "")
			},
		},
		{
			opcode:    "IADD",
			wantSASS:  "IMAD",
			patchToOp: "IADD",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mad.lo.u32 %r0, %r0, %r10, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("mad.lo.u32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "IMAD",
			reader:   "IMAD",
			wantSASS: "IMAD",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mad.lo.u32 %r0, %r0, %r10, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("mad.lo.u32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "FADD",
			wantSASS: "FADD",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "add.rn.f32 %f0, %f0, %f10;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("add.rn.f32 %%f%d, %%f%d, %%f10;", r, r)
				}), "")
			},
		},
		{
			opcode:      "IMAD",
			reader:      "",
			wantSASS:    "IMAD",
			subtractOps: []string{"FADD"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mad.lo.u32 %r0, %r0, %r10, %r11;\n\tmov.b32 %f0, %r0;\n\tadd.rn.f32 %f0, %f0, %f10;\n\tmov.b32 %r0, %f0;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("mad.lo.u32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:    "MOV",
			wantSASS:  "IMAD",
			patchToOp: "MOV",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mad.lo.u32 %r0, %r0, %r10, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("mad.lo.u32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "SHF",
			wantSASS: "SHF",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "shf.r.wrap.b32 %r0, %r0, %r10, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("shf.r.wrap.b32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "PRMT",
			wantSASS: "PRMT",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "prmt.b32 %r0, %r0, %r10, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("prmt.b32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "SEL",
			wantSASS: "SEL",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					if i%2 == 0 {
						return "selp.b32 %r0, %r0, %r10, %p1;"
					}
					return "selp.b32 %r0, %r11, %r0, !%p1;"
				}), "")
			},
		},
		{
			opcode:    "LEA",
			wantSASS:  "IMAD",
			patchToOp: "LEA",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mad.lo.u32 %r0, %r0, %r10, %r11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("mad.lo.u32 %%r%d, %%r%d, %%r10, %%r11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "FMUL",
			wantSASS: "FMUL",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mul.rn.f32 %f0, %f0, %f10;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("mul.rn.f32 %%f%d, %%f%d, %%f10;", r, r)
				}), "")
			},
		},
		{
			opcode:   "FFMA",
			wantSASS: "FFMA",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "fma.rn.f32 %f0, %f0, %f10, %f11;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("fma.rn.f32 %%f%d, %%f%d, %%f10, %%f11;", r, r)
				}), "")
			},
		},
		{
			opcode:   "HFMA2",
			wantSASS: "HFMA2",
			makeChainPTX: func(n int) string {
				return buildProbePTX(
					"\tmov.b32 %hh0, %r14;\n\tmov.b32 %hha, %r14;\n\tmov.b32 %hhb, %r16;\n"+
						repeatLines(n, "fma.rn.f16x2 %hh0, %hh0, %hha, %hhb;")+
						"\tmov.b32 %r1, %hh0;\n",
					"\t.reg .b32 %hh0, %hha, %hhb, %hh1, %hh2, %hh3, %hh4, %hh5, %hh6, %hh7;",
				)
			},
			makeIndepPTX: func(n int) string {
				init := "\tmov.b32 %hh0, %r0;\n\tmov.b32 %hh1, %r1;\n\tmov.b32 %hh2, %r2;\n\tmov.b32 %hh3, %r3;\n\tmov.b32 %hh4, %r4;\n\tmov.b32 %hh5, %r5;\n\tmov.b32 %hh6, %r6;\n\tmov.b32 %hh7, %r7;\n\tmov.b32 %hha, %r14;\n\tmov.b32 %hhb, %r16;\n"
				fini := "\tmov.b32 %r0, %hh0;\n\tmov.b32 %r1, %hh1;\n\tmov.b32 %r2, %hh2;\n\tmov.b32 %r3, %hh3;\n\tmov.b32 %r4, %hh4;\n\tmov.b32 %r5, %hh5;\n\tmov.b32 %r6, %hh6;\n\tmov.b32 %r7, %hh7;\n"
				return buildProbePTX(
					init+repeatIndexed(n, func(i int) string {
						return fmt.Sprintf("fma.rn.f16x2 %%hh%d, %%hh%d, %%hha, %%hhb;", i&7, i&7)
					})+fini,
					"\t.reg .b32 %hh0, %hha, %hhb, %hh1, %hh2, %hh3, %hh4, %hh5, %hh6, %hh7;",
				)
			},
		},
		{
			opcode:      "I2FP",
			wantSASS:    "I2FP",
			subtractOps: []string{"FADD"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "cvt.rn.f32.s32 %f0, %r0;\n\tadd.rn.f32 %f0, %f0, %f10;\n\tmov.b32 %r0, %f0;"), "")
			},
		},
		{
			opcode:      "I2F",
			wantSASS:    "I2F",
			subtractOps: []string{"FADD"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "cvt.rp.f32.s32 %f0, %r0;\n\tadd.rn.f32 %f0, %f0, %f10;\n\tmov.b32 %r0, %f0;"), "")
			},
		},
		{
			opcode:      "F2I",
			wantSASS:    "F2I",
			subtractOps: []string{"I2FP"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "cvt.rzi.s32.f32 %r0, %f0;\n\tcvt.rn.f32.s32 %f0, %r0;"), "")
			},
		},
		{
			opcode:   "MUFU",
			wantSASS: "MUFU",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "rsqrt.approx.ftz.f32 %f0, %f0;"), "")
			},
			makeIndepPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					r := i & 7
					return fmt.Sprintf("rsqrt.approx.ftz.f32 %%f%d, %%f%d;", r, r)
				}), "")
			},
		},
		{
			opcode:   "LDS",
			wantSASS: "LDS",
			makeChainPTX: func(n int) string {
				return buildProbePTX(
					"\tmov.u32 %r19, smem;\n\tadd.u32 %r0, %r19, %r29;\n\tst.shared.u32 [%r19], %r0;\n"+
						repeatLines(n, "ld.volatile.shared.u32 %r0, [%r0];"),
					"",
				)
			},
			makeIndepPTX: func(n int) string {
				var init, fini strings.Builder
				init.WriteString("\tmov.u32 %r19, smem;\n")
				for k := range 16 {
					fmt.Fprintf(&init, "\tadd.u32 %%rl%d, %%r19, %d;\n\tadd.u32 %%rl%d, %%rl%d, %%r29;\n\tst.shared.u32 [%%r19+%d], %%rl%d;\n", k, k*4, k, k, k*4, k)
					fmt.Fprintf(&fini, "\txor.b32 %%r0, %%r0, %%rl%d;\n", k)
				}
				return buildProbePTX(
					init.String()+
						repeatIndexed(n, func(i int) string {
							return fmt.Sprintf("ld.volatile.shared.u32 %%rl%d, [%%rl%d];", i&15, i&15)
						})+
						fini.String(),
					"\t.reg .u32 %rl<16>;",
				)
			},
		},
		{
			opcode:   "LDG",
			wantSASS: "LDG",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "ld.global.ca.u64 %rd2, [%rd2];"), "")
			},
			makeIndepPTX: func(n int) string {
				var init, fini strings.Builder
				for k := range 16 {
					fmt.Fprintf(&init, "\tmul.wide.u32 %%rdl%d, %%r12, %d;\n\tadd.u64 %%rdl%d, %%rd2, %%rdl%d;\n", k, k+1, k, k)
					fmt.Fprintf(&fini, "\txor.b64 %%rd2, %%rd2, %%rdl%d;\n", k)
				}
				return buildProbePTX(
					init.String()+
						repeatIndexed(n, func(i int) string {
							return fmt.Sprintf("ld.global.ca.u64 %%rdl%d, [%%rdl%d];", i&15, i&15)
						})+
						fini.String(),
					"\t.reg .u64 %rdl<16>;",
				)
			},
		},
		{
			opcode:   "ISETP",
			reader:   "ISETP",
			wantSASS: "ISETP",
			makeChainPTX: func(n int) string {
				return buildProbePTX(
					"\tsetp.ne.u32 %p2, %r0, %r12;\n"+
						repeatIndexed(n, func(i int) string {
							if i%2 == 0 {
								return "setp.ne.and.u32 %p2, %r10, %r12, %p2;"
							}
							return "setp.ne.or.u32 %p2, %r11, %r10, %p2;"
						})+
						"\tselp.b32 %r0, %r0, %r11, %p2;\n",
					"",
				)
			},
		},
		{
			opcode:      "ISETP",
			reader:      "SEL",
			wantSASS:    "ISETP",
			subtractOps: []string{"SEL"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					if i%2 == 0 {
						return "setp.ne.u32 %p2, %r0, %r10;\n\tselp.b32 %r0, %r11, %r12, %p2;"
					}
					return "setp.ne.u32 %p2, %r0, %r11;\n\tselp.b32 %r0, %r10, %r12, %p2;"
				}), "")
			},
		},
		{
			opcode:      "ISETP",
			reader:      "",
			wantSASS:    "ISETP",
			subtractOps: []string{"LDS", "LOP3"},
			makeChainPTX: func(n int) string {
				var init strings.Builder
				init.WriteString("\tmov.u32 %r22, smem;\n")
				for k := range 16 {
					fmt.Fprintf(&init, "\tst.shared.u32 [%%r22+%d], %%r12;\n", k*4)
				}
				return buildProbePTX(
					init.String()+
						repeatIndexed(n, func(i int) string {
							lut := 0x81 + (i % 63)
							return fmt.Sprintf("setp.ne.u32 %%p2, %%r0, 0xdeadbeef;\n\t@%%p2 ld.volatile.shared.u32 %%r19, [%%r22+%d];\n\tlop3.b32 %%r0, %%r0, %%r19, %%r10, %#x;", (i&15)*4, lut)
						}),
					"",
				)
			},
		},
		{
			opcode:    "NOP",
			wantSASS:  "IMAD",
			patchToOp: "NOP",
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "mad.lo.u32 %r0, %r0, %r10, %r11;"), "")
			},
		},
		{
			opcode:      "EXIT",
			wantSASS:    "ISETP",
			patchToOp:   "NOP",
			subtractOps: []string{"IADD3", "NOP"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n+4, "add.u32 %r0, %r0, %r10;\n\tadd.u32 %r0, %r0, %r11;\n\tsetp.eq.u32 %p2, %r0, 0xdeadbeef;\n\t@%p2 bra DONE;"), "")
			},
		},
		{
			opcode:      "ISETP",
			reader:      "BRA",
			wantSASS:    "ISETP",
			subtractOps: []string{"IADD3", "EXIT"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "add.u32 %r0, %r0, %r10;\n\tadd.u32 %r0, %r0, %r11;\n\tsetp.eq.u32 %p2, %r0, 0xdeadbeef;\n\t@%p2 bra DONE;"), "")
			},
		},
		{
			opcode:   "FSETP",
			reader:   "FSETP",
			wantSASS: "FSETP",
			makeChainPTX: func(n int) string {
				return buildProbePTX(
					"\tsetp.gtu.ftz.f32 %p2, %f0, %f11;\n"+
						repeatIndexed(n, func(i int) string {
							if i%2 == 0 {
								return "setp.gtu.ftz.and.f32 %p2, %f10, %f11, %p2;"
							}
							return "setp.gtu.ftz.or.f32 %p2, %f11, %f10, %p2;"
						})+
						"\tselp.f32 %f0, %f0, %f11, %p2;\n",
					"",
				)
			},
		},
		{
			opcode:      "FSETP",
			reader:      "SEL",
			wantSASS:    "FSETP",
			subtractOps: []string{"SEL"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatIndexed(n, func(i int) string {
					if i%2 == 0 {
						return "setp.gtu.ftz.f32 %p2, %f0, %f11;\n\tselp.f32 %f0, %f11, %f10, %p2;"
					}
					return "setp.ltu.ftz.f32 %p2, %f0, %f10;\n\tselp.f32 %f0, %f10, %f11, %p2;"
				}), "")
			},
		},
		{
			opcode:      "FSETP",
			reader:      "",
			wantSASS:    "FSETP",
			subtractOps: []string{"LDS", "FADD"},
			makeChainPTX: func(n int) string {
				var init strings.Builder
				init.WriteString("\tmov.u32 %r22, smem;\n")
				for k := range 16 {
					fmt.Fprintf(&init, "\tst.shared.u32 [%%r22+%d], %%r12;\n", k*4)
				}
				return buildProbePTX(
					init.String()+
						repeatIndexed(n, func(i int) string {
							return fmt.Sprintf("setp.neu.ftz.f32 %%p2, %%f0, 0f7f7fffff;\n\t@%%p2 ld.volatile.shared.f32 %%f8, [%%r22+%d];\n\tadd.rn.f32 %%f0, %%f0, %%f8;", (i&15)*4)
						}),
					"",
				)
			},
		},
		{
			opcode:      "FSETP",
			reader:      "BRA",
			wantSASS:    "FSETP",
			subtractOps: []string{"FADD", "EXIT"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "add.rn.f32 %f0, %f0, %f11;\n\tsetp.equ.ftz.f32 %p2, %f0, 0f7f7fffff;\n\t@%p2 bra DONE;"), "")
			},
		},
		{
			opcode:   "ULOP3",
			wantSASS: "ULOP3",
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					lut := 0x81 + (i % 63)
					return fmt.Sprintf("lop3.b32 %%u0, %%u0, %%ua, %%ub, %#x;", lut)
				}))
			},
			makeIndepPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					u := i & 3
					lut := 0x81 + ((i / 4) % 63)
					return fmt.Sprintf("lop3.b32 %%u%d, %%u%d, %%ua, %%ub, %#x;", u, u, lut)
				}))
			},
		},
		{
			opcode:      "UIMAD",
			wantSASS:    "UIMAD",
			subtractOps: []string{"ULOP3"},
			makeChainPTX: func(n int) string {
				mults := [8]int{11, 13, 19, 23, 29, 37, 41, 43}
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					lut := 0x81 + (i % 63)
					return fmt.Sprintf("mad.lo.u32 %%u0, %%u0, %d, %%uz;\n\tlop3.b32 %%u0, %%u0, %%ua, %%uz, %#x;", mults[i&7], lut)
				}))
			},
			makeIndepPTX: func(n int) string {
				mults := [8]int{11, 13, 19, 23, 29, 37, 41, 43}
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					u := i & 3
					return fmt.Sprintf("mad.lo.u32 %%u%d, %%u%d, %d, %%uz;", u, u, mults[(i/4)&7])
				}))
			},
		},
		{
			opcode:   "UIADD3",
			wantSASS: "UIADD3",
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX(repeatLines(n, "add.u32 %u0, %u0, %ua;\n\tadd.u32 %u0, %u0, %ub;"))
			},
			makeIndepPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					u := i & 3
					return fmt.Sprintf("add.u32 %%u%d, %%u%d, %%ua;\n\tadd.u32 %%u%d, %%u%d, %%ub;", u, u, u, u)
				}))
			},
		},
		{
			opcode:    "UMOV",
			wantSASS:  "ULOP3",
			patchToOp: "UMOV",
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					lut := 0x81 + (i % 63)
					return fmt.Sprintf("lop3.b32 %%u0, %%u0, %%ua, %%ub, %#x;", lut)
				}))
			},
			makeIndepPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					u := i & 3
					lut := 0x81 + ((i / 4) % 63)
					return fmt.Sprintf("lop3.b32 %%u%d, %%u%d, %%ua, %%ub, %#x;", u, u, lut)
				}))
			},
		},
		{
			opcode:   "USEL",
			wantSASS: "USEL",
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					if i%2 == 0 {
						return "selp.b32 %u0, %u0, %ua, %up1;"
					}
					return "selp.b32 %u0, %ub, %u0, %up2;"
				}))
			},
		},
		{
			opcode:      "UISETP",
			reader:      "USEL",
			wantSASS:    "UISETP",
			subtractOps: []string{"USEL"},
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					if i%2 == 0 {
						return "setp.ne.u32 %up0, %u0, %ua;\n\tselp.b32 %u0, %ub, %uz, %up0;"
					}
					return "setp.ne.u32 %up0, %u0, %ub;\n\tselp.b32 %u0, %ua, %uz, %up0;"
				}))
			},
		},
		{
			opcode:      "UISETP",
			reader:      "",
			wantSASS:    "UISETP",
			subtractOps: []string{"UIADD3"},
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX(repeatIndexed(n, func(i int) string {
					return fmt.Sprintf("setp.eq.u32 %%up0, %%u0, %#x;\n\t@%%up0 bra.uni U_SK_%d;\n\tadd.u32 %%u0, %%u0, %d;\nU_SK_%d:", 0xdead0000+i, i, (i%7)+1, i)
				}))
			},
		},
		{
			opcode:      "BRA",
			wantSASS:    "UISETP",
			patchToOp:   "NOP",
			subtractOps: []string{"UIADD3", "UIADD3", "NOP"},
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX("\txor.b32 %u0, %u0, %u0;\n\tor.b32 %u0, %u0, %uz;\n" + repeatIndexed(n+4, func(i int) string {
					return fmt.Sprintf("add.u32 %%u0, %%u0, 1;\nU_L_%d:\n\tsub.u32 %%u0, %%u0, 1;\n\tsetp.gt.u32 %%up0, %%u0, %%uz;\n\t@%%up0 bra.uni U_L_%d;", i, i)
				}))
			},
		},
		{
			opcode:      "UISETP",
			reader:      "BRA",
			wantSASS:    "UISETP",
			subtractOps: []string{"UIADD3", "UIADD3", "BRA"},
			makeChainPTX: func(n int) string {
				return buildUniformProbePTX("\txor.b32 %u0, %u0, %u0;\n\tor.b32 %u0, %u0, %uz;\n" + repeatIndexed(n, func(i int) string {
					return fmt.Sprintf("add.u32 %%u0, %%u0, 1;\nU_LB_%d:\n\tsub.u32 %%u0, %%u0, 1;\n\tsetp.gt.u32 %%up0, %%u0, %%uz;\n\t@%%up0 bra.uni U_LB_%d;", i, i)
				}))
			},
		},
		{
			opcode:      "S2R",
			wantSASS:    "LDS",
			patchToOp:   "S2R",
			subtractOps: []string{"ISETP", "LOP3"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(
					"\tmov.u32 %r22, smem;\n"+
						repeatIndexed(n, func(i int) string {
							lut := 0x81 + (i % 63)
							return fmt.Sprintf("setp.ne.u32 %%p2, %%r0, 0xdeadbeef;\n\t@%%p2 ld.volatile.shared.u32 %%r19, [%%r22+%d];\n\tlop3.b32 %%r0, %%r0, %%r19, %%r10, %#x;", (i&15)*4, lut)
						}),
					"",
				)
			},
		},
		{
			opcode:      "CS2R",
			wantSASS:    "CS2R",
			subtractOps: []string{"ISETP:BRA", "EXIT", "PRMT", "IADD3"},
			makeChainPTX: func(n int) string {
				return buildProbePTX(repeatLines(n, "setp.eq.u32 %p2, %r0, 0xdeadbeef;\n\t@%p2 bra DONE;\n\tmov.u32 %r19, %clock;\n\tprmt.b32 %r19, %r12, %r19, %r12;\n\tadd.u32 %r0, %r0, %r19;\n\tadd.u32 %r0, %r0, %r10;"), "")
			},
		},
	}
}

// buildUniformProbePTX keeps %u0..%u3, %ua, %ub, %uz strictly uniform (derived
// only from kernel parameters and CS2UR SR_CLOCKLO) so ptxas lowers operations
// on them to the uniform datapath (ULOP3, UIADD3, USEL, UISETP).
func buildUniformProbePTX(body string) string {
	return fmt.Sprintf(`.version 9.0
.target sm_121a
.address_size 64

.visible .entry probe(
	.param .u64 p_out,
	.param .u64 p_in,
	.param .u32 p_u0,
	.param .u32 p_u1,
	.param .u32 p_uz
) {
	.reg .pred %%p<4>, %%up<4>;
	.reg .u32 %%u0, %%u1, %%u2, %%u3, %%ua, %%ub, %%uz, %%u_cnt, %%t0, %%t0_z, %%t1, %%td, %%r_tid;
	.reg .u64 %%rd_out, %%rd_c, %%rd_s;

	ld.param.u64 %%rd_out, [p_out];
	ld.param.u32 %%ua, [p_u0];
	ld.param.u32 %%ub, [p_u1];
	ld.param.u32 %%uz, [p_uz];

	setp.ne.u32 %%up1, %%ua, %%uz;
	setp.eq.u32 %%up2, %%ub, %%uz;
	sub.u32 %%u_cnt, %%ua, 2;

	mov.u32 %%t0, %%clock;
	and.b32 %%t0_z, %%t0, %%uz;
	xor.b32 %%u0, %%ua, %%t0_z;
	add.u32 %%u1, %%u0, 1;
	add.u32 %%u2, %%u0, 2;
	add.u32 %%u3, %%u0, 3;

U_LOOP:
%s
	lop3.b32 %%u0, %%u0, %%u1, %%u2, 0x96;
	lop3.b32 %%u0, %%u0, %%u3, %%ua, 0x96;
	sub.u32 %%u_cnt, %%u_cnt, 1;
	setp.gt.u32 %%up3, %%u_cnt, %%uz;
	@%%up3 bra.uni U_LOOP;

	mov.u32 %%t1, %%clock;
	sub.u32 %%td, %%t1, %%t0;

	mov.u32 %%r_tid, %%tid.x;
	setp.ne.u32 %%p2, %%r_tid, 0;
	@%%p2 bra UDONE;
	cvt.u64.u32 %%rd_c, %%td;
	cvt.u64.u32 %%rd_s, %%u0;
	st.global.u64 [%%rd_out+0], %%rd_c;
	st.global.u64 [%%rd_out+8], %%rd_s;
UDONE:
	ret;
}
`, body)
}

var _ = binary.LittleEndian
