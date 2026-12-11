package sass_test

import (
	"bytes"
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestSM121aMeasuredLatencies(t *testing.T) {
	recs := sass.MeasuredSM121aLatencyRecords()
	if len(recs) < 20 {
		t.Fatalf("got %d measured sm_121a latency records, want >= 20", len(recs))
	}
	for i, r := range recs {
		if r.Opcode == "" {
			t.Errorf("record[%d] has empty Opcode", i)
		}
		if r.Label != "MEASURED" {
			t.Errorf("record[%d] (%s): Label=%q, want MEASURED", i, r.Opcode, r.Label)
		}
		if !strings.Contains(r.Device, "GB10") || !strings.Contains(r.Device, "sm_121a") {
			t.Errorf("record[%d] (%s): Device=%q, want NVIDIA GB10 (sm_121a)", i, r.Opcode, r.Device)
		}
		if r.Driver == "" || r.Toolkit == "" || r.GPULockLease == "" || r.GPULockLease == "pending-refresh" {
			t.Errorf("record[%d] (%s): incomplete provenance driver=%q toolkit=%q lease=%q",
				i, r.Opcode, r.Driver, r.Toolkit, r.GPULockLease)
		}
		if r.MinCycles <= 0 || r.MedianCycles < r.MinCycles || r.MaxCycles < r.MedianCycles {
			t.Errorf("record[%d] (%s): invalid cycle spread min=%g median=%g max=%g",
				i, r.Opcode, r.MinCycles, r.MedianCycles, r.MaxCycles)
		}
		if r.IssueCycles <= 0 || r.SchedulerCycles == 0 {
			t.Errorf("record[%d] (%s): invalid issue=%g scheduler=%d",
				i, r.Opcode, r.IssueCycles, r.SchedulerCycles)
		}
	}

	lat := sass.SM121aLatencies()
	wantOps := []string{
		"IADD", "IADD3", "IMAD", "LOP3", "MOV", "SHF", "PRMT", "SEL", "LEA",
		"FADD", "FMUL", "FFMA", "HFMA2", "I2F", "F2I", "MUFU",
		"ISETP", "FSETP", "UIADD3", "ULOP3", "UMOV", "UISETP",
		"S2R", "CS2R", "LDS", "LDG",
	}
	for _, op := range wantOps {
		if v, ok := lat.Result[op]; !ok || v == 0 {
			t.Errorf("SM121aLatencies().Result[%q] = (%d, %v), want positive entry", op, v, ok)
		}
	}
	if _, ok := lat.Branch["ISETP"]; !ok {
		t.Error("SM121aLatencies().Branch missing ISETP")
	}
	if _, ok := lat.Pair[[2]string{"IMAD", "IMAD"}]; !ok {
		t.Error("SM121aLatencies().Pair missing {IMAD, IMAD}")
	}
}

func TestRecomputeSwapWithSM121aLatencies(t *testing.T) {
	// Encode helper: stall s in bits 105..108 (Hi shift 41), yield=1, no barriers (wr=7, rd=7).
	encWithStall := func(s uint8) string {
		e, err := sass.EncodeControl(
			sass.Encoding{Lo: 0x1, Hi: 0x0},
			sass.ControlCode{Stall: s, Yield: true, WriteBarrier: sass.NoBarrier, ReadBarrier: sass.NoBarrier},
			sass.SM121a,
		)
		if err != nil {
			t.Fatal(err)
		}
		return "/* " + strings.Replace(e.String(), " ", " */\n /* ", 1) + " */"
	}

	// Positive case: swapping two independent instructions inside a block whose
	// stall counts differ (1 vs 6), where inputs R2 and R9 were defined >= 6
	// cycles earlier and outputs R4 and R8 are consumed before EXIT.
	b := block(t, `.text.k:
        /*0000*/  MOV R2, 0x1 ;          `+encWithStall(6)+`
        /*0010*/  MOV R9, 0x2 ;          `+encWithStall(6)+`
        /*0020*/  IADD R4, R2, 0x3 ;     `+encWithStall(1)+`
        /*0030*/  IADD R8, R9, 0x4 ;     `+encWithStall(6)+`
        /*0040*/  IADD R10, R4, R8 ;     `+encWithStall(6)+`
        /*0050*/  EXIT ;                 `+encWithStall(5)+`
`)
	c0, c1, err := sass.RecomputeSwap(b, 2, 3, sass.SM121a)
	if err != nil {
		t.Fatalf("RecomputeSwap(2, 3) failed on hazard-safe swap: %v", err)
	}
	verdict := sass.CanSwap(b, 2, 3, sass.SM121a, sass.NumericalPolicy{})
	if !verdict.Legal {
		t.Fatalf("CanSwap(2, 3) = %v, want legal", verdict)
	}

	// Verify the recomputed control codes pass VerifyHazardSafety on the swapped block.
	swapped := sass.BasicBlock{
		Start:        b.Start,
		End:          b.End,
		Instructions: append([]sass.Instruction(nil), b.Instructions...),
	}
	swapped.Instructions[2], swapped.Instructions[3] = b.Instructions[3], b.Instructions[2]
	swapped.Instructions[2].Encoding, err = sass.EncodeControl(swapped.Instructions[2].Encoding, c0, sass.SM121a)
	if err != nil {
		t.Fatal(err)
	}
	swapped.Instructions[3].Encoding, err = sass.EncodeControl(swapped.Instructions[3].Encoding, c1, sass.SM121a)
	if err != nil {
		t.Fatal(err)
	}
	bundles, err := sass.Bundles(swapped, sass.SM121a)
	if err != nil {
		t.Fatal(err)
	}
	if err := sass.VerifyHazardSafety(bundles, sass.SM121aLatencies()); err != nil {
		t.Fatalf("swapped block failed VerifyHazardSafety: %v", err)
	}

	// Negative case 1: live-in read moved closer to block entry (from cycle 2 to cycle 0) is refused.
	bLiveIn := block(t, `.text.k:
        /*0000*/  MOV R4, 0x1 ;          `+encWithStall(2)+`
        /*0010*/  IADD R8, R9, 0x4 ;     `+encWithStall(5)+`
        /*0020*/  EXIT ;                 `+encWithStall(5)+`
`)
	if _, _, err := sass.RecomputeSwap(bLiveIn, 0, 1, sass.SM121a); err == nil {
		t.Error("RecomputeSwap allowed moving live-in read of R9 from cycle 2 to cycle 0")
	}
	if v := sass.CanSwap(bLiveIn, 0, 1, sass.SM121a, sass.NumericalPolicy{}); v.Legal {
		t.Errorf("CanSwap allowed moving live-in read of R9 to cycle 0: %v", v)
	}

	// Negative case 2: unmeasured fixed-latency opcode (DFMA) with differing stalls is refused.
	bUnmeasured := block(t, `.text.k:
        /*0000*/  DFMA R4, R4, R4, R4 ;  `+encWithStall(6)+`
        /*0010*/  MOV R8, 0x1 ;          `+encWithStall(1)+`
        /*0020*/  EXIT ;                 `+encWithStall(5)+`
`)
	if _, _, err := sass.RecomputeSwap(bUnmeasured, 0, 1, sass.SM121a); err == nil {
		t.Error("RecomputeSwap accepted unmeasured DFMA with differing stalls")
	}

	// Negative case 3: equal-stall swap (9 vs 9) that creates a 9-cycle MUFU RAW hazard (latency 18, maxStall 11) is refused.
	bEqualHazard := block(t, `.text.k:
        /*0000*/  MUFU.RCP R2, R1 ;      `+encWithStall(9)+`
        /*0010*/  MOV R4, 0x2 ;          `+encWithStall(9)+`
        /*0020*/  FADD R6, R2, R2 ;      `+encWithStall(5)+`
        /*0030*/  EXIT ;                 `+encWithStall(5)+`
`)
	if _, _, err := sass.RecomputeSwap(bEqualHazard, 0, 1, sass.SM121a); err == nil {
		t.Error("RecomputeSwap allowed equal-stall MUFU swap that creates a 9-cycle RAW hazard")
	}
	if v := sass.CanSwap(bEqualHazard, 0, 1, sass.SM121a, sass.NumericalPolicy{AllowFloatReassociation: true}); v.Legal {
		t.Errorf("CanSwap allowed equal-stall MUFU RAW hazard: %v", v)
	}

	// Positive case 2: equal-stall swap (3 vs 3) on IMAD.WIDE (latency 5) recomputes stalls so VerifyHazardSafety holds.
	bEqualRecomp := block(t, `.text.k:
        /*0000*/  MOV R1, 0x3 ;                   `+encWithStall(6)+`
        /*0010*/  MOV R3, 0x4 ;                   `+encWithStall(6)+`
        /*0020*/  IMAD.WIDE.U32 R4, R1, R3, RZ ;  `+encWithStall(3)+`
        /*0030*/  MOV R6, 0x1 ;                   `+encWithStall(3)+`
        /*0040*/  IADD R8, R4, 0x1 ;              `+encWithStall(5)+`
        /*0050*/  EXIT ;                          `+encWithStall(5)+`
`)
	rc0, rc1, err := sass.RecomputeSwap(bEqualRecomp, 2, 3, sass.SM121a)
	if err != nil {
		t.Fatalf("RecomputeSwap(2, 3) on IMAD.WIDE equal-stall failed: %v", err)
	}
	if rc1.Stall < 5 {
		t.Errorf("RecomputeSwap(2, 3) gave IMAD.WIDE stall=%d before reader, want >= 5", rc1.Stall)
	}
	_ = rc0

	// Negative case 4: preceding instruction carrying an operand reuse hint for position i is refused.
	reuseEnc, err := sass.EncodeControl(
		sass.Encoding{Lo: 0x1, Hi: 0x0},
		sass.ControlCode{Stall: 4, Yield: true, WriteBarrier: sass.NoBarrier, ReadBarrier: sass.NoBarrier, Reuse: 1},
		sass.SM121a,
	)
	if err != nil {
		t.Fatal(err)
	}
	reuseCtl := "/* " + strings.Replace(reuseEnc.String(), " ", " */\n /* ", 1) + " */"
	bReuse := block(t, `.text.k:
        /*0000*/  IADD R2, R1, R3 ;      `+reuseCtl+`
        /*0010*/  IADD R4, R1, R5 ;      `+encWithStall(4)+`
        /*0020*/  MOV R6, 0x1 ;          `+encWithStall(4)+`
        /*0030*/  EXIT ;                 `+encWithStall(5)+`
`)
	if _, _, err := sass.RecomputeSwap(bReuse, 1, 2, sass.SM121a); err == nil {
		t.Error("RecomputeSwap allowed swap when instruction i-1 carries an operand reuse hint for position i")
	}

	// Negative case 5: non-SM121a architectures must be refused with ErrUnsupported.
	for _, otherArch := range []sass.Arch{"", "sm_90a", "sm_100a", "sm_120a"} {
		if _, _, err := sass.RecomputeSwap(b, 2, 3, otherArch); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("RecomputeSwap(arch=%q) err = %v, want ErrUnsupported", otherArch, err)
		}
	}
}

func TestSM121aLatencyProbeClosedGate(t *testing.T) {
	if os.Getenv("CUDASASS_LATENCY_NATIVE") == "1" {
		t.Skip("closed-gate control only runs when CUDASASS_LATENCY_NATIVE is unset")
	}
	if lat, err := sass.MeasuredLatencies("sm_121a"); err != nil || lat.Result["FFMA"] == 0 {
		t.Fatalf("MeasuredLatencies(sm_121a) = (%v, %v), want measured FFMA entry", lat.Result["FFMA"], err)
	}
	for _, pendingSM := range []string{"sm_90", "sm_90a", "sm_100a", "sm_120a", "sm_80"} {
		if _, err := sass.MeasuredLatencies(pendingSM); !errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("MeasuredLatencies(%q) err = %v, want errors.Is(_, cuda.ErrHardwarePending)", pendingSM, err)
		}
	}
	for _, badSM := range []string{"", "unknown", "sm_30", "sm_999"} {
		if _, err := sass.MeasuredLatencies(badSM); !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("MeasuredLatencies(%q) err = %v, want errors.Is(_, cuda.ErrUnsupported)", badSM, err)
		}
	}
}

func TestSM121aLatenciesOnFixtures(t *testing.T) {
	lat := sass.SM121aLatencies()
	// Verify every basic block across sm121a-roundtrip, target-13.5-sm_121a,
	// sm121a-encoding, sm121a-loop-13.3, sm121a-loop-13.4, and sm121a-reconvergence
	// passes VerifyHazardSafety and OptimizeFunctionControl with SM121aLatencies.
	cubinPaths := []string{
		"testdata/roundtrip/sm121a-roundtrip.cubin.hex",
		"testdata/target-13.5-sm_121a.cubin.hex",
	}
	checkedBlocks := 0
	for _, p := range cubinPaths {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		cb, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
		if err != nil {
			t.Fatal(err)
		}
		dis, err := sass.DecodeCUBIN(cb)
		if errors.Is(err, sass.ErrNoISATables) {
			sass.AllowMissingISATables(t, err)
			continue
		}
		if err != nil {
			t.Fatalf("%s: DecodeCUBIN: %v", p, err)
		}
		for _, fn := range dis.Functions {
			plan, err := sass.OptimizeFunctionControl(fn, sass.SM121a, sass.ControlOptions{Latencies: lat})
			if err != nil {
				t.Fatalf("%s/%s: OptimizeFunctionControl: %v", p, fn.Name, err)
			}
			if err := sass.CheckControlOnly(plan.Plans, sass.SM121a); err != nil {
				t.Errorf("%s/%s: CheckControlOnly: %v", p, fn.Name, err)
			}
			cfg, err := sass.NewCFG(fn)
			if err != nil {
				t.Fatalf("%s/%s: NewCFG: %v", p, fn.Name, err)
			}
			for _, bb := range cfg.Blocks {
				bundles, err := sass.Bundles(bb, sass.SM121a)
				if err != nil {
					continue
				}
				if err := sass.VerifyHazardSafety(bundles, lat); err != nil {
					t.Errorf("%s/%s block %#x: SM121aLatencies rejected ptxas schedule: %v", p, fn.Name, bb.Start, err)
				}
				checkedBlocks++
			}
		}
	}
	sassPaths := []string{
		"testdata/roundtrip/sm121a-roundtrip.sass",
		"testdata/sm121a-encoding.sass",
		"testdata/sm121a-loop-13.3.sass",
		"testdata/sm121a-loop-13.4.sass",
		"testdata/sm121a-reconvergence.sass",
	}
	for _, p := range sassPaths {
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		dis, err := sass.Parse(bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("%s: Parse: %v", p, err)
		}
		for _, fn := range dis.Functions {
			plan, err := sass.OptimizeFunctionControl(fn, sass.SM121a, sass.ControlOptions{Latencies: lat})
			if err != nil {
				t.Fatalf("%s/%s: OptimizeFunctionControl: %v", p, fn.Name, err)
			}
			if err := sass.CheckControlOnly(plan.Plans, sass.SM121a); err != nil {
				t.Errorf("%s/%s: CheckControlOnly: %v", p, fn.Name, err)
			}
			cfg, err := sass.NewCFG(fn)
			if err != nil {
				t.Fatalf("%s/%s: NewCFG: %v", p, fn.Name, err)
			}
			for _, bb := range cfg.Blocks {
				bundles, err := sass.Bundles(bb, sass.SM121a)
				if err != nil {
					continue
				}
				if err := sass.VerifyHazardSafety(bundles, lat); err != nil {
					t.Errorf("%s/%s block %#x: SM121aLatencies rejected ptxas schedule: %v", p, fn.Name, bb.Start, err)
				}
				checkedBlocks++
			}
		}
	}
	t.Logf("verified SM121aLatencies against %d ptxas-scheduled sm_121a basic blocks", checkedBlocks)
	if checkedBlocks == 0 {
		t.Fatal("checked 0 sm_121a basic blocks")
	}
}
