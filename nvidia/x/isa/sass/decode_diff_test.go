package sass_test

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"reflect"
	"testing"

	host_elf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func assertContractsEqual(t *testing.T, label string, got, want *sass.Contract) {
	t.Helper()
	if got.Kernel != want.Kernel || got.CubinSHA256 != want.CubinSHA256 || got.Target != want.Target {
		t.Fatalf("%s: header mismatch got=(%s,%x,%v) want=(%s,%x,%v)",
			label, got.Kernel, got.CubinSHA256, got.Target, want.Kernel, want.CubinSHA256, want.Target)
	}
	if !reflect.DeepEqual(got.Layout, want.Layout) {
		t.Fatalf("%s: Layout mismatch\n  got:  %+v\n  want: %+v", label, got.Layout, want.Layout)
	}
	if got.Registers != want.Registers || got.SharedBytes != want.SharedBytes || got.LocalOps != want.LocalOps || got.MaxGPR != want.MaxGPR {
		t.Fatalf("%s: resource mismatch got=(regs=%d,smem=%d,local=%d,maxGPR=%d) want=(regs=%d,smem=%d,local=%d,maxGPR=%d)",
			label, got.Registers, got.SharedBytes, got.LocalOps, got.MaxGPR,
			want.Registers, want.SharedBytes, want.LocalOps, want.MaxGPR)
	}
	for _, cl := range sass.Clauses {
		gOK, gWhy := got.Derived(cl)
		wOK, wWhy := want.Derived(cl)
		if gOK != wOK || gWhy != wWhy {
			t.Errorf("%s: Clause %s Derived mismatch: got=(%v,%q) want=(%v,%q)",
				label, cl, gOK, gWhy, wOK, wWhy)
		}
	}
	if (got.Effects == nil) != (want.Effects == nil) {
		t.Fatalf("%s: Effects nil mismatch got=%v want=%v (got.Err=%v want.Err=%v)",
			label, got.Effects == nil, want.Effects == nil, got.Err, want.Err)
	}
	if got.Effects != nil {
		if !reflect.DeepEqual(got.Effects.Params, want.Effects.Params) {
			t.Errorf("%s: Effects.Params mismatch\n  got:  %+v\n  want: %+v", label, got.Effects.Params, want.Effects.Params)
		}
		if len(got.Effects.Unresolved) != len(want.Effects.Unresolved) {
			t.Errorf("%s: Effects.Unresolved count got=%d want=%d", label, len(got.Effects.Unresolved), len(want.Effects.Unresolved))
		}
	}
	if len(got.Waits) != len(want.Waits) {
		t.Fatalf("%s: Waits len got=%d want=%d\n  got:  %+v\n  want: %+v", label, len(got.Waits), len(want.Waits), got.Waits, want.Waits)
	}
	for i := range got.Waits {
		gw, ww := got.Waits[i], want.Waits[i]
		if gw.Function != ww.Function || gw.Address != ww.Address || gw.Class != ww.Class ||
			!reflect.DeepEqual(gw.Loads, ww.Loads) || !reflect.DeepEqual(gw.Timers, ww.Timers) || !reflect.DeepEqual(gw.Causes, ww.Causes) {
			t.Errorf("%s: Wait[%d] mismatch\n  got:  %+v\n  want: %+v", label, i, gw, ww)
		}
	}
}

func TestContractsIdenticalBothPaths(t *testing.T) {
	for _, reqSM := range []string{"sm_90a", "sm_121a"} {
		if _, err := sass.Decode(reqSM, [16]byte{}); errors.Is(err, sass.ErrNoISATables) {
			t.Skipf("skipping native Decode contract differential check (%s): %v", reqSM, err)
		}
	}
	pairs := []struct {
		cubin string
		sass  string
	}{
		{"testdata/effects-sm90.cubin.hex", "testdata/effects-sm90.sass"},
		{"testdata/hierarchy/control.sm_100a.cubin.hex", "testdata/hierarchy/control.sm_100a.sass"},
		{"testdata/align/align.cubin.hex", "testdata/align/align.sass"},
		{"testdata/fault/fault.cubin.hex", "testdata/fault/fault.sass"},
		{"testdata/hierarchy/control.sm_121a.cubin.hex", "testdata/hierarchy/control.sm_121a.sass"},
		{"testdata/roundtrip/sm121a-roundtrip.cubin.hex", "testdata/roundtrip/sm121a-roundtrip.sass"},
		{"testdata/waits/bounded.sm_121a.cubin.hex", "testdata/waits/bounded.sm_121a.sass"},
		{"testdata/waits/bounded.mutant.sm_121a.cubin.hex", "testdata/waits/bounded.mutant.sm_121a.sass"},
	}

	_, hasLiveNvdisasm := exec.LookPath("nvdisasm")
	nvSrc := sass.NvdisasmSource{}

	checkedKernels := 0
	for _, p := range pairs {
		cb := readCubinHexFile(t, p.cubin)
		im, err := sass.OpenCubin(cb)
		if err != nil {
			t.Fatalf("OpenCubin(%s): %v", p.cubin, err)
		}
		sassBytes, err := os.ReadFile(p.sass)
		if err != nil {
			t.Fatalf("read %s: %v", p.sass, err)
		}
		wantDis, err := sass.Parse(bytes.NewReader(sassBytes))
		if err != nil {
			t.Fatalf("Parse(%s): %v", p.sass, err)
		}

		for _, wantFn := range wantDis.Functions {
			wantContract, err := im.Contract(wantFn, wantFn.Name)
			if err != nil {
				continue // non-entry subroutine section without .nv.info
			}
			gotContract, err := im.DecodeContract(wantFn.Name)
			if err != nil {
				t.Fatalf("%s %s: DecodeContract failed: %v", p.cubin, wantFn.Name, err)
			}
			assertContractsEqual(t, p.cubin+":"+wantFn.Name+" (native vs listing)", gotContract, wantContract)
			checkedKernels++

			if hasLiveNvdisasm == nil {
				liveContract, err := im.ContractFrom(nvSrc, wantFn.Name)
				if err != nil {
					t.Fatalf("%s %s: ContractFrom(NvdisasmSource) failed: %v", p.cubin, wantFn.Name, err)
				}
				assertContractsEqual(t, p.cubin+":"+wantFn.Name+" (native vs live nvdisasm)", gotContract, liveContract)
			}
		}
	}

	// Also verify kernels.cubin.hex when nvdisasm is available, and verify
	// deterministic native contract extraction on host regardless.
	kernelsCB := readCubinHexFile(t, "testdata/kernels.cubin.hex")
	kim, err := sass.OpenCubin(kernelsCB)
	if err != nil {
		t.Fatal(err)
	}
	kdis, err := sass.Native.DisassembleCUBIN(kernelsCB)
	if err != nil {
		t.Fatal(err)
	}
	for _, fn := range kdis.Functions {
		gotC, err := kim.ContractFrom(sass.Native, fn.Name)
		if err != nil {
			t.Fatalf("kernels.cubin.hex %s: %v", fn.Name, err)
		}
		checkedKernels++
		if hasLiveNvdisasm == nil {
			liveC, err := kim.ContractFrom(nvSrc, fn.Name)
			if err != nil {
				t.Fatalf("kernels.cubin.hex %s live nvdisasm: %v", fn.Name, err)
			}
			assertContractsEqual(t, "kernels.cubin.hex:"+fn.Name, gotC, liveC)
		}
	}

	if checkedKernels < 20 {
		t.Fatalf("checked only %d kernel contracts, want >= 20", checkedKernels)
	}
}

func TestConsumersAgreeAcrossSources(t *testing.T) {
	for _, reqSM := range []string{"sm_90a", "sm_121a"} {
		if _, err := sass.Decode(reqSM, [16]byte{}); errors.Is(err, sass.ErrNoISATables) {
			t.Skipf("skipping native Decode consumer differential check (%s): %v", reqSM, err)
		}
	}
	pairs := []struct {
		cubin string
		sass  string
	}{
		{"testdata/effects-sm90.cubin.hex", "testdata/effects-sm90.sass"},
		{"../../obs/internal/obsprofcore/testdata/inline.cubin.hex", "../../obs/internal/obsprofcore/testdata/inline.sass"},
		{"../../obs/internal/obsprofcore/testdata/kernels.cubin.hex", "../../obs/internal/obsprofcore/testdata/kernels.sass"},
		{"../../obs/internal/obsprofcore/testdata/main.cubin.hex", "../../obs/internal/obsprofcore/testdata/main.sass"},
		{"testdata/hierarchy/control.sm_100a.cubin.hex", "testdata/hierarchy/control.sm_100a.sass"},
		{"testdata/align/align.cubin.hex", "testdata/align/align.sass"},
		{"testdata/fault/fault.cubin.hex", "testdata/fault/fault.sass"},
		{"testdata/hierarchy/control.sm_121a.cubin.hex", "testdata/hierarchy/control.sm_121a.sass"},
		{"testdata/roundtrip/sm121a-roundtrip.cubin.hex", "testdata/roundtrip/sm121a-roundtrip.sass"},
		{"testdata/waits/bounded.sm_121a.cubin.hex", "testdata/waits/bounded.sm_121a.sass"},
		{"testdata/waits/bounded.mutant.sm_121a.cubin.hex", "testdata/waits/bounded.mutant.sm_121a.sass"},
	}

	_, hasLiveNvdisasm := exec.LookPath("nvdisasm")
	nvSrc := sass.NvdisasmSource{}

	compareDisassemblies := func(cubinName, refLabel string, im *sass.CubinImage, kByName map[string]host_elf.Kernel, nativeDis, refDis *sass.Disassembly, refHasHex bool) {
		for _, refFn := range refDis.Functions {
			natFn := nativeDis.Function(refFn.Name)
			if natFn == nil {
				t.Fatalf("%s (%s): missing native function %s", cubinName, refLabel, refFn.Name)
			}

			// Consumer 1: ExtractEffects & AlignedAccesses
			if layout, err := im.ParamLayout(refFn.Name); err == nil {
				natEff, natErr := sass.ExtractEffects(natFn, layout)
				refEff, refErr := sass.ExtractEffects(refFn, layout)
				if (natErr == nil) != (refErr == nil) {
					t.Errorf("%s %s (%s): ExtractEffects err mismatch native=%v ref=%v", cubinName, refFn.Name, refLabel, natErr, refErr)
				} else if natErr == nil && !reflect.DeepEqual(natEff, refEff) {
					t.Errorf("%s %s (%s): ExtractEffects mismatch\n  native: %+v\n  ref:    %+v", cubinName, refFn.Name, refLabel, natEff, refEff)
				}
			}
			if kinfo, ok := kByName[refFn.Name]; ok {
				natAcc, natErr := sass.AlignedAccesses(natFn, kinfo)
				refAcc, refErr := sass.AlignedAccesses(refFn, kinfo)
				if (natErr == nil) != (refErr == nil) {
					t.Errorf("%s %s (%s): AlignedAccesses err mismatch native=%v ref=%v", cubinName, refFn.Name, refLabel, natErr, refErr)
				} else if natErr == nil && !reflect.DeepEqual(natAcc, refAcc) {
					t.Errorf("%s %s (%s): AlignedAccesses mismatch\n  native: %+v\n  ref:    %+v", cubinName, refFn.Name, refLabel, natAcc, refAcc)
				}
			}

			// Consumer 2 & 3: CFG, Waits, Liveness, and ComputePressure
			natCFG, natCFGErr := sass.NewCFG(natFn)
			refCFG, refCFGErr := sass.NewCFG(refFn)
			if (natCFGErr == nil) != (refCFGErr == nil) {
				t.Fatalf("%s %s (%s): NewCFG err mismatch native=%v ref=%v", cubinName, refFn.Name, refLabel, natCFGErr, refCFGErr)
			}
			if natCFGErr == nil {
				if len(natCFG.Blocks) != len(refCFG.Blocks) {
					if !(len(natCFG.Blocks) == len(refCFG.Blocks)+1 && isAllNOP(natCFG.Blocks[len(natCFG.Blocks)-1])) {
						t.Errorf("%s %s (%s): CFG block count native=%d ref=%d", cubinName, refFn.Name, refLabel, len(natCFG.Blocks), len(refCFG.Blocks))
					}
				}
				if !reflect.DeepEqual(natCFG.Edges, refCFG.Edges) {
					t.Errorf("%s %s (%s): CFG edges mismatch\n  native: %+v\n  ref:    %+v", cubinName, refFn.Name, refLabel, natCFG.Edges, refCFG.Edges)
				}
				natW := natCFG.Waits()
				refW := refCFG.Waits()
				if len(natW) != len(refW) {
					t.Errorf("%s %s (%s): Waits count native=%d ref=%d", cubinName, refFn.Name, refLabel, len(natW), len(refW))
				}

				natPress, natPErr := sass.ComputePressure(natFn, sass.Arch(nativeDis.Target))
				if natPErr != nil {
					t.Fatalf("%s %s (%s): native ComputePressure failed: %v", cubinName, refFn.Name, refLabel, natPErr)
				}
				refPress, refPErr := sass.ComputePressure(refFn, sass.Arch(nativeDis.Target))
				if refPErr != nil {
					if refHasHex {
						t.Fatalf("%s %s (%s): ref ComputePressure failed despite hex encodings: %v", cubinName, refFn.Name, refLabel, refPErr)
					}
				} else {
					for pc, wp := range refPress {
						if gp, ok := natPress[pc]; !ok || gp != wp {
							t.Errorf("%s %s@%#x (%s): ComputePressure native=%+v ref=%+v", cubinName, refFn.Name, pc, refLabel, gp, wp)
							break
						}
					}
				}
			}
		}
	}

	for _, p := range pairs {
		cb := readCubinHexFile(t, p.cubin)
		im, err := sass.OpenCubin(cb)
		if err != nil {
			t.Fatal(err)
		}
		ef, err := host_elf.OpenCubin(bytes.NewReader(cb))
		if err != nil {
			t.Fatal(err)
		}
		ks, err := host_elf.Kernels(ef)
		if err != nil {
			t.Fatal(err)
		}
		kByName := make(map[string]host_elf.Kernel, len(ks))
		for _, k := range ks {
			kByName[k.Name] = k
		}

		nativeDis, err := sass.Native.DisassembleCUBIN(cb)
		if err != nil {
			t.Fatalf("%s: Native.DisassembleCUBIN: %v", p.cubin, err)
		}
		sassBytes, err := os.ReadFile(p.sass)
		if err != nil {
			t.Fatal(err)
		}
		listDis, err := sass.Parse(bytes.NewReader(sassBytes))
		if err != nil {
			t.Fatal(err)
		}
		listHasHex := len(listDis.Functions) > 0 && len(listDis.Functions[0].Instructions) > 0 && listDis.Functions[0].Instructions[0].Encoding.Present()
		compareDisassemblies(p.cubin, "listing", im, kByName, nativeDis, listDis, listHasHex)

		if hasLiveNvdisasm == nil {
			liveDis, err := nvSrc.DisassembleCUBIN(cb)
			if err != nil {
				t.Fatalf("%s: NvdisasmSource.DisassembleCUBIN: %v", p.cubin, err)
			}
			compareDisassemblies(p.cubin, "live-nvdisasm", im, kByName, nativeDis, liveDis, true)
		}

		// Also check DecodeCUBINWithPressure populates pressure cleanly on non-degenerate CUBINs.
		withPress, err := sass.DecodeCUBINWithPressure(cb)
		if err != nil {
			t.Fatalf("%s: DecodeCUBINWithPressure: %v", p.cubin, err)
		}
		if withPress.PressureErr != nil {
			t.Errorf("%s: unexpected PressureErr: %v", p.cubin, withPress.PressureErr)
		}
	}
}

func isAllNOP(b sass.BasicBlock) bool {
	for _, in := range b.Instructions {
		if in.Opcode != "NOP" {
			return false
		}
	}
	return len(b.Instructions) > 0
}
