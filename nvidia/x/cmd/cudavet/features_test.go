package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func makeTestSASSFunc(name string, ops ...string) *cudasass.Function {
	insts := make([]cudasass.Instruction, len(ops))
	for i, op := range ops {
		insts[i] = cudasass.Instruction{Address: uint64(i * 16), Opcode: op}
	}
	return &cudasass.Function{Name: name, Instructions: insts}
}

func TestCheckFeatures(t *testing.T) {
	t.Run("FA52 4-kernel Tile pattern on sm_103 flags all 4 kernels", func(t *testing.T) {
		var tileOps []string
		for range 16 {
			tileOps = append(tileOps, "LDG.E.128")
		}
		for range 12 {
			tileOps = append(tileOps, "STS.128")
		}
		for range 32 {
			tileOps = append(tileOps, "FFMA")
		}
		tileOps = append(tileOps, "EXIT")

		for i := 1; i <= 4; i++ {
			kname := fmt.Sprintf("fa52_tile_k%d", i)
			u := &kernelUnit{
				file:   "fa52.cubin",
				sm:     103,
				target: cudasass.Target{SM: 103, Suffix: "a"},
				k:      elfinspect.Kernel{Name: kname, SharedBytes: 32768},
				opts:   &cubinOptions{DynSmem: -1},
				fn:     makeTestSASSFunc(kname, tileOps...),
			}
			checkFeatures(u)
			if len(u.findings) == 0 {
				t.Fatalf("kernel %s: expected features finding, got none", kname)
			}
			var foundTMA, foundTC bool
			for _, f := range u.findings {
				if f.Check != "features" {
					t.Errorf("check = %q, want features", f.Check)
				}
				if strings.Contains(f.Message, "TMA") && strings.Contains(f.Message, "ldg=16") && strings.Contains(f.Message, "utmaldg=0") {
					foundTMA = true
				}
				if strings.Contains(f.Message, "tcgen05") && strings.Contains(f.Message, "ffma=32") && strings.Contains(f.Message, "utcmma=0") {
					foundTC = true
				}
			}
			if !foundTMA || !foundTC {
				t.Errorf("kernel %s: findings=%+v, want both TMA and tcgen05 unused with exact counts", kname, u.findings)
			}
		}
	})

	t.Run("small utility kernel triggers no false positives", func(t *testing.T) {
		u := &kernelUnit{
			file:   "util.cubin",
			sm:     103,
			target: cudasass.Target{SM: 103, Suffix: "a"},
			k:      elfinspect.Kernel{Name: "bias_add", SharedBytes: 0},
			opts:   &cubinOptions{DynSmem: 0},
			fn:     makeTestSASSFunc("bias_add", "S2R", "IMAD", "LDG.E.128", "LDG.E.128", "FADD", "STG.E.128", "EXIT"),
		}
		checkFeatures(u)
		if len(u.findings) != 0 {
			t.Fatalf("utility kernel bias_add triggered unexpected findings: %+v", u.findings)
		}
	})

	t.Run("sm_121 GB10 does NOT flag tcgen05", func(t *testing.T) {
		var ops []string
		for range 4 {
			ops = append(ops, "UTMALDG.2D")
		}
		for range 24 {
			ops = append(ops, "HMMA.16816.F32")
		}
		ops = append(ops, "EXIT")

		u := &kernelUnit{
			file:   "gb10.cubin",
			sm:     121,
			target: cudasass.Target{SM: 121, Suffix: "a"},
			k:      elfinspect.Kernel{Name: "gb10_gemm", SharedBytes: 32768},
			opts:   &cubinOptions{DynSmem: 0},
			fn:     makeTestSASSFunc("gb10_gemm", ops...),
		}
		checkFeatures(u)
		for _, f := range u.findings {
			if strings.Contains(f.Message, "tcgen05") {
				t.Fatalf("sm_121 must NOT flag tcgen05: %+v", f)
			}
		}
		if len(u.findings) != 0 {
			t.Fatalf("expected 0 findings on clean sm_121 kernel, got %+v", u.findings)
		}
	})
}

func TestCubinVetFeaturesHeadroomResources(t *testing.T) {
	vec4 := "../testdata/thirdparty/triton_add_vec4.cubin.hex"

	t.Run("clean cubin passes all three checks", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runCubinVet([]string{"-json", "-checks", "features,headroom,resources", "-dyn-smem", "101376", vec4}, &stdout, &stderr)
		if code != 0 {
			t.Fatalf("exit %d, want 0\nstdout:\n%s\nstderr:\n%s", code, stdout.String(), stderr.String())
		}
		var rep CubinVetReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal json: %v\n%s", err, stdout.String())
		}
		if !rep.OK {
			t.Fatalf("rep.OK = false, want true: findings=%+v", rep.Findings)
		}
		if len(rep.Kernels) == 0 {
			t.Fatal("expected at least one kernel in report")
		}
	})

	t.Run("headroom violation fails closed with structured finding", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := runCubinVet([]string{"-json", "-checks", "features,headroom,resources", "-dyn-smem", "101377", vec4}, &stdout, &stderr)
		if code != 1 {
			t.Fatalf("exit %d, want 1\nstdout:\n%s\nstderr:\n%s", code, stdout.String(), stderr.String())
		}
		var rep CubinVetReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal json: %v\n%s", err, stdout.String())
		}
		if rep.OK {
			t.Fatal("rep.OK = true, want false")
		}
		var foundHeadroomErr bool
		for _, f := range rep.Findings {
			if f.Check == "headroom" && f.Severity == SeverityError {
				foundHeadroomErr = true
			}
		}
		if !foundHeadroomErr {
			t.Fatalf("expected headroom error finding, got %+v", rep.Findings)
		}
	})
}
