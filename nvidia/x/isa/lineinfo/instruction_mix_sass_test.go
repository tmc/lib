package lineinfo

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

// TestClassifyCompiledTensorOpcodes classifies the tensor instructions
// ptxas 13.4 emits for each PTX probe in testdata/mma (see gen.sh there).
// Each probe kernel holds one tensor PTX instruction; want names the
// precision its SASS must count as, or, after "reject:", a substring of the
// reason it must be refused.
func TestClassifyCompiledTensorOpcodes(t *testing.T) {
	mmaSync := func(fp8 string) map[string]string {
		m := map[string]string{
			"mma_bf16":       string(obsmodel.BF16Tensor),
			"mma_f16":        string(obsmodel.FP16Tensor),
			"mma_f16_f16acc": string(obsmodel.FP16Tensor),
			"mma_tf32":       string(obsmodel.TF32Tensor),
			"mma_s8":         string(obsmodel.INT8Tensor),
			"mma_u8s8":       string(obsmodel.INT8Tensor),
			"mma_s4":         "reject:unsupported or ambiguous IMMA modifier",
			"mma_f64":        string(obsmodel.FP64),
		}
		if fp8 != "" {
			m["mma_e4m3"] = fp8
			m["mma_e5m2_e4m3"] = fp8
			m["mma_e4m3_f16acc"] = fp8
		}
		return m
	}
	// sm_90a and sm_100a have no FP8 mma.sync: ptxas converts the inputs
	// and emits HMMA, so the SASS counts as FP16 tensor work.
	emulated := mmaSync(string(obsmodel.FP16Tensor))
	// From sm_90a on, ptxas widens S4 to S8 and emits IMMA.16832.S8.S8.
	emulated["mma_s4"] = string(obsmodel.INT8Tensor)
	sm121 := mmaSync(string(obsmodel.FP8Tensor))
	sm121["mma_s4"] = string(obsmodel.INT8Tensor)
	const descriptor = "reject:in the instruction descriptor"
	const noPrecision = "reject:no obsmodel.Precision representation"
	for file, want := range map[string]map[string]string{
		"mma.sm_80.sass":   mmaSync(""),
		"mma.sm_89.sass":   mmaSync(string(obsmodel.FP8Tensor)),
		"mma.sm_90a.sass":  emulated,
		"mma.sm_100a.sass": emulated,
		"mma.sm_121a.sass": sm121,
		"mmafp4.sm_121a.sass": {
			"mma_bf16":        string(obsmodel.BF16Tensor),
			"mma_f16":         string(obsmodel.FP16Tensor),
			"mma_tf32":        string(obsmodel.TF32Tensor),
			"mma_e4m3":        string(obsmodel.FP8Tensor),
			"mma_s8":          string(obsmodel.INT8Tensor),
			"mma_f8f6f4_e2m1": noPrecision,
			"mma_mxf4nvf4":    noPrecision,
		},
		"wgmma.sm_90a.sass": {
			"wg_bf16":   string(obsmodel.BF16Tensor),
			"wg_f16":    string(obsmodel.FP16Tensor),
			"wg_f16acc": string(obsmodel.FP16Tensor),
			"wg_tf32":   string(obsmodel.TF32Tensor),
			"wg_e4m3":   string(obsmodel.FP8Tensor),
			"wg_e5m2":   string(obsmodel.FP8Tensor),
			"wg_s8":     string(obsmodel.INT8Tensor),
			"wg_u8":     string(obsmodel.INT8Tensor),
			"wg_b1":     noPrecision,
		},
		"tcgen05.sm_100a.sass": {
			"tc_f16":      descriptor,
			"tc_f16_2cta": descriptor,
			"tc_tf32":     descriptor,
			"tc_f8f6f4":   descriptor,
			"tc_mxf8f6f4": descriptor,
			"tc_i8":       string(obsmodel.INT8Tensor),
			"tc_mxf4":     noPrecision,
			"tc_mxf4nvf4": noPrecision,
		},
	} {
		t.Run(file, func(t *testing.T) {
			data, err := os.ReadFile(filepath.Join("testdata", "mma", file))
			if err != nil {
				t.Fatal(err)
			}
			d, err := sass.Parse(strings.NewReader(string(data)))
			if err != nil {
				t.Fatal(err)
			}
			seen := map[string]bool{}
			for _, fn := range d.Functions {
				w, ok := want[fn.Name]
				if !ok {
					t.Errorf("function %s has no expectation", fn.Name)
					continue
				}
				seen[fn.Name] = true
				var tensor int
				for _, inst := range fn.Instructions {
					if !strings.Contains(strings.SplitN(inst.Opcode, ".", 2)[0], "MMA") {
						continue
					}
					tensor++
					prec, counted, reason := classifyPrecisionOpcode(inst.Opcode)
					if r, ok := strings.CutPrefix(w, "reject:"); ok {
						if counted || !strings.Contains(reason, r) {
							t.Errorf("%s: %s = (%q, %t, %q), want refused with %q", fn.Name, inst.Opcode, prec, counted, reason, r)
						}
					} else if !counted || string(prec) != w {
						t.Errorf("%s: %s = (%q, %t, %q), want %s", fn.Name, inst.Opcode, prec, counted, reason, w)
					}
				}
				if tensor == 0 {
					t.Errorf("%s has no tensor instruction", fn.Name)
				}
			}
			for name := range want {
				if !seen[name] {
					t.Errorf("no function %s in %s", name, file)
				}
			}
		})
	}
}
