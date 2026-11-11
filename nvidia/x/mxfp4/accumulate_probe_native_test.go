// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudatest"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

var accProbeOut = flag.String("acc-probe-out", "", "write the measured probe results as JSON to this file")

// accProbeSource holds two kernels, one block of one warp per probe.
// probe_mma runs one NVFP4MMAInstr with the probe's operands in row 0 and
// column 0 (everything else zero) and the accumulator input c in every
// element, and stores all 128 outputs. probe_tree sums the same 64 products
// as Qwen35GEMV does for K = 64 (lane l < 8 adds products 8l..8l+7, then
// an xor butterfly) and adds c. The products are exact, so this agrees
// with Qwen35GEMV's FMA.
const accProbeSource = `typedef unsigned char uint8_t;
typedef unsigned int uint32_t;

extern "C" __global__ void probe_mma(const uint8_t* a, const uint8_t* b, const uint8_t* sa, const uint8_t* sb,
    const float* c, float* d)
{
    const int p = blockIdx.x, lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    a += p * 16 * 32; b += p * 8 * 32; sa += p * 16 * 4; sb += p * 8 * 4;
    const float cv = c[p];
    d += p * 128;
    uint32_t a0 = *(const uint32_t*)(a + g * 32 + t * 4);
    uint32_t a1 = *(const uint32_t*)(a + (g + 8) * 32 + t * 4);
    uint32_t a2 = *(const uint32_t*)(a + g * 32 + 16 + t * 4);
    uint32_t a3 = *(const uint32_t*)(a + (g + 8) * 32 + 16 + t * 4);
    uint32_t b0 = *(const uint32_t*)(b + g * 32 + t * 4);
    uint32_t b1 = *(const uint32_t*)(b + g * 32 + 16 + t * 4);
    uint32_t sfa = *(const uint32_t*)(sa + ((lane & 1) ? g + 8 : g) * 4);
    uint32_t sfb = *(const uint32_t*)(sb + g * 4);
    float d0 = cv, d1 = cv, d2 = cv, d3 = cv;
#if defined(EG_HOST_EMU)
    float dv[4] = {d0, d1, d2, d3};
    const uint32_t av[4] = {a0, a1, a2, a3}, bv[2] = {b0, b1};
    eg_emu_mma_nvfp4_16864(dv, av, bv, sfa, sfb);
    d0 = dv[0], d1 = dv[1], d2 = dv[2], d3 = dv[3];
#else
    asm volatile("` + NVFP4MMAAsm + `\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#endif
    d[g * 8 + 2 * t] = d0;
    d[g * 8 + 2 * t + 1] = d1;
    d[(g + 8) * 8 + 2 * t] = d2;
    d[(g + 8) * 8 + 2 * t + 1] = d3;
}

extern "C" __global__ void probe_tree(const float* w, const float* x, const float* c, float* out)
{
    const int p = blockIdx.x, lane = threadIdx.x;
    w += p * 64; x += p * 64;
    float acc = 0.0f;
    if (lane < 8)
        for (int k = 8 * lane; k < 8 * lane + 8; k++) acc = __fadd_rn(acc, w[k] * x[k]); // exact products
    for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if (lane == 0) out[p] = __fadd_rn(acc, c[p]);
}
`

// TestAccProbeNative runs the accumulation probes on an sm_120-family GPU
// and reports which hypotheses the MMA's results match. The plain FP32 warp
// tree is the positive control: it must equal treeModel on every probe, or
// the instrument (operand encoding, readback) is broken. Every MMA output
// other than row 0 column 0 must equal c, which checks that the probe's
// operands reach only that element.
func TestAccProbeNative(t *testing.T) {
	probes := accProbes()
	arch, mma, tree := runAccProbes(t, probes)
	preds := accPredictions()
	measured := map[string]float32{}
	type row struct {
		Probe string  `json:"probe"`
		MMA   float32 `json:"mma"`
		Tree  float32 `json:"tree"`
	}
	var rows []row
	for i, p := range probes {
		measured[p.Name] = mma[i]
		rows = append(rows, row{p.Name, mma[i], tree[i]})
		t.Logf("%-22s mma %-16.10g exact %-22s tree %.10g", p.Name, mma[i], preds[i].Exact, tree[i])
	}
	if *accProbeOut != "" {
		bs, err := json.MarshalIndent(map[string]any{"arch": arch, "results": rows, "matches": accMatch(measured, preds)}, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(*accProbeOut, append(bs, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	matches := accMatch(measured, preds)
	t.Logf("hypotheses consistent with every probe: %v", matches)
	if len(matches) != 0 {
		t.Errorf("measured accumulation matches preregistered %v; the recorded results match none", matches)
	}
	checkAccDeclared(t, probes, mma)
}

// runAccProbes runs probes on an sm_120-family GPU, skipping elsewhere, and
// returns the architecture and each probe's MMA and FP32 warp tree
// results. It fails the test if the tree differs from treeModel or an MMA
// output other than row 0 column 0 differs from c.
func runAccProbes(t *testing.T, probes []accProbe) (arch string, mma, tree []float32) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	dev, owner := cudatest.RequireOwned(ctx, t, cudatest.MinCompute(12, 0))
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major != 12 {
		t.Skipf("SKIPPED, NOT VERIFIED: sm_%d%d is not in the sm_120 family", major, minor)
	}
	arch = fmt.Sprintf("sm_%d%da", major, minor)
	compiled, err := nvrtcx.Compile(accProbeSource, nvrtcx.WithName("acc_probe.cu"), nvrtcx.WithPhysicalArchTarget(arch), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatalf("compile for %s: %v", arch, err)
	}
	module, _, err := compiled.LoadOwnedOutput(dev, nvrtcx.OutputCUBIN)
	if module != nil {
		owner.Defer(module.Close)
	}
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	mmaK, err := module.Function("probe_mma")
	if err != nil {
		t.Fatal(err)
	}
	treeK, err := module.Function("probe_tree")
	if err != nil {
		t.Fatal(err)
	}

	n := len(probes)
	in := newAccProbeInputs(t, probes)
	a, b, sa, sb, c, w, x := in.a, in.b, in.sa, in.sb, in.c, in.w, in.x
	d := make([]float32, n*128)
	tree = make([]float32, n)
	err = dev.WithContext(func() error {
		bytesUp := func(v []byte) (cudamem.Slice[uint8], error) {
			s, err := cudamem.Alloc[uint8](dev, len(v))
			if err != nil {
				return s, err
			}
			owner.Defer(s.Free)
			return s, s.CopyFromHost(v)
		}
		floatsUp := func(v []float32) (cudamem.Slice[float32], error) {
			s, err := cudamem.Alloc[float32](dev, len(v))
			if err != nil {
				return s, err
			}
			owner.Defer(s.Free)
			return s, s.CopyFromHost(v)
		}
		nan := func(k int) []float32 {
			v := make([]float32, k)
			for i := range v {
				v[i] = float32(math.NaN())
			}
			return v
		}
		ga, err := bytesUp(a)
		if err != nil {
			return err
		}
		gb, err := bytesUp(b)
		if err != nil {
			return err
		}
		gsa, err := bytesUp(sa)
		if err != nil {
			return err
		}
		gsb, err := bytesUp(sb)
		if err != nil {
			return err
		}
		gc, err := floatsUp(c)
		if err != nil {
			return err
		}
		gw, err := floatsUp(w)
		if err != nil {
			return err
		}
		gx, err := floatsUp(x)
		if err != nil {
			return err
		}
		gd, err := floatsUp(nan(len(d)))
		if err != nil {
			return err
		}
		gt, err := floatsUp(nan(n))
		if err != nil {
			return err
		}
		if err := cudalaunch.OwnedKernel(mmaK).Grid(uint32(n), 1, 1).Block(32, 1, 1).Launch(ga, gb, gsa, gsb, gc, gd); err != nil {
			return fmt.Errorf("launch probe_mma: %w", err)
		}
		if err := cudalaunch.OwnedKernel(treeK).Grid(uint32(n), 1, 1).Block(32, 1, 1).Launch(gw, gx, gc, gt); err != nil {
			return fmt.Errorf("launch probe_tree: %w", err)
		}
		if err := gd.CopyToHost(d); err != nil {
			return err
		}
		return gt.CopyToHost(tree)
	})
	if err != nil {
		t.Fatal(err)
	}

	for i, p := range probes {
		for e := 1; e < 128; e++ {
			if v := d[i*128+e]; math.Float32bits(v) != math.Float32bits(p.C) {
				t.Errorf("%s: output %d (row %d col %d) = %v, want c = %v: operands leaked", p.Name, e, e/8, e%8, v, p.C)
			}
		}
		mma = append(mma, d[i*128])
		if want := treeModel(p.C, p); math.Float32bits(tree[i]) != math.Float32bits(want) {
			t.Errorf("control: %s: FP32 warp tree = %v, want %v (treeModel)", p.Name, tree[i], want)
		}
	}
	return arch, mma, tree
}

// accProbeInputs are the probe kernels' buffers for a list of probes.
type accProbeInputs struct {
	a, b, sa, sb []byte
	c, w, x      []float32
}

func newAccProbeInputs(t *testing.T, probes []accProbe) accProbeInputs {
	t.Helper()
	n := len(probes)
	a := make([]byte, n*16*32)
	b := make([]byte, n*8*32)
	sa := make([]byte, n*16*4)
	sb := make([]byte, n*8*4)
	c := make([]float32, n)
	w := make([]float32, n*64)
	x := make([]float32, n*64)
	one := cudadtype.E4M3bits(1)
	for i := range sa {
		sa[i] = one
	}
	for i := range sb {
		sb[i] = one
	}
	for i, p := range probes {
		c[i] = p.C
		for blk := range 4 {
			sa[i*64+blk] = cudadtype.E4M3bits(p.SFA[blk])
			sb[i*32+blk] = cudadtype.E4M3bits(p.SFB[blk])
			if cudadtype.E4M3frombits(sa[i*64+blk]) != p.SFA[blk] || cudadtype.E4M3frombits(sb[i*32+blk]) != p.SFB[blk] {
				t.Fatalf("%s: block %d scales %v, %v are not E4M3 values", p.Name, blk, p.SFA[blk], p.SFB[blk])
			}
		}
		for _, tm := range p.Terms {
			ca, cb := cudadtype.E2M1bits(tm.A), cudadtype.E2M1bits(tm.B)
			if cudadtype.E2M1frombits(ca) != tm.A || cudadtype.E2M1frombits(cb) != tm.B {
				t.Fatalf("%s: k %d values %v, %v are not E2M1", p.Name, tm.K, tm.A, tm.B)
			}
			a[i*16*32+tm.K/2] |= ca << (4 * (tm.K % 2))
			b[i*8*32+tm.K/2] |= cb << (4 * (tm.K % 2))
			w[i*64+tm.K] = tm.A * p.SFA[tm.K/16]
			x[i*64+tm.K] = tm.B * p.SFB[tm.K/16]
		}
	}

	return accProbeInputs{a, b, sa, sb, c, w, x}
}

// TestAccConfirmNative runs the confirmation probes and requires exactly
// one of accConfirmModels to match.
func TestAccConfirmNative(t *testing.T) {
	probes := accConfirmProbes()
	_, mma, tree := runAccProbes(t, probes)
	preds := accConfirmPredictions()
	measured := map[string]float32{}
	for i, p := range probes {
		measured[p.Name] = mma[i]
		t.Logf("%-22s mma %-16.10g exact %-22s tree %.10g align39-rz %.10g flush18-rz %.10g",
			p.Name, mma[i], preds[i].Exact, tree[i], preds[i].MMA["align39-rz"], preds[i].MMA["flush18-rz"])
	}
	matches := accConfirmMatch(measured, preds)
	t.Logf("confirmation models consistent with every probe: %v", matches)
	if len(matches) != 0 {
		t.Errorf("confirmation matches %v; the recorded results match neither", matches)
	}
	checkAccDeclared(t, probes, mma)
}

// TestAccRound3Native runs the round-3 probes and requires exactly one of
// accRound3Models to match.
func TestAccRound3Native(t *testing.T) {
	probes := accRound3Probes()
	_, mma, tree := runAccProbes(t, probes)
	preds := accRound3Predictions()
	measured := map[string]float32{}
	for i, p := range probes {
		measured[p.Name] = mma[i]
		t.Logf("%-22s mma %-16.10g exact %-22s tree %.10g", p.Name, mma[i], preds[i].Exact, tree[i])
	}
	matches := accRound3Match(measured, preds)
	t.Logf("round-3 models consistent with every probe: %v", matches)
	if len(matches) != 1 || matches[0] != nvfp4MMAAccumulation {
		t.Errorf("round 3 matches %v, want exactly the declared %q", matches, nvfp4MMAAccumulation)
	}
	checkAccDeclared(t, probes, mma)
}

// TestAccRound4Native runs the round-4 probes and requires exactly the
// declared model to match.
func TestAccRound4Native(t *testing.T) {
	probes := accRound4Probes()
	_, mma, tree := runAccProbes(t, probes)
	preds := accRound4Predictions()
	measured := map[string]float32{}
	for i, p := range probes {
		measured[p.Name] = mma[i]
		t.Logf("%-22s mma %-16.10g exact %-22s tree %.10g", p.Name, mma[i], preds[i].Exact, tree[i])
	}
	matches := accRound4Match(measured, preds)
	t.Logf("round-4 models consistent with every probe: %v", matches)
	if len(matches) != 1 || matches[0] != nvfp4MMAAccumulation {
		t.Errorf("round 4 matches %v, want exactly the declared %q", matches, nvfp4MMAAccumulation)
	}
	checkAccDeclared(t, probes, mma)
}
