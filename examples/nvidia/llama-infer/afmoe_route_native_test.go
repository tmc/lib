package main

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// afmoeSerialRouteCUDA is the single-thread AFMoERoute kernel that the
// 128-thread rank kernel replaced, kept verbatim as the bit-exact oracle.
const afmoeSerialRouteCUDA = `
extern "C" __global__ void AFMoERouteSerial(
    const float* logits, const float* bias, int* ids, float* weights, int* fault,
    int experts, int top_k, int normalize, float epsilon, float scale
) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || experts < 1 || experts > 128 ||
        top_k < 1 || top_k > experts) return;
    float scores[128];
    float selection[128];
    bool selected[128];
    for (int e = 0; e < experts; e++) {
        if (!isfinite(logits[e]) || (bias && !isfinite(bias[e]))) {
            atomicOr(fault, 1);
            return;
        }
        scores[e] = 1.0f / (1.0f + expf(-logits[e]));
        selection[e] = __fadd_rn(scores[e], bias ? bias[e] : 0.0f);
        selected[e] = false;
    }
    float sum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        int best = -1;
        for (int e = 0; e < experts; e++) {
            if (!selected[e] && (best < 0 || selection[e] > selection[best])) best = e;
        }
        ids[k] = best;
        weights[k] = scores[best];
        selected[best] = true;
        sum = __fadd_rn(sum, scores[best]);
    }
    float denominator = __fadd_rn(sum, epsilon);
    for (int k = 0; k < top_k; k++) {
        float weight = normalize ? weights[k] / denominator : weights[k];
        weights[k] = __fmul_rn(weight, scale);
    }
}
`

func afmoeNativeSerialRoute(t *testing.T, dev *cuda.Device) driver.Function {
	t.Helper()
	compiled, err := nvrtcx.Compile(afmoeSerialRouteCUDA,
		nvrtcx.WithName("afmoe_route_serial.cu"), nvrtcx.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(releaseErrorOwner(err))
	}
	mod, err := compiled.Load(dev)
	if err != nil {
		t.Fatal(releaseErrorOwner(err))
	}
	t.Cleanup(func() {
		if err := dev.WithContext(mod.Close); err != nil {
			t.Error(err)
		}
	})
	var fn driver.Function
	if err := dev.WithContext(func() (err error) {
		fn, err = mod.Function("AFMoERouteSerial")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return fn
}

// TestAFMoENativeRouteMatchesSerial runs the rank kernel and the serial
// kernel it replaced on the same inputs and requires identical fault words,
// IDs and weight bits. Coarse value grids force selection-score ties.
func TestAFMoENativeRouteMatchesSerial(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMoEKernels(t, dev)
	serial := afmoeNativeSerialRoute(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(1, 2))
	l := afmoeNativeUpload(t, dev, make([]float32, 128))
	b := afmoeNativeUpload(t, dev, make([]float32, 128))
	dids := afmoeNativeUpload(t, dev, make([]int32, 128))
	dweights := afmoeNativeUpload(t, dev, make([]float32, 128))
	dfault := afmoeNativeUpload(t, dev, []int32{0})
	// Sentinels show that a faulting route writes neither IDs nor weights.
	ids, weights := make([]int32, 128), make([]float32, 128)
	for i := range ids {
		ids[i], weights[i] = -7, -7
	}
	run := func(fn driver.Function, block uint32, logits, bias []float32, experts, k int, normalize int32) (int32, []int32, []float32) {
		var bp any = driver.DevicePtr(0)
		if bias != nil {
			if err := b.CopyFromHost(bias); err != nil {
				t.Fatal(err)
			}
			bp = b
		}
		for _, err := range []error{l.CopyFromHost(logits), dids.CopyFromHost(ids), dweights.CopyFromHost(weights), dfault.CopyFromHost([]int32{0})} {
			if err != nil {
				t.Fatal(err)
			}
		}
		if err := emit(cudalaunch.Kernel(fn).Grid(1, 1, 1).Block(block, 1, 1), l, bp, dids, dweights, dfault, int32(experts), int32(k), normalize, float32(1e-20), float32(2.826)); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		return afmoeNativeDownload(t, dfault)[0], afmoeNativeDownload(t, dids)[:k], afmoeNativeDownload(t, dweights)[:k]
	}
	for trial := range 2000 {
		experts := 128
		switch trial % 5 {
		case 3:
			experts = 1 + r.IntN(128)
		case 4:
			experts = 1
		}
		k := min(experts, 8)
		if trial%7 == 0 {
			k = 1 + r.IntN(experts)
		}
		normalize := int32(1 - trial%3/2)
		logits, bias := make([]float32, 128), make([]float32, 128)
		for e := range logits {
			switch trial % 4 {
			case 0: // realistic BF16 logits and small biases
				logits[e] = afmoeBF16(float32(r.NormFloat64() * 3))
				bias[e] = float32(r.NormFloat64() * 0.01)
			case 1: // ties in both score and bias
				logits[e] = float32(r.IntN(3) - 1)
				bias[e] = float32(r.IntN(2)) / 4
			case 2: // saturated sigmoid: scores of exactly 0 and 1
				logits[e] = float32(r.IntN(3)-1) * 200
				bias[e] = 0
			default:
				logits[e] = float32(r.NormFloat64())
				bias[e] = float32(r.NormFloat64())
			}
		}
		if trial%11 == 0 {
			bias = nil
		}
		if trial%13 == 0 {
			logits[r.IntN(experts)] = float32(math.NaN())
		}
		if trial%17 == 0 && bias != nil {
			bias[r.IntN(experts)] = float32(math.Inf(1))
		}
		wantFault, wantIDs, wantWeights := run(serial, 1, logits, bias, experts, k, normalize)
		fault, ids, weights := run(m.routeFn, 128, logits, bias, experts, k, normalize)
		if fault != wantFault {
			t.Fatalf("trial %d: fault %d, serial %d", trial, fault, wantFault)
		}
		for i := range k {
			if ids[i] != wantIDs[i] || math.Float32bits(weights[i]) != math.Float32bits(wantWeights[i]) {
				t.Fatalf("trial %d (experts %d, k %d, normalize %d): route %d = %d/%#x, serial %d/%#x",
					trial, experts, k, normalize, i, ids[i], math.Float32bits(weights[i]), wantIDs[i], math.Float32bits(wantWeights[i]))
			}
		}
	}
}
