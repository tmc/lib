package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// afmoeSerialBucketCUDA holds the bucket and combine kernels that
// AFMoEBucketRoutes and AFMoECombineTokens replaced, kept verbatim as
// bit-exact oracles.
const afmoeSerialBucketCUDA = `
__device__ __forceinline__ float afmoe_moe_round(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return __uint_as_float(u & 0xffff0000u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

extern "C" __global__ void AFMoEBucketRoutesSerial(
    const int* ids, int n, int* offsets, int* pairs, int* fault
) {
    if (blockIdx.x != 0 || blockDim.x != 128) return;
    __shared__ int counts[128];
    int e = threadIdx.x;
    int count = 0, invalid = 0;
    for (int r = 0; r < n; r++) {
        int id = ids[r];
        count += id == e;
        invalid |= id < 0 || id >= 128;
    }
    counts[e] = count;
    __syncthreads();
    if (e == 0 && invalid) atomicOr(fault, 2);
    int offset = 0;
    for (int o = 0; o < e; o++) offset += counts[o];
    offsets[e] = offset;
    if (e == 127) offsets[128] = offset + count;
    for (int r = 0; r < n && count > 0; r++) {
        if (ids[r] == e) {
            pairs[offset++] = r;
            count--;
        }
    }
}

__device__ __forceinline__ void afmoe_moe_combine(
    const float* shared, const float* outputs, const int* ids,
    const float* weights, float* output, int hidden, int top_k, int wide, int* fault, int j
) {
    if (j >= hidden || top_k < 1 || top_k > 128) return;
    float sum = shared[j];
    if (!isfinite(sum)) { atomicOr(fault, 4); return; }
    int previous = -1;
    for (int k = 0; k < top_k; k++) {
        int best = -1;
        for (int r = 0; r < top_k; r++) {
            if (ids[r] < 0 || ids[r] >= 128 || !isfinite(weights[r])) {
                atomicOr(fault, 2);
                return;
            }
            if (ids[r] > previous && (best < 0 || ids[r] < ids[best])) best = r;
        }
        if (best < 0) { atomicOr(fault, 2); return; }
        float contribution = afmoe_moe_round(__fmul_rn(outputs[(unsigned long long)best * hidden + j], weights[best]));
        sum = __fadd_rn(sum, contribution);
        if (!wide) sum = afmoe_moe_round(sum);
        if (!isfinite(sum)) { atomicOr(fault, 4); return; }
        previous = ids[best];
    }
    output[j] = afmoe_moe_round(sum);
}

extern "C" __global__ void AFMoECombineTokensSerial(
    const float* shared, const float* outputs, const int* ids,
    const float* weights, float* output, int hidden, int top_k, int wide, int* fault, int tokens
) {
    int t = blockIdx.y;
    if (t >= tokens) return;
    unsigned long long row = (unsigned long long)t * hidden;
    unsigned long long route = (unsigned long long)t * top_k;
    afmoe_moe_combine(shared + row, outputs + route * hidden, ids + route, weights + route,
                      output + row, hidden, top_k, wide, fault, blockIdx.x * blockDim.x + threadIdx.x);
}
`

func afmoeNativeSerialBucket(t *testing.T, dev *cuda.Device) (bucket, combine driver.Function) {
	t.Helper()
	compiled, err := nvrtcx.Compile(afmoeSerialBucketCUDA,
		nvrtcx.WithName("afmoe_bucket_serial.cu"), nvrtcx.WithDeviceArch(dev))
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
	if err := dev.WithContext(func() (err error) {
		if bucket, err = mod.Function("AFMoEBucketRoutesSerial"); err != nil {
			return err
		}
		combine, err = mod.Function("AFMoECombineTokensSerial")
		return err
	}); err != nil {
		t.Fatal(err)
	}
	return bucket, combine
}

// afmoeNativeTimeLaunch is afmoeNativeKernelTime for one launch.
func afmoeNativeTimeLaunch(t *testing.T, dev *cuda.Device, n int, l *cudalaunch.Launcher, args ...any) time.Duration {
	t.Helper()
	emit := afmoeNativeEmit(dev)
	return afmoeNativeKernelTime(t, dev, n, func() error { return emit(l, args...) })
}

// TestAFMoENativeBucketMatchesSerial runs AFMoEBucketRoutes and the serial
// kernel it replaced on the same routes and requires identical fault words,
// offsets and bucketed routes (the whole pairs buffer, so neither writes
// past the valid routes). Routes are skewed as Trinity-Mini's are, and some
// trials hold invalid IDs.
func TestAFMoENativeBucketMatchesSerial(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMoEKernels(t, dev)
	serial, _ := afmoeNativeSerialBucket(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(16, 16))
	const maxRoutes = 300 * 8
	ids := afmoeNativeUpload(t, dev, make([]int32, maxRoutes))
	offsets := afmoeNativeUpload(t, dev, make([]int32, 129))
	pairs := afmoeNativeUpload(t, dev, make([]int32, maxRoutes))
	fault := afmoeNativeUpload(t, dev, []int32{0})
	run := func(fn driver.Function, n int) (int32, []int32, []int32) {
		sentinel := make([]int32, maxRoutes)
		for i := range sentinel {
			sentinel[i] = -5
		}
		for _, err := range []error{pairs.CopyFromHost(sentinel), offsets.CopyFromHost(sentinel[:129]), fault.CopyFromHost([]int32{0})} {
			if err != nil {
				t.Fatal(err)
			}
		}
		if err := emit(cudalaunch.Kernel(fn).Grid(1, 1, 1).Block(128, 1, 1), ids, int32(n), offsets, pairs, fault, int32(128)); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		return afmoeNativeDownload(t, fault)[0], afmoeNativeDownload(t, offsets), afmoeNativeDownload(t, pairs)
	}
	for trial := range 200 {
		tokens := []int{1, 17, 128, 300, 16, 33}[trial%6]
		values := afmoeNativeSkewedRoutes(r, tokens, 8, 0.95, float64(trial%3)*2.5)
		n := len(values)
		if trial%5 == 4 {
			n = r.IntN(n + 1)
		}
		if trial%7 == 3 {
			for range 1 + r.IntN(3) {
				values[r.IntN(len(values))] = []int32{-1, 128, 1 << 30}[r.IntN(3)]
			}
		}
		if err := ids.Slice(0, len(values)).CopyFromHost(values); err != nil {
			t.Fatal(err)
		}
		wantFault, wantOffsets, wantPairs := run(serial, n)
		gotFault, gotOffsets, gotPairs := run(m.bucketFn, n)
		if gotFault != wantFault {
			t.Fatalf("trial %d (%d routes): fault %d, serial %d", trial, n, gotFault, wantFault)
		}
		afmoeNativeSameBits(t, fmt.Sprintf("trial %d offsets", trial), gotOffsets, wantOffsets)
		afmoeNativeSameBits(t, fmt.Sprintf("trial %d pairs", trial), gotPairs, wantPairs)
	}
	values := afmoeNativeSkewedRoutes(r, 128, 8, 0.95, 5)
	if err := ids.Slice(0, len(values)).CopyFromHost(values); err != nil {
		t.Fatal(err)
	}
	t.Logf("bucket 1024 routes: serial %v, new %v",
		afmoeNativeTimeLaunch(t, dev, 50, cudalaunch.Kernel(serial).Grid(1, 1, 1).Block(128, 1, 1), ids, int32(len(values)), offsets, pairs, fault),
		afmoeNativeTimeLaunch(t, dev, 50, cudalaunch.Kernel(m.bucketFn).Grid(1, 1, 1).Block(128, 1, 1), ids, int32(len(values)), offsets, pairs, fault, int32(128)))
}

// TestAFMoENativeCombineMatchesSerial runs AFMoECombineTokens and the
// kernel it replaced on the same inputs and requires identical fault words
// and output bits, in both accumulation modes, with some tokens holding
// invalid or duplicate IDs, nonfinite weights, nonfinite shared values or
// routed outputs large enough to overflow the sum.
func TestAFMoENativeCombineMatchesSerial(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMoEKernels(t, dev)
	_, serial := afmoeNativeSerialBucket(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(17, 17))
	const topK = 8
	for _, tt := range []struct {
		hidden, tokens int
		faults         bool
	}{{2048, 1, false}, {2048, 17, false}, {2048, 128, false}, {200, 37, true}, {2048, 33, true}} {
		for _, wide := range []int32{0, 1} {
			t.Run(fmt.Sprintf("h%d_tokens%d_faults%v_wide%d", tt.hidden, tt.tokens, tt.faults, wide), func(t *testing.T) {
				h, tokens := tt.hidden, tt.tokens
				sharedV := afmoeNativeRandom(r, tokens*h, 1)
				outV := afmoeNativeRandom(r, tokens*topK*h, 1)
				idV := afmoeNativeSkewedRoutes(r, tokens, topK, 0.95, 5)
				weightV := afmoeNativeRandom(r, tokens*topK, 0.3)
				if tt.faults {
					for tok := range tokens {
						switch tok % 6 {
						case 1:
							idV[tok*topK+r.IntN(topK)] = 128
						case 2:
							idV[tok*topK+1] = idV[tok*topK+5] // duplicate
						case 3:
							weightV[tok*topK+r.IntN(topK)] = float32(math.Inf(1))
						case 4:
							sharedV[tok*h+r.IntN(h)] = float32(math.NaN())
						case 5:
							outV[(tok*topK+r.IntN(topK))*h+r.IntN(h)] = 3e38
						}
					}
				}
				shared, outputs := afmoeNativeUpload(t, dev, sharedV), afmoeNativeUpload(t, dev, outV)
				ids, weights := afmoeNativeUpload(t, dev, idV), afmoeNativeUpload(t, dev, weightV)
				sentinel := make([]float32, tokens*h)
				for i := range sentinel {
					sentinel[i] = -7
				}
				launch := func(fn driver.Function, out cudamem.Slice[float32], fault cudamem.Slice[int32]) (*cudalaunch.Launcher, []any) {
					return cudalaunch.Kernel(fn).Grid(uint32((h+127)/128), uint32(tokens), 1).Block(128, 1, 1),
						[]any{shared, outputs, ids, weights, out, int32(h), int32(topK), wide, fault, int32(tokens)}
				}
				gotOut, wantOut := afmoeNativeUpload(t, dev, sentinel), afmoeNativeUpload(t, dev, sentinel)
				gotFault, wantFault := afmoeNativeUpload(t, dev, []int32{0}), afmoeNativeUpload(t, dev, []int32{0})
				nl, nargs := launch(m.combineTokensFn, gotOut, gotFault)
				sl, sargs := launch(serial, wantOut, wantFault)
				if err := emit(nl, nargs...); err != nil {
					t.Fatal(err)
				}
				if err := emit(sl, sargs...); err != nil {
					t.Fatal(err)
				}
				afmoeNativeSync(t, dev)
				afmoeNativeSameBits(t, "fault", afmoeNativeDownload(t, gotFault), afmoeNativeDownload(t, wantFault))
				afmoeNativeSameBits(t, "output", afmoeNativeDownload(t, gotOut), afmoeNativeDownload(t, wantOut))
				if tt.faults && afmoeNativeDownload(t, wantFault)[0] != 6 {
					t.Fatalf("fault word %d, want both fault bits 2 and 4 exercised", afmoeNativeDownload(t, wantFault)[0])
				}
				if h == 2048 && tokens == 128 {
					t.Logf("combine tokens %d wide %d: serial %v, new %v", tokens, wide,
						afmoeNativeTimeLaunch(t, dev, 50, sl, sargs...), afmoeNativeTimeLaunch(t, dev, 50, nl, nargs...))
				}
			})
		}
	}
}
