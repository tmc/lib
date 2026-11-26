//go:build linux

package kernelagent

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

const graphProjection = `
extern "C" __global__ void graph_projection(const float *x, const float *w,
                                             float *y, unsigned *marker, int n) {
	const int row = blockIdx.x;
	const int lane = threadIdx.x;
#if ARM == 1
	if (lane == 0) {
		float sum = 0;
		for (int i = 0; i < n; ++i) sum += x[i] * w[row*n+i];
		y[row] = sum * (1.0f / 64);
	}
#else
	__shared__ float partial[128];
	float sum = 0;
	for (int i = lane; i < n; i += 128) sum += x[i] * w[row*n+i];
	partial[lane] = sum;
	__syncthreads();
	for (int step = 64; step > 0; step /= 2) {
		if (lane < step) partial[lane] += partial[lane+step];
		__syncthreads();
	}
	if (lane == 0) {
		float bias = ARM == 2 && row == 11 ? 64 : 0;
		y[row] = partial[0] * (1.0f / 64) + bias;
	}
#endif
	if (row == 0 && lane == 0) marker[0] = ARM;
}
`

// TestNativeGraphProjectionTuning keeps a single graph executable and device
// across a planted logprob veto, observed restore, and exact passing canary.
func TestNativeGraphProjectionTuning(t *testing.T) {
	if os.Getenv("KERNELAGENT_GRAPH_NATIVE") != "1" {
		t.Skip("set KERNELAGENT_GRAPH_NATIVE=1 under the GPU lease")
	}
	if !nativeLease() {
		t.Fatal("native graph projection requires the inherited GPU lease")
	}
	checkNativeGraphErr(t, driver.Load(""))
	checkNativeGraphErr(t, cuda.Init())
	dev, err := cuda.NewDevice(0)
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, dev.Close()) })
	free, total, err := graphProjectionMem(dev)
	checkNativeGraphErr(t, err)
	if free < 256<<20 {
		t.Fatalf("ordinary CUDA free %d bytes below 256 MiB fixture guard", free)
	}
	major, minor, err := dev.ComputeCapability()
	checkNativeGraphErr(t, err)
	t.Logf("ordinary_cuda_free=%d total=%d target=sm_%d%d", free, total, major, minor)

	const (
		family = "graph_projection"
		n      = 32768
		vocab  = 64
		block  = 128
	)
	stream, err := dev.NewStream()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, stream.Close()) })
	weights := graphProjectionValues(vocab*n, 36)
	inputs := [][]float32{
		graphProjectionValues(n, 29),
		graphProjectionValues(n, 57),
		graphProjectionValues(n, 91),
	}
	weightsHash := sha256.New()
	checkNativeGraphErr(t, binary.Write(weightsHash, binary.LittleEndian, weights))
	weightsRoot := fmt.Sprintf("sha256:%x", weightsHash.Sum(nil))
	workloadHash := sha256.New()
	checkNativeGraphErr(t, binary.Write(workloadHash, binary.LittleEndian, inputs[0]))
	fmt.Fprintf(workloadHash, "%s/%d/%d/%d", weightsRoot, n, vocab, block)
	workload := fmt.Sprintf("sha256:%x", workloadHash.Sum(nil))
	reference := make([][]float32, len(inputs))
	for i, input := range inputs {
		logits := make([]float32, vocab)
		for j := range logits {
			var sum float64
			for k, x := range input {
				sum += float64(x) * float64(weights[j*n+k])
			}
			logits[j] = float32(sum / 64)
		}
		reference[i] = logits
	}
	seq := logprob.Sequence{ID: "projection-held-out", TokenIDs: []int32{1, 11, 17, 53}, PromptLen: 1}
	independent := graphProjectionRecord(seq, weightsRoot, "", reference)

	x := allocGraphProjection[float32](t, dev, n)
	y := allocGraphProjection[float32](t, dev, vocab)
	w := allocGraphProjection[float32](t, dev, len(weights))
	marker := allocGraphProjection[uint32](t, dev, 1)
	dormantX := allocGraphProjection[float32](t, dev, n)
	dormantY := allocGraphProjection[float32](t, dev, vocab)
	dormantMarker := allocGraphProjection[uint32](t, dev, 1)
	checkNativeGraphErr(t, w.CopyFromHost(weights))
	checkNativeGraphErr(t, dormantX.CopyFromHost(inputs[0]))

	abi := sha256.Sum256([]byte("x:f32*[32768]:ro,w:f32*[64][32768]:ro,y:f32*[64]:wo,marker:u32*:wo,n:i32=32768;grid=64,block=128,shared=0"))
	kernels := make([]GraphKernel, 3)
	armByModule := make(map[string]int, 3)
	for i := range kernels {
		compiled, err := nvrtc.Compile(graphProjection, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache(),
			nvrtc.WithOutput(nvrtc.OutputCUBIN), nvrtc.WithDefines(fmt.Sprintf("ARM=%d", i+1)))
		checkNativeGraphErr(t, err)
		image := compiled.CUBIN()
		if len(image) == 0 {
			t.Fatal("native fixture did not produce a CUBIN")
		}
		mod, err := cuda.LoadModule(dev, image)
		checkNativeGraphErr(t, err)
		t.Cleanup(func() { checkNativeGraphErr(t, mod.Close()) })
		kernel, err := mod.Function(family)
		checkNativeGraphErr(t, err)
		kernels[i] = GraphKernel{Function: kernel.Raw(), Module: fmt.Sprintf("sha256:%x", sha256.Sum256(image)), ABI: abi}
		armByModule[kernels[i].Module] = i + 1
		t.Logf("arm=%d module=%s", i+1, kernels[i].Module)
	}

	launch := func(k GraphKernel) *cuda.Launcher {
		return cuda.RawKernel(k.Function).Grid(vocab, 1, 1).Block(block, 1, 1).On(stream)
	}
	runDormant := func(k GraphKernel) error {
		return launch(k).Launch(dormantX, w, dormantY, dormantMarker, int32(n))
	}
	profile, profileErr := limiter.Collect(dev, limiter.Kernel{
		Name: family, Launch: limiter.Launch{Grid: [3]int{vocab, 1, 1}, Block: [3]int{block, 1, 1}},
		Stream: stream.Raw(), Run: func() error { return runDormant(kernels[0]) },
	}, limiter.Options{Timed: 4, Sampled: 3})
	checkNativeGraphErr(t, stream.Synchronize(context.Background()))

	graphOwner, err := graph.New(dev)
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, graphOwner.Close()) })
	node, err := graphOwner.AddLauncher(launch(kernels[0]), []any{x, w, y, marker, int32(n)})
	checkNativeGraphErr(t, err)
	exec, err := graphOwner.Instantiate()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, exec.Close()) })

	start, err := dev.NewEvent()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, start.Close()) })
	stop, err := dev.NewEvent()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, stop.Close()) })
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	measure := func(ctx context.Context, module string) (r timing.Receipt, err error) {
		if err := ctx.Err(); err != nil {
			return r, err
		}
		arm := armByModule[module]
		if arm == 0 {
			return r, fmt.Errorf("unknown dormant module %s", module)
		}
		defer func() {
			err = errors.Join(err, stream.Synchronize(context.Background()))
		}()
		if err := dormantMarker.CopyFromHost([]uint32{0}); err != nil {
			return r, err
		}
		if err := start.Record(stream); err != nil {
			return r, err
		}
		if err := runDormant(kernels[arm-1]); err != nil {
			return r, err
		}
		if err := stop.Record(stream); err != nil {
			return r, err
		}
		if err := stop.Synchronize(ctx); err != nil {
			return r, err
		}
		d, err := stop.ElapsedSince(start)
		if err != nil {
			return r, err
		}
		tag := make([]uint32, 1)
		if err := dormantMarker.CopyToHost(tag); err != nil {
			return r, err
		}
		if tag[0] != uint32(arm) {
			return r, fmt.Errorf("dormant kernel wrote variant %d, want %d", tag[0], arm)
		}
		r.Complete = true
		r.TimingKind = timing.TimingCUDAEvent
		r.Provenance = map[string]string{"executable_identity": module, "workload_key": workload}
		err = r.RecordTiming(timing.TimingCUDAEvent, d)
		return r, err
	}
	if profileErr != nil {
		t.Logf("CUPTI limiter collection unavailable: %v", profileErr)
		r, err := measure(ctx, kernels[0].Module)
		checkNativeGraphErr(t, err)
		d, err := r.DurationFor(timing.TimingCUDAEvent)
		checkNativeGraphErr(t, err)
		profile = &limiter.Input{Kernel: family, Metrics: map[string]float64{"gpu__time_duration.sum": float64(d.Nanoseconds())}}
	}

	// This owns the only stream and executable. Draining here leaves no live
	// requests while the experimental node is installed and tested.
	quarantined := false
	read := func(ctx context.Context, input []float32) (got []float32, arm int, err error) {
		if quarantined {
			return nil, 0, errors.New("graph is quarantined")
		}
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		if err := x.CopyFromHost(input); err != nil {
			return nil, 0, err
		}
		if err := marker.CopyFromHost([]uint32{0}); err != nil {
			return nil, 0, err
		}
		defer func() {
			err = errors.Join(err, stream.Synchronize(context.Background()))
		}()
		if err := exec.Launch(stream); err != nil {
			return nil, 0, err
		}
		if err := stream.Synchronize(ctx); err != nil {
			return nil, 0, err
		}
		got = make([]float32, vocab)
		tag := make([]uint32, 1)
		if err := y.CopyToHost(got); err != nil {
			return nil, 0, err
		}
		if err := marker.CopyToHost(tag); err != nil {
			return nil, 0, err
		}
		return got, int(tag[0]), nil
	}
	requireReadback := func(arm int) {
		t.Helper()
		logits, observed, err := read(ctx, inputs[0])
		checkNativeGraphErr(t, err)
		if observed != arm || !slices.Equal(logits, reference[0]) {
			t.Fatalf("resident readback: observed arm %d, want %d and exact reference logits", observed, arm)
		}
	}
	requireReadback(1)
	trial := GraphTrial{
		Family: family, Workload: workload, Profile: *profile, Rounds: 6, MinGain: 0.10,
		Timeout: 30 * time.Second, Reference: independent, Gate: logprob.Gate{N: len(inputs), Threshold: 1e-12},
		Measure: measure,
		Quiesce: func(ctx context.Context, module string) (func(), error) {
			_, observed, err := read(ctx, inputs[0])
			if err != nil {
				return nil, err
			}
			if armByModule[module] != observed {
				return nil, fmt.Errorf("wrong incumbent at graph boundary: %d", observed)
			}
			return func() {}, nil
		},
		Verify: func(ctx context.Context) (*logprob.Record, error) {
			logits := make([][]float32, len(inputs))
			var observed int
			for i, input := range inputs {
				got, arm, err := read(ctx, input)
				if err != nil {
					return nil, err
				}
				if arm < 1 || arm > len(kernels) || i > 0 && arm != observed {
					return nil, fmt.Errorf("canary changed arm or emitted invalid execution marker: %d", arm)
				}
				if arm == 3 && !slices.Equal(got, reference[i]) {
					return nil, fmt.Errorf("exact candidate changed the full logits at canary position %d", i+1)
				}
				observed = arm
				logits[i] = got
			}
			return graphProjectionRecord(seq, weightsRoot, kernels[observed-1].Module, logits), nil
		},
		Quarantine: func(err error) {
			quarantined = true
			t.Errorf("graph quarantined: %v", err)
		},
	}
	for _, i := range []int{1, 1, 2} {
		d, err := TuneGraphNode(ctx, exec, node, kernels[0], kernels[i], trial)
		limit := limiter.Unknown
		if d.Diagnostic != nil {
			limit = d.Diagnostic.Limiter
		}
		t.Logf("arm=%d incumbent=%s candidate=%s measured=%d limiter=%v logprob=%+v retained=%t rolled_back=%t error=%v",
			i+1, d.Incumbent, d.Candidate, len(d.Timings), limit, d.Logprob, d.Retained, d.RolledBack, err)
		if i == 1 {
			if err == nil || !d.RolledBack || d.Retained || d.Logprob.Summary.Over == 0 {
				t.Fatalf("biased candidate failed to exercise rollback after the logprob gate: %v", err)
			}
			requireReadback(1)
			continue
		}
		checkNativeGraphErr(t, err)
		if !d.Retained || !d.Logprob.Pass {
			t.Fatal("exact parallel candidate did not remain installed")
		}
		requireReadback(3)
	}
}

func checkNativeGraphErr(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func allocGraphProjection[T any](t *testing.T, dev *cuda.Device, n int) cuda.Slice[T] {
	t.Helper()
	mem, err := cuda.Alloc[T](dev, n)
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, dev.WithContext(mem.Close)) })
	return mem
}

func graphProjectionMem(dev *cuda.Device) (free, total uint, err error) {
	err = dev.WithContext(func() error {
		var err error
		free, total, err = driver.MemGetInfo()
		return err
	})
	return
}

func graphProjectionValues(n int, seed uint32) []float32 {
	x := make([]float32, n)
	for i := range x {
		seed ^= seed << 13
		seed ^= seed >> 17
		seed ^= seed << 5
		x[i] = float32(int(seed%5) - 2)
	}
	return x
}

func graphProjectionRecord(seq logprob.Sequence, weightsRoot, module string, logits [][]float32) *logprob.Record {
	r := &logprob.Record{
		Schema: logprob.Schema, Mode: "raw", Sequence: seq,
		Model: logprob.Model{ID: "fixture-projection", Weights: &logprob.WeightsDigest{Algo: "sha256-raw-f32le", Root: weightsRoot}},
	}
	if module != "" {
		r.Kernels = logprob.Kernels{"decode": {{Name: "graph_projection", ModuleSHA256: module}}}
	}
	for i, row := range logits {
		hi := float64(slices.Max(row))
		var expSum float64
		for _, v := range row {
			expSum += math.Exp(float64(v) - hi)
		}
		token := seq.TokenIDs[i+1]
		p := logprob.Position{Pos: i + 1, Token: token, Phase: "decode"}
		p.SetLogProb(float64(row[token]) - hi - math.Log(expSum))
		r.Pos = append(r.Pos, p)
	}
	return r
}
