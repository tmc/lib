//go:build linux

package kernelagent

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	"github.com/tmc/lib/nvidia/x/nn/ref"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func TestNativeScaledFP8GEMVTuning(t *testing.T) {
	if os.Getenv("KERNELAGENT_FP8_GEMV_NATIVE") != "1" {
		t.Skip("set KERNELAGENT_FP8_GEMV_NATIVE=1 under the GPU lease")
	}
	if !nativeLease() {
		t.Fatal("registered FP8 projection requires the inherited GPU lease")
	}
	checkNativeGraphErr(t, driver.Load(""))
	checkNativeGraphErr(t, cuda.Init())
	dev, err := cuda.NewDevice(0)
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, dev.Close()) })
	free, total, err := graphProjectionMem(dev)
	checkNativeGraphErr(t, err)
	if free < 256<<20 {
		t.Fatalf("ordinary CUDA free %d below required 256 MiB", free)
	}
	t.Logf("ordinary_cuda_free=%d total=%d", free, total)

	const width, vocab = 5120, 1024
	binding, err := PrepareScaledFP8GEMV(dev, vocab, width)
	if binding != nil {
		t.Cleanup(func() { checkNativeGraphErr(t, binding.Close()) })
	}
	checkNativeGraphErr(t, err)
	incumbent, candidate := binding.Variants()
	t.Logf("registered=%s baseline=%s candidate=%s", fp8GEMVSpec, incumbent.Module, candidate.Module)
	stream, err := dev.NewStream()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, stream.Close()) })

	inputs := [][]float32{
		graphProjectionValues(width, 29),
		graphProjectionValues(width, 57),
		graphProjectionValues(width, 91),
	}
	fp8 := make([]byte, width*vocab)
	codes := [8]byte{0x38, 0xb8, 0x40, 0xc0, 0x01, 0x81, 0x20, 0xa0}
	var rng uint32 = 36
	for i := range fp8 {
		rng ^= rng << 13
		rng ^= rng >> 17
		rng ^= rng << 5
		fp8[i] = codes[rng%uint32(len(codes))]
	}
	scales := make([]float32, vocab)
	for i := range scales {
		scales[i] = 1 / float32(uint32(64)<<uint(i%3))
	}
	weightsHash := sha256.New()
	weightsHash.Write(fp8)
	checkNativeGraphErr(t, binary.Write(weightsHash, binary.LittleEndian, scales))
	weightsRoot := fmt.Sprintf("sha256:%x", weightsHash.Sum(nil))
	wh := sha256.New()
	checkNativeGraphErr(t, binary.Write(wh, binary.LittleEndian, inputs[0]))
	fmt.Fprintf(wh, "%s/%d/%d", weightsRoot, width, vocab)
	workload := fmt.Sprintf("sha256:%x", wh.Sum(nil))
	seq := logprob.Sequence{ID: "scaled-fp8-gemv-held-out", TokenIDs: []int32{1, 11, 17, 53}, PromptLen: 1}
	reference := make([][]float32, len(inputs))
	for i, input := range inputs {
		reference[i] = ref.ScaledFP8GEMVFloat64(input, fp8, scales, width, vocab)
	}

	x := allocGraphProjection[float32](t, dev, width)
	w := allocGraphProjection[byte](t, dev, len(fp8))
	s := allocGraphProjection[float32](t, dev, vocab)
	y := allocGraphProjection[float32](t, dev, vocab)
	dormantX := allocGraphProjection[float32](t, dev, width)
	dormantY := allocGraphProjection[float32](t, dev, vocab)
	checkNativeGraphErr(t, w.CopyFromHost(fp8))
	checkNativeGraphErr(t, s.CopyFromHost(scales))
	badExtent := FP8GEMVBuffers{Input: x.Slice(0, width-1), Weights: w, Scales: s, Output: y}
	if r, err := binding.Bind(stream, badExtent); err == nil || r != nil {
		t.Fatal("registered FP8 owner bound mismatched input width")
	}
	other, err := cuda.NewDevice(0)
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, other.Close()) })
	ox := allocGraphProjection[float32](t, other, width)
	ow := allocGraphProjection[byte](t, other, len(fp8))
	otherScales := allocGraphProjection[float32](t, other, vocab)
	oy := allocGraphProjection[float32](t, other, vocab)
	for _, buffers := range []FP8GEMVBuffers{
		{Input: ox, Weights: w, Scales: s, Output: y},
		{Input: x, Weights: ow, Scales: s, Output: y},
		{Input: x, Weights: w, Scales: otherScales, Output: y},
		{Input: x, Weights: w, Scales: s, Output: oy},
	} {
		if r, err := binding.Bind(stream, buffers); err == nil || r != nil {
			t.Fatal("registered FP8 owner bound another device's buffer")
		}
	}
	resident, err := binding.Bind(stream, FP8GEMVBuffers{Input: x, Weights: w, Scales: s, Output: y})
	if resident != nil {
		t.Cleanup(func() { checkNativeGraphErr(t, resident.Close()) })
	}
	checkNativeGraphErr(t, err)
	if err := x.Close(); !errors.Is(err, cuda.ErrInUse) {
		t.Fatalf("bound graph did not retain input allocation: %v", err)
	}
	if err := binding.Close(); err == nil {
		t.Fatal("module owner closed with a resident graph")
	}
	var dormantCapture, residentCapture error
	captured, err := graph.Capture(stream, func() {
		dormantCapture = binding.LaunchDormant(candidate, stream, FP8GEMVBuffers{Input: dormantX, Weights: w, Scales: s, Output: dormantY})
		residentCapture = resident.Launch()
	})
	if captured != nil {
		t.Cleanup(func() { checkNativeGraphErr(t, captured.Close()) })
	}
	checkNativeGraphErr(t, err)
	if !errors.Is(dormantCapture, errFP8GEMVCapture) || !errors.Is(residentCapture, errFP8GEMVCapture) {
		t.Fatalf("capture admission dormant=%v resident=%v", dormantCapture, residentCapture)
	}
	capturedNodes, err := captured.Nodes()
	checkNativeGraphErr(t, err)
	if len(capturedNodes) != 0 || binding.dormant.Load() != 0 {
		t.Fatalf("capture rejection retained nodes or dormant work: %d/%d", len(capturedNodes), binding.dormant.Load())
	}
	t.Log("capture rejected dormant and resident enqueues without adding a node")
	rogueGraph, err := graph.New(dev)
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, rogueGraph.Close()) })
	sameSize := cuda.RawKernel(candidate.Function).Grid(vocab, 1, 1).Block(128, 1, 1).On(stream)
	rogueNode, err := rogueGraph.AddLauncher(sameSize, []any{x, w, s, y, int32(width), int32(vocab)})
	checkNativeGraphErr(t, err)
	rogueExec, err := rogueGraph.Instantiate()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, rogueExec.Close()) })
	notBound := &FP8GEMVGraph{owner: binding, stream: stream, graph: rogueGraph, exec: rogueExec, node: rogueNode, current: incumbent}
	if _, err := notBound.Tune(context.Background(), GraphTrial{Family: incumbent.Symbol}, func(context.Context, func() error) (*logprob.Record, error) {
		t.Error("unrelated same-ABI node reached graph verification")
		return nil, nil
	}); err == nil || notBound.registered() {
		t.Fatal("unrelated same-ABI node was admitted")
	}
	start, err := dev.NewEvent()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, start.Close()) })
	stop, err := dev.NewEvent()
	checkNativeGraphErr(t, err)
	t.Cleanup(func() { checkNativeGraphErr(t, stop.Close()) })
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()

	arms := map[string]FP8GEMVVariant{incumbent.Module: incumbent, candidate.Module: candidate}
	measure := func(ctx context.Context, module string) (r timing.Receipt, err error) {
		if err := ctx.Err(); err != nil {
			return r, err
		}
		defer func() { err = errors.Join(err, stream.Synchronize(context.Background())) }()
		if err := start.Record(stream); err != nil {
			return r, err
		}
		if err := binding.LaunchDormant(arms[module], stream, FP8GEMVBuffers{Input: dormantX, Weights: w, Scales: s, Output: dormantY}); err != nil {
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
		r.TimingKind, r.Complete = timing.TimingCUDAEvent, true
		r.Provenance = map[string]string{"executable_identity": module, "workload_key": workload}
		err = r.RecordTiming(timing.TimingCUDAEvent, d)
		return r, err
	}

	dormantReadback := make([]float32, vocab)
	for i, input := range inputs {
		checkNativeGraphErr(t, dormantX.CopyFromHost(input))
		for _, arm := range []FP8GEMVVariant{incumbent, candidate} {
			_, err := measure(ctx, arm.Module)
			checkNativeGraphErr(t, err)
			checkNativeGraphErr(t, dormantY.CopyToHost(dormantReadback))
			if !slices.Equal(dormantReadback, reference[i]) {
				t.Fatalf("%s changed the full dormant projection at request %d", arm.Symbol, i)
			}
		}
	}
	checkNativeGraphErr(t, dormantX.CopyFromHost(inputs[0]))
	initial, err := measure(ctx, incumbent.Module)
	checkNativeGraphErr(t, err)
	duration, err := initial.DurationFor(timing.TimingCUDAEvent)
	checkNativeGraphErr(t, err)
	quarantined := false
	observe := func(ctx context.Context, launch func() error, expected FP8GEMVVariant) (*logprob.Record, error) {
		if quarantined {
			return nil, errors.New("scaled FP8 graph quarantined")
		}
		logits, records, err := observeFP8GEMV(ctx, launch, stream, inputs, x, y)
		if err != nil {
			return nil, err
		}
		for i, r := range records {
			if !r.Complete || r.GraphNodeID == 0 || r.Name != expected.Symbol || !slices.Equal(logits[i], reference[i]) {
				return nil, fmt.Errorf("expected graph node %s and all reference logits, observed %s node=%d",
					expected.Symbol, r.Name, r.GraphNodeID)
			}
		}
		out := graphProjectionRecord(seq, weightsRoot, "", logits)
		out.Kernels = logprob.Kernels{"decode": {{Name: records[0].Name, ModuleSHA256: expected.Module}}}
		return out, nil
	}
	_, err = observe(ctx, resident.Launch, incumbent)
	checkNativeGraphErr(t, err)
	trial := GraphTrial{
		Family: incumbent.Symbol, Workload: workload,
		Profile: limiter.Input{Kernel: incumbent.Symbol, Metrics: map[string]float64{"gpu__time_duration.sum": float64(duration.Nanoseconds())}},
		Rounds:  8, MinGain: 0.05, Timeout: 45 * time.Second,
		Reference: graphProjectionRecord(seq, weightsRoot, "", reference),
		Gate:      logprob.Gate{N: len(inputs), Threshold: 1e-12}, Measure: measure,
		Quarantine: func(err error) {
			quarantined = true
			t.Errorf("scaled FP8 graph quarantined: %v", err)
		},
	}
	decision, err := resident.Tune(ctx, trial, func(ctx context.Context, launch func() error) (*logprob.Record, error) {
		return observe(ctx, launch, candidate)
	})
	t.Logf("registered FP8 full-logits PASS both dormant arms; incumbent=%v candidate=%v retained=%t restored=%t logprob=%+v error=%v",
		decision.Incumbent, decision.Candidate, decision.Retained, decision.RolledBack, decision.Logprob, err)
	if err != nil && !decision.RolledBack && decision.Incumbent > 0 &&
		float64(decision.Candidate) > float64(decision.Incumbent)*(1-trial.MinGain) {
		_, err := observe(ctx, resident.Launch, incumbent)
		checkNativeGraphErr(t, err)
		t.Log("performance veto left the incumbent graph unchanged")
		return
	}
	checkNativeGraphErr(t, err)
	if !decision.Retained || !decision.Logprob.Pass {
		t.Fatal("registered FP8 variant was not retained after passing the canary")
	}
	_, err = observe(ctx, resident.Launch, candidate)
	checkNativeGraphErr(t, err)
}

func observeFP8GEMV(ctx context.Context, launch func() error, stream *cuda.Stream, inputs [][]float32, x, y cuda.Slice[float32]) (logits [][]float32, records []cuptix.ActivityRecord, err error) {
	session, err := cuptix.StartActivity(cuptix.ActivityConfig{
		Kinds: []cupti.ActivityKind{cupti.ActivityKindConcurrentKernel}, BufferBytes: 1 << 20, MaxBuffers: 4, MaxRecords: 32,
	})
	if session != nil {
		defer func() { err = errors.Join(err, session.Close()) }()
	}
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, stream.Synchronize(context.Background())) }()
	for _, input := range inputs {
		if err := x.CopyFromHost(input); err != nil {
			return nil, nil, err
		}
		if err := launch(); err != nil {
			return nil, nil, err
		}
		if err := stream.Synchronize(ctx); err != nil {
			return nil, nil, err
		}
		out := make([]float32, y.Len())
		if err := y.CopyToHost(out); err != nil {
			return nil, nil, err
		}
		logits = append(logits, out)
	}
	if err := session.Close(); err != nil {
		return nil, nil, err
	}
	r := session.Result()
	if !r.Closed || r.FirstError != nil || r.PendingBuffers != 0 || r.RefusedBuffers != 0 ||
		r.IncompleteRecords != 0 || r.DiscardedRecords != 0 || r.DroppedRecords != 0 || r.CallbackErrors != 0 ||
		len(r.Records) != len(inputs) {
		return nil, nil, fmt.Errorf("unqualified FP8 projection activity: %+v", r)
	}
	return logits, r.Records, nil
}
