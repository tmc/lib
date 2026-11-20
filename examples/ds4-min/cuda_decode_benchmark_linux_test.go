//go:build linux

package main

import (
	"context"
	"fmt"
	"os"
	"slices"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

type decodePhaseEvt struct {
	name     string
	position int
	layer    int
	event    *cuda.Event
}

type stepMetrics struct {
	hostTime               float64
	streamTime             float64
	attnOutPhase           float64
	expertFFNPhase         float64
	attentionPhase         float64
	ffnPostPhase           float64
	compressionPhase       float64
	ffnPrePhase            float64
	sharedFFNPhase         float64
	sumPhases              float64
	interKernelGap         float64
	indexerQBMatvecPhase   float64
	indexerProjMatvecPhase float64
	indexerQueryPhase      float64
	indexerScorePhase      float64
	indexerSelectPhase     float64
}

func calcStats(vals []float64) (med, minVal, maxVal float64) {
	if len(vals) == 0 {
		return 0, 0, 0
	}
	s := append([]float64(nil), vals...)
	sort.Float64s(s)
	minVal, maxVal = s[0], s[len(s)-1]
	if len(s)%2 == 1 {
		med = s[len(s)/2]
	} else {
		med = (s[len(s)/2-1] + s[len(s)/2]) / 2.0
	}
	return med, minVal, maxVal
}

func TestCUDADecodeBenchmark(t *testing.T) {
	gate := os.Getenv("DS4_CUDA_DECODE_BENCH_GATE")
	if gate == "" {
		t.Skip("DS4_CUDA_DECODE_BENCH_GATE is not set")
	}
	if gate != "1" || os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("DS4_CUDA_DECODE_BENCH_GATE=1 and a GPU lock are required")
	}
	modelPath := os.Getenv("DS4_MODEL")
	if modelPath == "" {
		modelPath = defaultCUDAModelPath()
	}
	if _, err := os.Stat(modelPath); err != nil {
		t.Fatalf("model not accessible: %v", err)
	}

	r, err := newCUDARuntime(modelPath, 1024)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()

	// Arm A runs the scalar expert kernels, which read the raw expert tensors.
	// When the resident set replaces them with aligned artifacts they have no
	// device address and arm A cannot run; without it there is no A/B.
	if tensors := cudaRawExpertsReleased(r); len(tensors) > 0 {
		t.Skipf("arm A (scalar experts) needs raw expert weights, released for %d tensors (first %s); the A/B needs a runtime that keeps them", len(tensors), tensors[0])
	}

	stream := r.device.DefaultStream()

	// Initial warmup on a few steps
	for i := 0; i < 4; i++ {
		_ = r.Eval(100+i, i)
	}
	_ = r.Reset()

	const (
		numTrials    = 10
		tokensPerRun = 16
	)

	// Fixed sequence of tokens to evaluate
	tokens := make([]int, tokensPerRun)
	for i := range tokens {
		tokens[i] = 1000 + i*13
	}

	runArm := func(disableSIMD bool) ([]stepMetrics, error) {
		r.disableBlockDiagAttnOut = false
		r.disableSIMDExperts = disableSIMD
		if err := r.Reset(); err != nil {
			return nil, err
		}

		metrics := make([]stepMetrics, tokensPerRun)

		for pos := 0; pos < tokensPerRun; pos++ {
			var events []decodePhaseEvt

			r.phaseMark = func(name string, position, layer int) error {
				ev, err := r.device.NewEvent()
				if err != nil {
					return err
				}
				if err := ev.Record(stream); err != nil {
					ev.Close()
					return err
				}
				events = append(events, decodePhaseEvt{name: name, position: position, layer: layer, event: ev})
				return nil
			}

			startEvt, err := r.device.NewEvent()
			if err != nil {
				return nil, err
			}
			endEvt, err := r.device.NewEvent()
			if err != nil {
				return nil, err
			}

			if err := startEvt.Record(stream); err != nil {
				return nil, err
			}
			hostStart := time.Now()
			if err := r.Eval(tokens[pos], pos); err != nil {
				return nil, fmt.Errorf("eval pos %d: %w", pos, err)
			}
			hostElapsed := time.Since(hostStart)
			if err := endEvt.Record(stream); err != nil {
				return nil, err
			}

			r.phaseMark = nil

			if err := endEvt.Synchronize(context.Background()); err != nil {
				return nil, err
			}

			streamElapsed, err := endEvt.ElapsedSince(startEvt)
			if err != nil {
				return nil, err
			}

			phaseTotals := make(map[string]time.Duration)
			for i := 0; i+1 < len(events); i++ {
				d, err := events[i+1].event.ElapsedSince(events[i].event)
				if err != nil {
					return nil, err
				}
				phaseTotals[events[i].name] += d
			}

			startEvt.Close()
			endEvt.Close()
			for _, e := range events {
				e.event.Close()
			}

			var sumPhases time.Duration
			for _, d := range phaseTotals {
				sumPhases += d
			}
			gap := streamElapsed - sumPhases

			metrics[pos] = stepMetrics{
				hostTime:               float64(hostElapsed.Microseconds()) / 1000.0,
				streamTime:             float64(streamElapsed.Microseconds()) / 1000.0,
				attnOutPhase:           float64(phaseTotals["attention-output"].Microseconds()) / 1000.0,
				expertFFNPhase:         float64(phaseTotals["expert-ffn"].Microseconds()) / 1000.0,
				attentionPhase:         float64(phaseTotals["attention"].Microseconds()) / 1000.0,
				ffnPostPhase:           float64(phaseTotals["ffn-post"].Microseconds()) / 1000.0,
				compressionPhase:       float64(phaseTotals["compression"].Microseconds()) / 1000.0,
				ffnPrePhase:            float64(phaseTotals["ffn-pre"].Microseconds()) / 1000.0,
				sharedFFNPhase:         float64(phaseTotals["shared-ffn"].Microseconds()) / 1000.0,
				sumPhases:              float64(sumPhases.Microseconds()) / 1000.0,
				interKernelGap:         float64(gap.Microseconds()) / 1000.0,
				indexerQBMatvecPhase:   float64(phaseTotals["indexer-qb-matvec"].Microseconds()) / 1000.0,
				indexerProjMatvecPhase: float64(phaseTotals["indexer-proj-matvec"].Microseconds()) / 1000.0,
				indexerQueryPhase:      float64(phaseTotals["indexer-query"].Microseconds()) / 1000.0,
				indexerScorePhase:      float64(phaseTotals["indexer-score"].Microseconds()) / 1000.0,
				indexerSelectPhase:     float64(phaseTotals["indexer-select"].Microseconds()) / 1000.0,
			}
		}
		return metrics, nil
	}

	var allArmA, allArmB []stepMetrics

	// Run 10 interleaved trials alternating order to eliminate thermal bias
	for trial := 0; trial < numTrials; trial++ {
		if trial%2 == 0 {
			mA, err := runArm(true) // Arm A: Scalar reference
			if err != nil {
				t.Fatal(err)
			}
			mB, err := runArm(false) // Arm B: SIMD __dp4a
			if err != nil {
				t.Fatal(err)
			}
			allArmA = append(allArmA, mA...)
			allArmB = append(allArmB, mB...)
		} else {
			mB, err := runArm(false) // Arm B: SIMD __dp4a
			if err != nil {
				t.Fatal(err)
			}
			mA, err := runArm(true) // Arm A: Scalar reference
			if err != nil {
				t.Fatal(err)
			}
			allArmA = append(allArmA, mA...)
			allArmB = append(allArmB, mB...)
		}
	}

	extract := func(steps []stepMetrics, get func(s stepMetrics) float64) []float64 {
		out := make([]float64, len(steps))
		for i, s := range steps {
			out[i] = get(s)
		}
		return out
	}

	printRow := func(label string, field func(s stepMetrics) float64) {
		valsA := extract(allArmA, field)
		valsB := extract(allArmB, field)
		medA, minA, maxA := calcStats(valsA)
		medB, minB, maxB := calcStats(valsB)
		pairedDeltas := make([]float64, len(valsA))
		for i := range pairedDeltas {
			pairedDeltas[i] = valsB[i] - valsA[i]
		}
		medDelta, minDelta, maxDelta := calcStats(pairedDeltas)
		pct := 0.0
		if medA > 0 {
			pct = (medDelta / medA) * 100.0
		}
		favorsB := 0
		for _, d := range pairedDeltas {
			if d < 0 {
				favorsB++
			}
		}
		fmt.Printf("%-18s | %6.2f [%6.2f, %6.2f] | %6.2f [%6.2f, %6.2f] | %+6.2f [%+6.2f, %+6.2f] (%+5.1f%%) [B wins: %3d/%d]\n",
			label, medA, minA, maxA, medB, minB, maxB, medDelta, minDelta, maxDelta, pct, favorsB, len(pairedDeltas))
	}

	fmt.Printf("\n=== STEP 2 INTERLEAVED A/B BENCHMARK (N=%d matched steps per arm, positions 0..%d) ===\n",
		len(allArmA), tokensPerRun-1)
	fmt.Printf("%-18s | %-24s | %-24s | %-45s\n", "Metric", "Arm A (Pre-Staged)", "Arm B (Table Staged)", "Paired Delta (B - A) [min, max] (Sign Test)")
	fmt.Println("-------------------+--------------------------+--------------------------+---------------------------------------------------")

	printRow("Full Step (Stream)", func(s stepMetrics) float64 { return s.streamTime })
	printRow("Full Step (Host)", func(s stepMetrics) float64 { return s.hostTime })
	printRow("Sum of Phases", func(s stepMetrics) float64 { return s.sumPhases })
	printRow("Inter-kernel Gap", func(s stepMetrics) float64 { return s.interKernelGap })
	fmt.Println("-------------------+--------------------------+--------------------------+----------------------------------")
	printRow("expert-ffn", func(s stepMetrics) float64 { return s.expertFFNPhase })
	printRow("attention-output", func(s stepMetrics) float64 { return s.attnOutPhase })
	printRow("attention", func(s stepMetrics) float64 { return s.attentionPhase })
	printRow("ffn-post", func(s stepMetrics) float64 { return s.ffnPostPhase })
	printRow("compression", func(s stepMetrics) float64 { return s.compressionPhase })
	printRow("indexer-qb-matvec", func(s stepMetrics) float64 { return s.indexerQBMatvecPhase })
	printRow("indexer-proj-matvec", func(s stepMetrics) float64 { return s.indexerProjMatvecPhase })
	printRow("indexer-query", func(s stepMetrics) float64 { return s.indexerQueryPhase })
	printRow("indexer-score", func(s stepMetrics) float64 { return s.indexerScorePhase })
	printRow("indexer-select", func(s stepMetrics) float64 { return s.indexerSelectPhase })
	printRow("ffn-pre", func(s stepMetrics) float64 { return s.ffnPrePhase })
	printRow("shared-ffn", func(s stepMetrics) float64 { return s.sharedFFNPhase })
	fmt.Println("==========================================================================================================")
}

// cudaRawExpertsReleased lists the expert tensors of r with no device address.
func cudaRawExpertsReleased(r *cudaRuntime) []string {
	var names []string
	for i := range r.model.layers {
		l := &r.model.layers[i]
		for _, t := range []cudaModelTensor{l.expertGate, l.expertUp, l.expertDown} {
			if t.device == 0 {
				names = append(names, t.name)
			}
		}
	}
	return names
}

func TestCUDARawExpertsReleased(t *testing.T) {
	model := new(cudaModel)
	for i := range model.layers {
		l := &model.layers[i]
		for _, p := range []*cudaModelTensor{&l.expertGate, &l.expertUp, &l.expertDown} {
			p.name = "expert"
			p.device = 0x1000
		}
	}
	r := &cudaRuntime{model: model}
	if got := cudaRawExpertsReleased(r); len(got) != 0 {
		t.Fatalf("all experts addressable: released = %q, want none", got)
	}

	model.layers[0].expertGate = cudaModelTensor{name: "blk.0.ffn_gate_exps.weight"}
	model.layers[42].expertDown = cudaModelTensor{name: "blk.42.ffn_down_exps.weight"}
	want := []string{"blk.0.ffn_gate_exps.weight", "blk.42.ffn_down_exps.weight"}
	if got := cudaRawExpertsReleased(r); !slices.Equal(got, want) {
		t.Fatalf("released = %q, want %q", got, want)
	}
}
