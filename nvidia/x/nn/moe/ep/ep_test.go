// SPDX-License-Identifier: Apache-2.0

package ep

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"net"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/moe"
)

func makeTestExperts(numLogical, hidden, inter int) map[int]ExpertWeights {
	experts := make(map[int]ExpertWeights, numLogical)
	for id := 0; id < numLogical; id++ {
		n := hidden * inter
		wGate := make([]float32, n)
		wUp := make([]float32, n)
		wDown := make([]float32, n)
		for i := 0; i < n; i++ {
			phase := float64((id+1)*31 + i*7)
			wGate[i] = float32(0.18*math.Sin(phase*0.13) + 0.04*float64(id+1))
			wUp[i] = float32(0.16*math.Cos(phase*0.17) - 0.03*float64(id%4))
			wDown[i] = float32(0.15*math.Sin(phase*0.19+1.1) + 0.02*float64((id%3)-1))
		}
		experts[id] = ExpertWeights{
			LogicalID: id,
			HiddenDim: hidden,
			InterDim:  inter,
			WGate:     wGate,
			WUp:       wUp,
			WDown:     wDown,
		}
	}
	return experts
}

func makeTestTokens(count, hidden, seed int) [][]float32 {
	out := make([][]float32, count)
	for t := 0; t < count; t++ {
		row := make([]float32, hidden)
		for d := 0; d < hidden; d++ {
			row[d] = float32(0.5*math.Sin(float64((seed+1)*19+t*13+d*5)*0.21) + 0.25)
		}
		out[t] = row
	}
	return out
}

func makeTestLogits(count, numExperts, seed int) [][]float32 {
	out := make([][]float32, count)
	for t := 0; t < count; t++ {
		row := make([]float32, numExperts)
		for e := 0; e < numExperts; e++ {
			row[e] = float32(1.5*math.Cos(float64((seed+1)*23+t*11+e*7)*0.37) + 0.1*float64((t+e)%numExperts))
		}
		out[t] = row
	}
	return out
}

func shardsForRank(placement []int32, experts map[int]ExpertWeights, rank, worldSize int) []ExpertWeights {
	slotsPerRank := len(placement) / worldSize
	shards := make([]ExpertWeights, slotsPerRank)
	base := rank * slotsPerRank
	for s := 0; s < slotsPerRank; s++ {
		shards[s] = experts[int(placement[base+s])].Clone()
	}
	return shards
}

func runWorkersStep(
	ctx context.Context,
	workers []*RankWorker,
	tokens [][][]float32,
	logits [][][]float32,
) ([][][]float32, []StepStats, []error) {
	w := len(workers)
	outs := make([][][]float32, w)
	stats := make([]StepStats, w)
	errs := make([]error, w)
	var wg sync.WaitGroup
	for r := 0; r < w; r++ {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			outs[r], stats[r], errs[r] = workers[r].ForwardStep(ctx, tokens[r], logits[r])
		}(r)
	}
	wg.Wait()
	return outs, stats, errs
}

func flattenRows(perRank [][][]float32) [][]float32 {
	var all [][]float32
	for _, rows := range perRank {
		all = append(all, rows...)
	}
	return all
}

func maxAbsDiffRows(got, want [][]float32) (float64, int) {
	var maxDiff float64
	compared := 0
	for t := range want {
		for d := range want[t] {
			diff := math.Abs(float64(got[t][d] - want[t][d]))
			if diff > maxDiff {
				maxDiff = diff
			}
			compared++
		}
	}
	return maxDiff, compared
}

func assertParity(t *testing.T, got, want [][]float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("output rows = %d, want %d", len(got), len(want))
	}
	maxDiff, compared := maxAbsDiffRows(got, want)
	if compared == 0 {
		t.Fatalf("compared 0 elements")
	}
	if maxDiff > tol {
		t.Fatalf("max abs diff = %g > tol %g across %d elements", maxDiff, tol, compared)
	}
	// Ensure outputs are non-trivial (not all zeros).
	var maxAbs float64
	for tIdx := range want {
		for _, v := range want[tIdx] {
			if a := math.Abs(float64(v)); a > maxAbs {
				maxAbs = a
			}
		}
	}
	if maxAbs < 1e-4 {
		t.Fatalf("oracle outputs unexpectedly near zero (maxAbs=%g)", maxAbs)
	}
}

func TestFourRankLoopbackParity(t *testing.T) {
	const (
		worldSize  = 4
		numExperts = 8
		topK       = 2
		hiddenDim  = 16
		interDim   = 12
		tokPerRank = 6
	)

	experts := makeTestExperts(numExperts, hiddenDim, interDim)
	placement, err := InitialPlacement(numExperts, numExperts)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}
	bias := []float32{0.15, -0.1, 0.05, 0.2, -0.15, 0.1, -0.05, 0.0}

	tokens := make([][][]float32, worldSize)
	logits := make([][][]float32, worldSize)
	for r := 0; r < worldSize; r++ {
		tokens[r] = makeTestTokens(tokPerRank, hiddenDim, r)
		logits[r] = makeTestLogits(tokPerRank, numExperts, r)
	}
	oracle, err := MonolithicForward(flattenRows(tokens), flattenRows(logits), topK, experts, bias)
	if err != nil {
		t.Fatalf("MonolithicForward: %v", err)
	}

	for _, dedup := range []bool{true, false} {
		name := "dedup_off"
		if dedup {
			name = "dedup_on"
		}
		t.Run(name, func(t *testing.T) {
			ex, err := NewLoopbackExchange(worldSize)
			if err != nil {
				t.Fatalf("NewLoopbackExchange: %v", err)
			}
			defer ex.Close()

			cfg := Config{
				WorldSize:         worldSize,
				NumLogicalExperts: numExperts,
				TopK:              topK,
				HiddenDim:         hiddenDim,
				Overflow:          OverflowError,
				DedupByRank:       dedup,
			}
			workers := make([]*RankWorker, worldSize)
			for r := 0; r < worldSize; r++ {
				w, err := NewRankWorker(cfg, r, ex, placement, shardsForRank(placement, experts, r, worldSize))
				if err != nil {
					t.Fatalf("NewRankWorker(%d): %v", r, err)
				}
				if w.LocalShardCount() != numExperts/worldSize {
					t.Fatalf("rank %d LocalShardCount = %d, want %d", r, w.LocalShardCount(), numExperts/worldSize)
				}
				if err := w.SetBiases(bias); err != nil {
					t.Fatalf("SetBiases(%d): %v", r, err)
				}
				workers[r] = w
			}

			outs, stats, errs := runWorkersStep(context.Background(), workers, tokens, logits)
			for r, e := range errs {
				if e != nil {
					t.Fatalf("rank %d ForwardStep: %v", r, e)
				}
			}
			assertParity(t, flattenRows(outs), oracle, 1e-5)

			totalExecuted := 0
			for _, n := range stats[0].PerRankTokens {
				totalExecuted += n
			}
			wantExecuted := worldSize * tokPerRank * topK
			if totalExecuted != wantExecuted {
				t.Fatalf("total executed routes = %d, want %d", totalExecuted, wantExecuted)
			}
		})
	}

	t.Run("zero_tokens_on_one_rank", func(t *testing.T) {
		ex, err := NewLoopbackExchange(worldSize)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer ex.Close()

		cfg := DefaultConfig(worldSize, numExperts, topK, hiddenDim)
		workers := make([]*RankWorker, worldSize)
		for r := 0; r < worldSize; r++ {
			w, err := NewRankWorker(cfg, r, ex, placement, shardsForRank(placement, experts, r, worldSize))
			if err != nil {
				t.Fatalf("NewRankWorker(%d): %v", r, err)
			}
			workers[r] = w
		}
		tokEmpty := [][][]float32{tokens[0], tokens[1], tokens[2], nil}
		logEmpty := [][][]float32{logits[0], logits[1], logits[2], nil}
		want, err := MonolithicForward(flattenRows(tokEmpty), flattenRows(logEmpty), topK, experts, nil)
		if err != nil {
			t.Fatalf("MonolithicForward: %v", err)
		}
		outs, _, errs := runWorkersStep(context.Background(), workers, tokEmpty, logEmpty)
		for r, e := range errs {
			if e != nil {
				t.Fatalf("rank %d ForwardStep: %v", r, e)
			}
		}
		if len(outs[3]) != 0 {
			t.Fatalf("rank 3 got %d outputs, want 0", len(outs[3]))
		}
		assertParity(t, flattenRows(outs), want, 1e-5)
	})
}

func TestRankDedupWireEfficiency(t *testing.T) {
	const (
		worldSize  = 2
		numExperts = 4
		topK       = 2
		hiddenDim  = 32
		interDim   = 16
		tokPerRank = 8
	)

	experts := makeTestExperts(numExperts, hiddenDim, interDim)
	placement, err := InitialPlacement(numExperts, numExperts)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}

	// Rank 0 tokens pick experts {2, 3} (both on rank 1);
	// Rank 1 tokens pick experts {0, 1} (both on rank 0).
	tokens := [][][]float32{
		makeTestTokens(tokPerRank, hiddenDim, 10),
		makeTestTokens(tokPerRank, hiddenDim, 20),
	}
	logits := make([][][]float32, worldSize)
	logits[0] = make([][]float32, tokPerRank)
	logits[1] = make([][]float32, tokPerRank)
	for i := 0; i < tokPerRank; i++ {
		logits[0][i] = []float32{-1.0, -0.5, 4.0 + 0.05*float32(i), 3.5}
		logits[1][i] = []float32{4.2, 3.7 + 0.05*float32(i), -0.5, -1.0}
	}

	oracle, err := MonolithicForward(flattenRows(tokens), flattenRows(logits), topK, experts, nil)
	if err != nil {
		t.Fatalf("MonolithicForward: %v", err)
	}

	runMode := func(dedup bool) ([][]float32, []StepStats) {
		ex, err := NewLoopbackExchange(worldSize)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer ex.Close()

		cfg := DefaultConfig(worldSize, numExperts, topK, hiddenDim)
		cfg.DedupByRank = dedup
		workers := make([]*RankWorker, worldSize)
		for r := 0; r < worldSize; r++ {
			w, err := NewRankWorker(cfg, r, ex, placement, shardsForRank(placement, experts, r, worldSize))
			if err != nil {
				t.Fatalf("NewRankWorker(%d): %v", r, err)
			}
			workers[r] = w
		}
		outs, stats, errs := runWorkersStep(context.Background(), workers, tokens, logits)
		for r, e := range errs {
			if e != nil {
				t.Fatalf("dedup=%v rank %d ForwardStep: %v", dedup, r, e)
			}
		}
		return flattenRows(outs), stats
	}

	outDedup, statsDedup := runMode(true)
	outNaive, statsNaive := runMode(false)

	assertParity(t, outDedup, oracle, 1e-5)
	assertParity(t, outNaive, oracle, 1e-5)
	assertParity(t, outDedup, outNaive, 1e-5)

	for r := 0; r < worldSize; r++ {
		if statsNaive[r].WireBytesSent != statsNaive[r].NaiveWireBytes {
			t.Fatalf("rank %d naive mode: WireBytesSent=%d != NaiveWireBytes=%d", r, statsNaive[r].WireBytesSent, statsNaive[r].NaiveWireBytes)
		}
		if statsNaive[r].DedupSavingsRatio != 0 {
			t.Fatalf("rank %d naive mode: DedupSavingsRatio=%g, want 0", r, statsNaive[r].DedupSavingsRatio)
		}
		if statsDedup[r].WireBytesSent >= statsDedup[r].NaiveWireBytes {
			t.Fatalf("rank %d dedup mode: WireBytesSent=%d not strictly less than NaiveWireBytes=%d", r, statsDedup[r].WireBytesSent, statsDedup[r].NaiveWireBytes)
		}
		if statsDedup[r].WireBytesSent >= statsNaive[r].WireBytesSent {
			t.Fatalf("rank %d dedup WireBytesSent=%d not strictly less than naive WireBytesSent=%d", r, statsDedup[r].WireBytesSent, statsNaive[r].WireBytesSent)
		}
		if statsDedup[r].DedupSavingsRatio < 0.40 {
			t.Fatalf("rank %d DedupSavingsRatio = %.3f, want >= 0.40 for 2-experts-per-remote-rank", r, statsDedup[r].DedupSavingsRatio)
		}
	}
}

func TestNegativeControlsParityBite(t *testing.T) {
	const (
		worldSize  = 2
		numExperts = 4
		topK       = 2
		hiddenDim  = 12
		interDim   = 8
	)

	experts := makeTestExperts(numExperts, hiddenDim, interDim)
	placement, err := InitialPlacement(numExperts, numExperts)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}
	tokens := [][][]float32{
		makeTestTokens(4, hiddenDim, 1),
		makeTestTokens(4, hiddenDim, 2),
	}
	logits := [][][]float32{
		makeTestLogits(4, numExperts, 1),
		makeTestLogits(4, numExperts, 2),
	}
	// Force at least one token on rank 0 to route to remote expert 2 (rank 1).
	logits[0][0] = []float32{0.0, 0.0, 5.0, 4.0}
	oracle, err := MonolithicForward(flattenRows(tokens), flattenRows(logits), topK, experts, nil)
	if err != nil {
		t.Fatalf("MonolithicForward: %v", err)
	}

	t.Run("corrupt_remote_expert_weight", func(t *testing.T) {
		ex, err := NewLoopbackExchange(worldSize)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer ex.Close()

		corrupted := make(map[int]ExpertWeights, numExperts)
		for k, v := range experts {
			corrupted[k] = v.Clone()
		}
		// Corrupt one weight element on remote expert 2 (owned by rank 1).
		e2 := corrupted[2]
		e2.WDown[0] += 3.5
		corrupted[2] = e2

		cfg := DefaultConfig(worldSize, numExperts, topK, hiddenDim)
		w0, err := NewRankWorker(cfg, 0, ex, placement, shardsForRank(placement, experts, 0, worldSize))
		if err != nil {
			t.Fatalf("NewRankWorker(0): %v", err)
		}
		w1, err := NewRankWorker(cfg, 1, ex, placement, shardsForRank(placement, corrupted, 1, worldSize))
		if err != nil {
			t.Fatalf("NewRankWorker(1): %v", err)
		}

		outs, _, errs := runWorkersStep(context.Background(), []*RankWorker{w0, w1}, tokens, logits)
		for r, e := range errs {
			if e != nil {
				t.Fatalf("rank %d ForwardStep: %v", r, e)
			}
		}
		diff, _ := maxAbsDiffRows(flattenRows(outs), oracle)
		if diff <= 1e-2 {
			t.Fatalf("corrupted remote expert weight went undetected: maxAbsDiff=%g, want > 1e-2", diff)
		}
	})

	t.Run("swapped_rank_placement_diverges", func(t *testing.T) {
		ex, err := NewLoopbackExchange(worldSize)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer ex.Close()

		// Swap rank 0 and rank 1 expert weights while keeping the original placement
		// labels, simulating swapped rank IDs during execution.
		swappedShards0 := shardsForRank(placement, experts, 1, worldSize)
		swappedShards1 := shardsForRank(placement, experts, 0, worldSize)
		for i := range swappedShards0 {
			swappedShards0[i].LogicalID = int(placement[i])
			swappedShards1[i].LogicalID = int(placement[2+i])
		}

		cfg := DefaultConfig(worldSize, numExperts, topK, hiddenDim)
		w0, err := NewRankWorker(cfg, 0, ex, placement, swappedShards0)
		if err != nil {
			t.Fatalf("NewRankWorker(0): %v", err)
		}
		w1, err := NewRankWorker(cfg, 1, ex, placement, swappedShards1)
		if err != nil {
			t.Fatalf("NewRankWorker(1): %v", err)
		}

		outs, _, errs := runWorkersStep(context.Background(), []*RankWorker{w0, w1}, tokens, logits)
		for r, e := range errs {
			if e != nil {
				t.Fatalf("rank %d ForwardStep: %v", r, e)
			}
		}
		diff, _ := maxAbsDiffRows(flattenRows(outs), oracle)
		if diff <= 1e-2 {
			t.Fatalf("swapped rank shards went undetected: maxAbsDiff=%g, want > 1e-2", diff)
		}
	})
}

func TestCapacityFactorOverflowPolicies(t *testing.T) {
	const (
		worldSize  = 2
		numExperts = 4
		topK       = 2
		hiddenDim  = 8
		interDim   = 6
		tokPerRank = 8
	)

	experts := makeTestExperts(numExperts, hiddenDim, interDim)
	placement, err := InitialPlacement(numExperts, numExperts)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}

	// All 8 tokens per rank pick experts 0 and 1 (both on rank 0).
	// With CapacityFactor=1.0 and 4 physical slots, slotCap = ceil(1.0 * 8 * 2 / 4) = 4.
	// Each of experts 0 and 1 receives 8 demands per rank -> 4 excess each = 8 excess per rank.
	tokens := [][][]float32{
		makeTestTokens(tokPerRank, hiddenDim, 3),
		makeTestTokens(tokPerRank, hiddenDim, 4),
	}
	logits := make([][][]float32, worldSize)
	for r := 0; r < worldSize; r++ {
		logits[r] = make([][]float32, tokPerRank)
		for i := 0; i < tokPerRank; i++ {
			logits[r][i] = []float32{5.0, 4.5, 1.0, 0.5}
		}
	}

	makeWorkers := func(t *testing.T, policy OverflowPolicy) (*LoopbackExchange, []*RankWorker) {
		t.Helper()
		ex, err := NewLoopbackExchange(worldSize)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		cfg := DefaultConfig(worldSize, numExperts, topK, hiddenDim)
		cfg.CapacityFactor = 1.0
		cfg.Overflow = policy
		workers := make([]*RankWorker, worldSize)
		for r := 0; r < worldSize; r++ {
			w, err := NewRankWorker(cfg, r, ex, placement, shardsForRank(placement, experts, r, worldSize))
			if err != nil {
				t.Fatalf("NewRankWorker(%d): %v", r, err)
			}
			workers[r] = w
		}
		return ex, workers
	}

	t.Run("OverflowError", func(t *testing.T) {
		ex, workers := makeWorkers(t, OverflowError)
		defer ex.Close()
		_, _, errs := runWorkersStep(context.Background(), workers, tokens, logits)
		for r, e := range errs {
			if !errors.Is(e, ErrCapacityExceeded) {
				t.Fatalf("rank %d err = %v, want ErrCapacityExceeded", r, e)
			}
		}
	})

	t.Run("OverflowDrop", func(t *testing.T) {
		ex, workers := makeWorkers(t, OverflowDrop)
		defer ex.Close()
		_, stats, errs := runWorkersStep(context.Background(), workers, tokens, logits)
		for r, e := range errs {
			if e != nil {
				t.Fatalf("rank %d ForwardStep: %v", r, e)
			}
			if stats[r].DroppedRoutes != 8 {
				t.Fatalf("rank %d DroppedRoutes = %d, want 8", r, stats[r].DroppedRoutes)
			}
			if stats[r].ReroutedRoutes != 0 {
				t.Fatalf("rank %d ReroutedRoutes = %d, want 0", r, stats[r].ReroutedRoutes)
			}
		}
		// Rank 0 executes 2 ranks * 2 experts * cap 4 = 16 routes; rank 1 executes 0.
		if stats[0].PerRankTokens[0] != 16 || stats[0].PerRankTokens[1] != 0 {
			t.Fatalf("PerRankTokens = %v, want [16 0]", stats[0].PerRankTokens)
		}
	})

	t.Run("OverflowReroute", func(t *testing.T) {
		ex, workers := makeWorkers(t, OverflowReroute)
		defer ex.Close()
		outs, stats, errs := runWorkersStep(context.Background(), workers, tokens, logits)
		for r, e := range errs {
			if e != nil {
				t.Fatalf("rank %d ForwardStep: %v", r, e)
			}
			if stats[r].DroppedRoutes != 0 {
				t.Fatalf("rank %d DroppedRoutes = %d, want 0", r, stats[r].DroppedRoutes)
			}
			if stats[r].ReroutedRoutes != 8 {
				t.Fatalf("rank %d ReroutedRoutes = %d, want 8", r, stats[r].ReroutedRoutes)
			}
			if len(outs[r]) != tokPerRank {
				t.Fatalf("rank %d output len = %d, want %d", r, len(outs[r]), tokPerRank)
			}
		}
		// Half the routes stay on rank 0 (16), and the 16 overflowed routes shift to rank 1 (16).
		if stats[0].PerRankTokens[0] != 16 || stats[0].PerRankTokens[1] != 16 {
			t.Fatalf("PerRankTokens = %v, want [16 16]", stats[0].PerRankTokens)
		}
	})
}

func waitForGoroutines(t *testing.T, baseline int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		runtime.GC()
		if runtime.NumGoroutine() <= baseline+1 {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("goroutine leak: got %d, baseline %d", runtime.NumGoroutine(), baseline)
}

func TestLoopbackCancelAndCloseNoLeak(t *testing.T) {
	baseline := runtime.NumGoroutine()

	t.Run("cancel_peer_mid_alltoall", func(t *testing.T) {
		ex, err := NewLoopbackExchange(2)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer ex.Close()

		ctx0, cancel0 := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel0()
		ctx1, cancel1 := context.WithCancel(context.Background())

		errCh0 := make(chan error, 1)
		go func() {
			_, err := ex.AllToAll(ctx0, 0, [][]byte{[]byte("a"), []byte("b")})
			errCh0 <- err
		}()
		time.Sleep(20 * time.Millisecond)
		cancel1()
		_, err1 := ex.AllToAll(ctx1, 1, [][]byte{[]byte("c"), []byte("d")})
		if err1 == nil {
			t.Fatalf("rank 1 expected cancellation error, got nil")
		}
		select {
		case err0 := <-errCh0:
			if err0 == nil {
				t.Fatalf("rank 0 expected abort error, got nil")
			}
		case <-time.After(time.Second):
			t.Fatalf("rank 0 hung after rank 1 canceled")
		}
	})

	t.Run("cancel_peer_mid_p2p", func(t *testing.T) {
		ex, err := NewLoopbackExchange(2)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer ex.Close()

		ctx0, cancel0 := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel0()
		ctx1, cancel1 := context.WithCancel(context.Background())

		errCh0 := make(chan error, 1)
		go func() {
			_, err := ex.P2PExchange(ctx0, 0, 1, []byte("weights"))
			errCh0 <- err
		}()
		time.Sleep(20 * time.Millisecond)
		cancel1()
		_, err1 := ex.P2PExchange(ctx1, 1, 0, nil)
		if err1 == nil {
			t.Fatalf("rank 1 expected cancellation error, got nil")
		}
		select {
		case err0 := <-errCh0:
			if err0 == nil {
				t.Fatalf("rank 0 expected abort error, got nil")
			}
		case <-time.After(time.Second):
			t.Fatalf("rank 0 hung in P2PExchange after rank 1 canceled")
		}
	})

	t.Run("close_wakes_blocked_rank", func(t *testing.T) {
		ex, err := NewLoopbackExchange(2)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		errCh := make(chan error, 1)
		go func() {
			_, err := ex.AllToAll(context.Background(), 0, [][]byte{[]byte("a"), []byte("b")})
			errCh <- err
		}()
		time.Sleep(20 * time.Millisecond)
		if err := ex.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
		select {
		case err := <-errCh:
			if !errors.Is(err, ErrExchangeClosed) {
				t.Fatalf("blocked rank err = %v, want ErrExchangeClosed", err)
			}
		case <-time.After(time.Second):
			t.Fatalf("blocked rank did not wake on Close")
		}
	})

	waitForGoroutines(t, baseline)
}

func startBitFlipTCPProxy(t *testing.T, targetAddr string, flipByteOffset int) (string, func()) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("proxy listen: %v", err)
	}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			in, err := ln.Accept()
			if err != nil {
				return
			}
			wg.Add(1)
			go func(in net.Conn) {
				defer wg.Done()
				defer in.Close()
				out, err := net.DialTimeout("tcp", targetAddr, time.Second)
				if err != nil {
					return
				}
				defer out.Close()

				// Copy ack back from target -> client concurrently.
				backDone := make(chan struct{})
				go func() {
					defer close(backDone)
					_, _ = io.Copy(in, out)
				}()

				buf := make([]byte, 4096)
				total := 0
				for {
					n, rerr := in.Read(buf)
					if n > 0 {
						if flipByteOffset >= total && flipByteOffset < total+n {
							buf[flipByteOffset-total] ^= 0x01
						}
						total += n
						if _, werr := out.Write(buf[:n]); werr != nil {
							break
						}
					}
					if rerr != nil {
						break
					}
				}
				if tc, ok := out.(*net.TCPConn); ok {
					_ = tc.CloseWrite()
				}
				<-backDone
			}(in)
		}
	}()
	return ln.Addr().String(), func() {
		_ = ln.Close()
		wg.Wait()
	}
}

func TestReadWireFrameEOF(t *testing.T) {
	frame := encodeWireFrame(opP2P, 1, 0, 0, []byte("ok"))
	for _, test := range []struct {
		name string
		n    int
		want error
	}{
		{"empty_connection", 0, io.EOF},
		{"partial_header", 1, io.ErrUnexpectedEOF},
		{"missing_payload", wireHeaderSize, io.ErrUnexpectedEOF},
		{"partial_payload", wireHeaderSize + 1, io.ErrUnexpectedEOF},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, _, _, _, _, err := readWireFrame(bytes.NewReader(frame[:test.n]), DefaultMaxFrameBytes)
			if !errors.Is(err, test.want) {
				t.Fatalf("readWireFrame error = %v, want %v", err, test.want)
			}
		})
	}
}

func TestTCPExchangeReverseEOFFirst(t *testing.T) {
	for _, test := range []struct {
		name                  string
		op                    uint8
		ack                   byte
		cancel, closeExchange bool
		want                  error
	}{
		{name: "p2p", op: opP2P, ack: ackTooLarge, want: ErrFrameTooLarge},
		{name: "all_to_all", op: opAllToAll, ack: ackBadCRC, want: ErrChecksumMismatch},
		{name: "no_rejection", op: opP2P, ack: ackOK, want: io.EOF},
		{name: "caller_canceled", op: opP2P, cancel: true, want: context.Canceled},
		{name: "exchange_closed", op: opP2P, closeExchange: true, want: ErrExchangeClosed},
	} {
		t.Run(test.name, func(t *testing.T) {
			peer, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer peer.Close()
			addrs := []string{"127.0.0.1:0", peer.Addr().String()}
			if test.op == opAllToAll {
				// A third, unreachable peer must stop dialing on EOF
				// without interrupting the second peer's rejection.
				addrs = append(addrs, "127.0.0.1:0")
			}
			ex, err := NewTCPExchange(0, addrs)
			if err != nil {
				t.Fatal(err)
			}
			defer ex.Close()
			deadline := time.Now().Add(5 * time.Second)
			ctx, cancel := context.WithDeadline(t.Context(), deadline)
			defer cancel()
			done := make(chan error, 1)
			go func() {
				var err error
				if test.op == opP2P {
					_, err = ex.P2PExchange(ctx, 0, 1, []byte("payload"))
				} else {
					_, err = ex.AllToAll(ctx, 0, [][]byte{nil, []byte("payload"), nil})
				}
				done <- err
			}()

			peer.(*net.TCPListener).SetDeadline(deadline)
			conn, err := peer.Accept()
			if err != nil {
				t.Fatal(err)
			}
			defer conn.Close()
			conn.SetDeadline(deadline)
			if _, _, _, _, _, err := readWireFrame(conn, DefaultMaxFrameBytes); err != nil {
				t.Fatal(err)
			}

			// A peer rejecting our frame can cancel its own send before
			// writing a header. Wait for the receiver to process that EOF
			// before delivering the rejection on the original connection.
			reverse, err := net.DialTimeout("tcp", ex.Addr(), time.Until(deadline))
			if err != nil {
				t.Fatal(err)
			}
			defer reverse.Close()
			reverse.SetDeadline(deadline)
			if err := reverse.(*net.TCPConn).CloseWrite(); err != nil {
				t.Fatal(err)
			}
			if _, err := io.Copy(io.Discard, reverse); err != nil {
				t.Fatal(err)
			}
			switch {
			case test.cancel:
				cancel()
			case test.closeExchange:
				if err := ex.Close(); err != nil {
					t.Fatal(err)
				}
			default:
				if _, err := conn.Write([]byte{test.ack}); err != nil {
					t.Fatal(err)
				}
			}
			err = <-done
			if !errors.Is(err, test.want) || !errors.Is(err, io.EOF) {
				t.Fatalf("exchange error = %v, want %v and reverse EOF", err, test.want)
			}
			if test.want == io.EOF && (errors.Is(err, ErrFrameTooLarge) || errors.Is(err, ErrChecksumMismatch)) {
				t.Fatalf("unexpected rejection after ackOK: %v", err)
			}
		})
	}
}

func TestTCPExchangeCorruptWireByteCRC32C(t *testing.T) {
	baseline := runtime.NumGoroutine()

	t.Run("corrupt_payload_byte_rejected", func(t *testing.T) {
		ln0, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen rank 0: %v", err)
		}
		ln1, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			ln0.Close()
			t.Fatalf("listen rank 1: %v", err)
		}
		addr0 := ln0.Addr().String()
		addr1 := ln1.Addr().String()

		// Proxy flips the first byte of the payload (offset wireHeaderSize).
		proxyTo1, stopProxy := startBitFlipTCPProxy(t, addr1, wireHeaderSize)
		defer stopProxy()

		ex0, err := NewTCPExchangeFromListener(0, ln0, []string{addr0, proxyTo1})
		if err != nil {
			t.Fatalf("NewTCPExchangeFromListener(0): %v", err)
		}
		defer ex0.Close()
		ex1, err := NewTCPExchangeFromListener(1, ln1, []string{addr0, addr1})
		if err != nil {
			t.Fatalf("NewTCPExchangeFromListener(1): %v", err)
		}
		defer ex1.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()

		var err0, err1 error
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			_, err0 = ex0.AllToAll(ctx, 0, [][]byte{[]byte("self0"), []byte("payload-to-corrupt")})
		}()
		go func() {
			defer wg.Done()
			_, err1 = ex1.AllToAll(ctx, 1, [][]byte{[]byte("clean-from-1"), []byte("self1")})
		}()
		wg.Wait()

		if !errors.Is(err1, ErrChecksumMismatch) {
			t.Fatalf("rank 1 err = %v, want ErrChecksumMismatch", err1)
		}
		if !errors.Is(err0, ErrChecksumMismatch) {
			t.Fatalf("rank 0 err = %v, want ErrChecksumMismatch", err0)
		}
	})

	t.Run("frame_too_large_rejected", func(t *testing.T) {
		ln0, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen 0: %v", err)
		}
		ln1, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			ln0.Close()
			t.Fatalf("listen 1: %v", err)
		}
		addrs := []string{ln0.Addr().String(), ln1.Addr().String()}
		ex0, err := NewTCPExchangeFromListener(0, ln0, addrs)
		if err != nil {
			t.Fatalf("NewTCPExchangeFromListener(0): %v", err)
		}
		defer ex0.Close()
		ex1, err := NewTCPExchangeFromListener(1, ln1, addrs)
		if err != nil {
			t.Fatalf("NewTCPExchangeFromListener(1): %v", err)
		}
		defer ex1.Close()

		if err := ex1.SetMaxFrameBytes(16); err != nil {
			t.Fatalf("SetMaxFrameBytes: %v", err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		var err0, err1 error
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			_, err0 = ex0.P2PExchange(ctx, 0, 1, make([]byte, 64))
		}()
		go func() {
			defer wg.Done()
			_, err1 = ex1.P2PExchange(ctx, 1, 0, []byte("ok"))
		}()
		wg.Wait()

		if !errors.Is(err1, ErrFrameTooLarge) {
			t.Fatalf("rank 1 err = %v, want ErrFrameTooLarge", err1)
		}
		if !errors.Is(err0, ErrFrameTooLarge) {
			t.Fatalf("rank 0 err = %v, want ErrFrameTooLarge", err0)
		}
	})

	waitForGoroutines(t, baseline)
}

func TestLoopbackLiveEPLBRebalanceAndStaleShardControl(t *testing.T) {
	const (
		worldSize   = 4
		numLogical  = 6
		numPhysical = 8 // 2 slots per rank
		topK        = 2
		hiddenDim   = 12
		interDim    = 8
		tokPerRank  = 12
	)

	experts := makeTestExperts(numLogical, hiddenDim, interDim)
	// Initial placement: [0, 1, 2, 3, 4, 5, 5, 5].
	// Hot expert 0 resides only on rank 0 initially.
	placement, err := InitialPlacement(numLogical, numPhysical)
	if err != nil {
		t.Fatalf("InitialPlacement: %v", err)
	}

	// Build heavily Zipf-skewed routing logits: every token picks expert 0 and
	// spreads its second choice across experts 1..5.
	tokens := make([][][]float32, worldSize)
	logits := make([][][]float32, worldSize)
	globalCounts := make([]int64, numLogical)
	for r := 0; r < worldSize; r++ {
		tokens[r] = makeTestTokens(tokPerRank, hiddenDim, 100+r)
		logits[r] = make([][]float32, tokPerRank)
		for i := 0; i < tokPerRank; i++ {
			row := []float32{6.0, -1.0, -1.0, -1.0, -1.0, -1.0}
			second := 1 + ((r*tokPerRank + i) % (numLogical - 1))
			row[second] = 3.0
			logits[r][i] = row
			globalCounts[0]++
			globalCounts[second]++
		}
	}

	oracle, err := MonolithicForward(flattenRows(tokens), flattenRows(logits), topK, experts, nil)
	if err != nil {
		t.Fatalf("MonolithicForward: %v", err)
	}

	ex, err := NewLoopbackExchange(worldSize)
	if err != nil {
		t.Fatalf("NewLoopbackExchange: %v", err)
	}
	defer ex.Close()

	cfg := DefaultConfig(worldSize, numLogical, topK, hiddenDim)
	workers := make([]*RankWorker, worldSize)
	for r := 0; r < worldSize; r++ {
		w, err := NewRankWorker(cfg, r, ex, placement, shardsForRank(placement, experts, r, worldSize))
		if err != nil {
			t.Fatalf("NewRankWorker(%d): %v", r, err)
		}
		workers[r] = w
	}

	// Pre-rebalance forward pass.
	preOuts, preStats, preErrs := runWorkersStep(context.Background(), workers, tokens, logits)
	for r, e := range preErrs {
		if e != nil {
			t.Fatalf("pre-rebalance rank %d: %v", r, e)
		}
	}
	assertParity(t, flattenRows(preOuts), oracle, 1e-5)
	preSkew := preStats[0].MaxLoadSkew

	// Snapshot pre-rebalance local shards before shuffling, for the stale-shard mutant control.
	staleShards := make([][]ExpertWeights, worldSize)
	for r := 0; r < worldSize; r++ {
		staleShards[r] = shardsForRank(placement, experts, r, worldSize)
	}

	// Live EPLB rebalance executing Phase 1 (local copies), Phase 2 (P2P waves), Phase 3 (replica fills).
	eplbCfg := moe.EPLBConfig{
		NumRoutedExperts:   numLogical,
		NumPhysicalExperts: numPhysical,
		EPSize:             worldSize,
		Decay:              0.9,
	}
	shuffleStats := make([]ShuffleStats, worldSize)
	shuffleErrs := make([]error, worldSize)
	var wg sync.WaitGroup
	for r := 0; r < worldSize; r++ {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			shuffleStats[r], shuffleErrs[r] = Rebalance(context.Background(), workers[r], globalCounts, eplbCfg)
		}(r)
	}
	wg.Wait()
	totalP2PBytes := 0
	for r, e := range shuffleErrs {
		if e != nil {
			t.Fatalf("Rebalance rank %d: %v", r, e)
		}
		totalP2PBytes += shuffleStats[r].P2PBytesSent
	}
	if totalP2PBytes == 0 {
		t.Fatalf("expected non-zero P2P weight bytes transferred during rebalance")
	}

	// Expert 0 must now be replicated across multiple ranks.
	e0Slots := workers[0].LogicalToPhysical()[0]
	if len(e0Slots) < 2 {
		t.Fatalf("expert 0 replicas after rebalance = %v, want >= 2", e0Slots)
	}

	// Post-rebalance forward pass: skew must strictly drop AND numerical parity must hold.
	postOuts, postStats, postErrs := runWorkersStep(context.Background(), workers, tokens, logits)
	for r, e := range postErrs {
		if e != nil {
			t.Fatalf("post-rebalance rank %d: %v", r, e)
		}
	}
	assertParity(t, flattenRows(postOuts), oracle, 1e-5)
	postSkew := postStats[0].MaxLoadSkew
	if !(postSkew < preSkew) {
		t.Fatalf("post-rebalance MaxLoadSkew %.4f did not strictly drop below pre-rebalance %.4f (pre=%v post=%v)",
			postSkew, preSkew, preStats[0].PerRankTokens, postStats[0].PerRankTokens)
	}

	// Planted stale-shard control: swap routing placement to the new EPLB
	// placement WITHOUT executing Phase 2 P2P weight transfers (leaving stale
	// shards on ranks). The parity check MUST detect a large divergence.
	t.Run("stale_shard_without_p2p_fails_parity", func(t *testing.T) {
		newPlacement := workers[0].PhysicalToLogical()
		exStale, err := NewLoopbackExchange(worldSize)
		if err != nil {
			t.Fatalf("NewLoopbackExchange: %v", err)
		}
		defer exStale.Close()

		mutantWorkers := make([]*RankWorker, worldSize)
		for r := 0; r < worldSize; r++ {
			w, err := NewRankWorker(cfg, r, exStale, placement, staleShards[r])
			if err != nil {
				t.Fatalf("NewRankWorker(%d): %v", r, err)
			}
			// Simulate skipped P2P shuffle: swap routing tables, leave old localShards untouched.
			l2p, err := buildLogicalToPhysical(newPlacement, numLogical)
			if err != nil {
				t.Fatalf("buildLogicalToPhysical: %v", err)
			}
			w.physicalToLogical = append([]int32(nil), newPlacement...)
			w.logicalToPhysical = l2p
			mutantWorkers[r] = w
		}

		staleOuts, _, staleErrs := runWorkersStep(context.Background(), mutantWorkers, tokens, logits)
		for r, e := range staleErrs {
			if e != nil {
				t.Fatalf("stale mutant rank %d: %v", r, e)
			}
		}
		diff, _ := maxAbsDiffRows(flattenRows(staleOuts), oracle)
		if diff <= 1e-2 {
			t.Fatalf("skipped-P2P stale-shard mutant went undetected: maxAbsDiff=%g, want > 1e-2", diff)
		}
	})
}

func TestExpertWeightsBinaryRoundTripAndValidation(t *testing.T) {
	orig := makeTestExperts(2, 8, 6)[1]
	raw, err := orig.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	var decoded ExpertWeights
	if err := decoded.UnmarshalBinary(raw); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if decoded.LogicalID != orig.LogicalID || decoded.HiddenDim != orig.HiddenDim || decoded.InterDim != orig.InterDim {
		t.Fatalf("header mismatch: got %+v want %+v", decoded, orig)
	}
	x := makeTestTokens(1, 8, 5)[0]
	yOrig, err := orig.Eval(x)
	if err != nil {
		t.Fatalf("orig.Eval: %v", err)
	}
	yDec, err := decoded.Eval(x)
	if err != nil {
		t.Fatalf("decoded.Eval: %v", err)
	}
	for i := range yOrig {
		if math.Float32bits(yOrig[i]) != math.Float32bits(yDec[i]) {
			t.Fatalf("eval[%d] bits differ after round-trip: %v vs %v", i, yOrig[i], yDec[i])
		}
	}

	// Negative parser controls: truncated, trailing byte, bad magic, bad version.
	badCases := []struct {
		name string
		data []byte
	}{
		{"too_short", raw[:8]},
		{"truncated_payload", raw[:len(raw)-4]},
		{"trailing_byte", append(append([]byte(nil), raw...), 0xff)},
		{"bad_magic", append([]byte("NOPE"), raw[4:]...)},
		{"bad_version", func() []byte {
			b := append([]byte(nil), raw...)
			b[4] = 99
			return b
		}()},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			var w ExpertWeights
			if err := w.UnmarshalBinary(tc.data); err == nil {
				t.Fatalf("UnmarshalBinary(%s) succeeded, want error", tc.name)
			}
		})
	}
}
