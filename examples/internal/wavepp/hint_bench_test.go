// SPDX-License-Identifier: Apache-2.0

package wavepp_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/wavepp"
	"github.com/tmc/lib/nvidia/x/nn/kv"
)

type hintLatencySummary struct {
	N      int
	P50NS  float64
	P99NS  float64
	MeanNS float64
	MaxNS  float64
}

func summarizeLatency(ns []int64) hintLatencySummary {
	if len(ns) == 0 {
		return hintLatencySummary{}
	}
	cp := slices.Clone(ns)
	slices.Sort(cp)
	var sum float64
	for _, v := range cp {
		sum += float64(v)
	}
	p50 := float64(cp[(len(cp)-1)*50/100])
	p99 := float64(cp[(len(cp)-1)*99/100])
	return hintLatencySummary{
		N:      len(cp),
		P50NS:  p50,
		P99NS:  p99,
		MeanNS: sum / float64(len(cp)),
		MaxNS:  float64(cp[len(cp)-1]),
	}
}

func bootstrapMedianCI95(ratios []float64, seed uint64) (med, lo, hi float64) {
	if len(ratios) == 0 {
		return math.NaN(), math.NaN(), math.NaN()
	}
	cp := slices.Clone(ratios)
	slices.Sort(cp)
	med = cp[len(cp)/2]

	const resamples = 2000
	rng := rand.New(rand.NewPCG(seed, 0x9e3779b9))
	buf := make([]float64, len(ratios))
	meds := make([]float64, resamples)
	for r := range resamples {
		for i := range buf {
			buf[i] = ratios[rng.IntN(len(ratios))]
		}
		slices.Sort(buf)
		meds[r] = buf[len(buf)/2]
	}
	slices.Sort(meds)
	lo = meds[int(0.025*float64(resamples))]
	hi = meds[int(0.975*float64(resamples))]
	return med, lo, hi
}

type hintBenchFixture struct {
	blockSize      int
	numStages      int
	totalBlocks    int
	stageDepths    []int // cached prefix depth per stage
	prompts        [][]int32
	promptHashes   [][]wavepp.HintKey
	churnTokens    [][]int32
	churnHashes    [][]wavepp.HintKey
	radixMu        sync.Mutex
	trees          []*kv.RadixTree
	hintIndices    []*wavepp.ShardedHintIndex
	expectedMinEnd int
}

// newHintBenchFixture builds a deterministic P-stage fixture matching WavePP
// §4.3 (L477-480): cache-rich stages retain up to totalBlocks while one
// bottleneck stage retains bottleneckBlocks, plus churn prompts that writers
// periodically insert/evict under the respective locks.
func newHintBenchFixture(promptTokens, blockSize, numStages, bottleneckBlocks, numShards int) *hintBenchFixture {
	totalBlocks := wavepp.MaxReuseBlocks(promptTokens, blockSize)
	if bottleneckBlocks > totalBlocks {
		bottleneckBlocks = totalBlocks
	}
	stageDepths := make([]int, numStages)
	for s := range numStages {
		if s == numStages-1 {
			stageDepths[s] = bottleneckBlocks
		} else {
			stageDepths[s] = totalBlocks
		}
	}

	// Build 8 distinct shared-prefix families so concurrent readers don't all hit
	// the exact same shard and tree node while still exercising deep prefix walks.
	const families = 8
	prompts := make([][]int32, families)
	promptHashes := make([][]wavepp.HintKey, families)
	for f := range families {
		toks := make([]int32, promptTokens)
		// Unique root token per family, then deep shared structure.
		toks[0] = int32(100000 + f)
		for i := 1; i < promptTokens; i++ {
			toks[i] = int32((f+1)*7 + i)
		}
		prompts[f] = toks
		promptHashes[f] = wavepp.ChainPrefixHashes(toks, blockSize, 0, 0)
	}

	// Churn prompts inserted/evicted by background writer goroutines.
	const churnCount = 16
	churnTokens := make([][]int32, churnCount)
	churnHashes := make([][]wavepp.HintKey, churnCount)
	for c := range churnCount {
		toks := make([]int32, 64*blockSize)
		toks[0] = int32(900000 + c)
		for i := 1; i < len(toks); i++ {
			toks[i] = int32(500000 + c*1000 + i)
		}
		churnTokens[c] = toks
		churnHashes[c] = wavepp.ChainAllBlockHashes(toks, blockSize, 0, 0)
	}

	trees := make([]*kv.RadixTree, numStages)
	hints := make([]*wavepp.ShardedHintIndex, numStages)
	for s := range numStages {
		depth := stageDepths[s]
		// One RadixTree per stage (per-rank tree under global mutex in naive §4.3).
		trees[s] = kv.NewRadixTree(families*(depth+4)+churnCount*8+64, blockSize)
		hints[s] = wavepp.NewShardedHintIndex(numShards)
		nextLID := 1
		for f := range families {
			lids := make([]int, depth)
			for i := range depth {
				lids[i] = nextLID
				nextLID++
			}
			_, _, err := trees[s].Insert(prompts[f][:depth*blockSize], lids)
			if err != nil {
				panic(err)
			}
			// Keep the 8 benchmark families pinned in the tree so background
			// churn Evict(1) reclaims only unpinned churn leaves, matching the
			// sharded hint churn writer which adds/removes only churn hashes.
			if _, _, node := trees[s].Acquire(prompts[f][:depth*blockSize]); node == nil {
				panic("failed to pin benchmark prefix in RadixTree")
			}
			for i := range depth {
				hints[s].Add(wavepp.HintWindowAttention, promptHashes[f][i])
			}
		}
	}

	return &hintBenchFixture{
		blockSize:      blockSize,
		numStages:      numStages,
		totalBlocks:    totalBlocks,
		stageDepths:    stageDepths,
		prompts:        prompts,
		promptHashes:   promptHashes,
		churnTokens:    churnTokens,
		churnHashes:    churnHashes,
		trees:          trees,
		hintIndices:    hints,
		expectedMinEnd: bottleneckBlocks,
	}
}

// runRadixMutexRound measures concurrent c-goroutine lookup latencies against
// per-stage RadixTrees guarded by a single global mutex (naive WavePP §4.3
// baseline) with concurrent writer insert/evict churn.
func (f *hintBenchFixture) runRadixMutexRound(concurrency, opsPerWorker int) (probe, e2e hintLatencySummary, exactMatches, totalOps int) {
	nTotal := concurrency * opsPerWorker
	probeNS := make([]int64, nTotal)
	var exact atomic.Int64
	stopWriter := make(chan struct{})
	var writerWG sync.WaitGroup
	writerWG.Go(func() {
		nextLID := 10_000_000
		for iter := 0; ; iter++ {
			select {
			case <-stopWriter:
				return
			default:
			}
			c := iter % len(f.churnTokens)
			toks := f.churnTokens[c]
			nBlk := len(toks) / f.blockSize
			lids := make([]int, nBlk)
			for i := range nBlk {
				lids[i] = nextLID
				nextLID++
			}
			f.radixMu.Lock()
			_, _, _ = f.trees[0].Insert(toks, lids)
			f.trees[0].Evict(1)
			f.radixMu.Unlock()
			runtime.Gosched()
		}
	})

	start := make(chan struct{})
	var wg sync.WaitGroup
	for g := range concurrency {
		wg.Go(func() {
			<-start
			base := g * opsPerWorker
			for i := range opsPerWorker {
				fam := (g + i) % len(f.prompts)
				toks := f.prompts[fam]
				query := toks[:len(toks)-1]
				t0 := time.Now()
				f.radixMu.Lock()
				minEp := f.totalBlocks
				for s := range f.numStages {
					if minEp == 0 {
						break
					}
					q := query
					if limit := minEp * f.blockSize; limit < len(q) {
						q = q[:limit]
					}
					matched, _, _ := f.trees[s].MatchPrefix(q)
					ep := matched / f.blockSize
					if ep < minEp {
						minEp = ep
					}
				}
				f.radixMu.Unlock()
				probeNS[base+i] = time.Since(t0).Nanoseconds()
				if minEp == f.expectedMinEnd {
					exact.Add(1)
				}
			}
		})
	}
	close(start)
	wg.Wait()
	close(stopWriter)
	writerWG.Wait()

	s := summarizeLatency(probeNS)
	return s, s, int(exact.Load()), nTotal
}

// runShardedHintRound measures concurrent c-goroutine lookup latencies against
// per-stage ShardedHintIndex with O(log N) gallop+bisect and concurrent writer
// churn, reporting BOTH probe-only latency (precomputed hashes) AND end-to-end
// hint discovery latency (including O(N) ChainPrefixHashes outside all locks).
func (f *hintBenchFixture) runShardedHintRound(concurrency, opsPerWorker int) (probe, e2e hintLatencySummary, exactMatches, staleOver, staleUnder, totalOps int) {
	nTotal := concurrency * opsPerWorker
	probeNS := make([]int64, nTotal)
	e2eNS := make([]int64, nTotal)
	var exact, over, under atomic.Int64

	stopWriter := make(chan struct{})
	var writerWG sync.WaitGroup
	writerWG.Go(func() {
		for iter := 0; ; iter++ {
			select {
			case <-stopWriter:
				return
			default:
			}
			c := iter % len(f.churnHashes)
			hs := f.churnHashes[c]
			for _, h := range hs {
				f.hintIndices[0].Add(wavepp.HintWindowAttention, h)
			}
			for _, h := range hs {
				f.hintIndices[0].Remove(wavepp.HintWindowAttention, h)
			}
			runtime.Gosched()
		}
	})

	start := make(chan struct{})
	var wg sync.WaitGroup
	for g := range concurrency {
		wg.Go(func() {
			hashBuf := make([]wavepp.HintKey, f.totalBlocks)
			<-start
			base := g * opsPerWorker
			for i := range opsPerWorker {
				fam := (g + i) % len(f.prompts)
				toks := f.prompts[fam]
				tHash := time.Now()
				hashes := wavepp.ChainPrefixHashesInto(hashBuf, toks, f.blockSize, 0, 0)
				tProbe := time.Now()
				curMin := len(hashes)
				for s := range f.numStages {
					if curMin == 0 {
						break
					}
					ep, _ := f.hintIndices[s].ProbeAttention(hashes[:curMin])
					if ep < curMin {
						curMin = ep
					}
				}
				now := time.Now()
				probeNS[base+i] = now.Sub(tProbe).Nanoseconds()
				e2eNS[base+i] = now.Sub(tHash).Nanoseconds()
				switch {
				case curMin == f.expectedMinEnd:
					exact.Add(1)
				case curMin > f.expectedMinEnd:
					over.Add(1)
				default:
					under.Add(1)
				}
			}
		})
	}
	close(start)
	wg.Wait()
	close(stopWriter)
	writerWG.Wait()

	return summarizeLatency(probeNS), summarizeLatency(e2eNS), int(exact.Load()), int(over.Load()), int(under.Load()), nTotal
}

// TestHintPairedStatsSmoke verifies the paired-timing harness, bootstrap CI,
// and staleness counters quickly on every `go test ./...` run.
func TestHintPairedStatsSmoke(t *testing.T) {
	fx := newHintBenchFixture(2048, 16, 4, 64, 16)
	pBase, _, exBase, nBase := fx.runRadixMutexRound(4, 4)
	pCand, eCand, exCand, over, under, nCand := fx.runShardedHintRound(4, 4)
	if exBase != nBase || exCand != nCand || over != 0 || under != 0 {
		t.Fatalf("endpoint mismatch: base=%d/%d cand=%d/%d over=%d under=%d", exBase, nBase, exCand, nCand, over, under)
	}
	if pBase.N != 16 || pCand.N != 16 || eCand.N != 16 {
		t.Fatalf("unexpected sample counts: base=%d candProbe=%d candE2E=%d", pBase.N, pCand.N, eCand.N)
	}
	med, lo, hi := bootstrapMedianCI95([]float64{1.0, 1.0, 1.0, 1.0, 1.0}, 1)
	if med != 1.0 || lo != 1.0 || hi != 1.0 {
		t.Fatalf("constant bootstrap CI = (%v, [%v, %v]), want (1, [1, 1])", med, lo, hi)
	}
}

// TestHintIndexPairedBench executes the Goal-1-rigor paired CPU microbenchmark
// for WavePP §4.3 Claim C2 / M1 across prompt lengths {32K, 128K, 200K} at
// concurrency c=64 with paired AB/BA randomized rounds, bootstrap 95% CIs, and
// A/A null controls for both arms.
//
// Opt-in via WAVEPP_BENCH_HINT=1 so default `go test ./...` stays fast.
func TestHintIndexPairedBench(t *testing.T) {
	if os.Getenv("WAVEPP_BENCH_HINT") != "1" {
		t.Skip("set WAVEPP_BENCH_HINT=1 to run paired CPU hint-index benchmark")
	}

	t.Logf("PROVENANCE: goos=%s goarch=%s cpus=%d gomaxprocs=%d go=%s",
		runtime.GOOS, runtime.GOARCH, runtime.NumCPU(), runtime.GOMAXPROCS(0), runtime.Version())

	const (
		blockSize        = 16
		numStages        = 4
		bottleneckBlocks = 2048 // 32K tokens on bottleneck stage (WavePP §4.3 L477-480)
		numShards        = 64
		concurrency      = 64
		opsPerWorker     = 8 // 512 probes per round at c=64
		rounds           = 11
	)

	// 1. A/A null controls on 200K tokens at c=64 (MUST NOT pass speedup >= 1.15x).
	t.Run("AA_NullControl_200K_C64", func(t *testing.T) {
		fx := newHintBenchFixture(200_000, blockSize, numStages, bottleneckBlocks, numShards)
		rng := rand.New(rand.NewPCG(20261120, 1))
		radixRatios := make([]float64, rounds)
		hintRatios := make([]float64, rounds)
		for r := range rounds {
			if rng.IntN(2) == 0 {
				a, _, _, _ := fx.runRadixMutexRound(concurrency, opsPerWorker)
				b, _, _, _ := fx.runRadixMutexRound(concurrency, opsPerWorker)
				radixRatios[r] = a.P50NS / b.P50NS
			} else {
				b, _, _, _ := fx.runRadixMutexRound(concurrency, opsPerWorker)
				a, _, _, _ := fx.runRadixMutexRound(concurrency, opsPerWorker)
				radixRatios[r] = a.P50NS / b.P50NS
			}
			if rng.IntN(2) == 0 {
				a, _, _, _, _, _ := fx.runShardedHintRound(concurrency, opsPerWorker)
				b, _, _, _, _, _ := fx.runShardedHintRound(concurrency, opsPerWorker)
				hintRatios[r] = a.P50NS / b.P50NS
			} else {
				b, _, _, _, _, _ := fx.runShardedHintRound(concurrency, opsPerWorker)
				a, _, _, _, _, _ := fx.runShardedHintRound(concurrency, opsPerWorker)
				hintRatios[r] = a.P50NS / b.P50NS
			}
		}
		rMed, rLo, rHi := bootstrapMedianCI95(radixRatios, 101)
		hMed, hLo, hHi := bootstrapMedianCI95(hintRatios, 102)
		t.Logf("AA radix-mutex  (R=%d, N=%d/round): median=%.3fx ci95=[%.3fx, %.3fx]", rounds, concurrency*opsPerWorker, rMed, rLo, rHi)
		t.Logf("AA sharded-hint (R=%d, N=%d/round): median=%.3fx ci95=[%.3fx, %.3fx]", rounds, concurrency*opsPerWorker, hMed, hLo, hHi)
		if rLo >= 1.15 {
			t.Fatalf("AA radix-mutex falsely cleared 1.15x: ci95=[%.3fx, %.3fx]", rLo, rHi)
		}
		if hLo >= 1.15 {
			t.Fatalf("AA sharded-hint falsely cleared 1.15x: ci95=[%.3fx, %.3fx]", hLo, hHi)
		}
	})

	// 2. Paired AB/BA sweeps across prompt lengths {32K, 128K, 200K} at c=64.
	for _, promptTokens := range []int{32_768, 131_072, 200_000} {
		t.Run(fmt.Sprintf("Paired_%dtok_C64", promptTokens), func(t *testing.T) {
			fx := newHintBenchFixture(promptTokens, blockSize, numStages, bottleneckBlocks, numShards)
			rng := rand.New(rand.NewPCG(20261120, uint64(promptTokens)))

			probeP50Ratios := make([]float64, rounds)
			probeP99Ratios := make([]float64, rounds)
			e2eP50Ratios := make([]float64, rounds)
			e2eP99Ratios := make([]float64, rounds)
			var baseP50s, baseP99s, probeP50s, probeP99s, e2eP50s, e2eP99s []float64
			var sumExact, sumOver, sumUnder, sumOps int

			for r := range rounds {
				var baseProbe hintLatencySummary
				var candProbe, candE2E hintLatencySummary
				var exB, nB, exC, ov, un, nC int
				if rng.IntN(2) == 0 {
					baseProbe, _, exB, nB = fx.runRadixMutexRound(concurrency, opsPerWorker)
					candProbe, candE2E, exC, ov, un, nC = fx.runShardedHintRound(concurrency, opsPerWorker)
				} else {
					candProbe, candE2E, exC, ov, un, nC = fx.runShardedHintRound(concurrency, opsPerWorker)
					baseProbe, _, exB, nB = fx.runRadixMutexRound(concurrency, opsPerWorker)
				}
				if exB != nB {
					t.Fatalf("round %d baseline exact=%d/%d", r, exB, nB)
				}
				sumExact += exC
				sumOver += ov
				sumUnder += un
				sumOps += nC

				baseP50s = append(baseP50s, baseProbe.P50NS)
				baseP99s = append(baseP99s, baseProbe.P99NS)
				probeP50s = append(probeP50s, candProbe.P50NS)
				probeP99s = append(probeP99s, candProbe.P99NS)
				e2eP50s = append(e2eP50s, candE2E.P50NS)
				e2eP99s = append(e2eP99s, candE2E.P99NS)

				probeP50Ratios[r] = baseProbe.P50NS / candProbe.P50NS
				probeP99Ratios[r] = baseProbe.P99NS / candProbe.P99NS
				e2eP50Ratios[r] = baseProbe.P50NS / candE2E.P50NS
				e2eP99Ratios[r] = baseProbe.P99NS / candE2E.P99NS
			}

			slices.Sort(baseP50s)
			slices.Sort(baseP99s)
			slices.Sort(probeP50s)
			slices.Sort(probeP99s)
			slices.Sort(e2eP50s)
			slices.Sort(e2eP99s)
			mid := rounds / 2

			p50Med, p50Lo, p50Hi := bootstrapMedianCI95(probeP50Ratios, 201)
			p99Med, p99Lo, p99Hi := bootstrapMedianCI95(probeP99Ratios, 202)
			e50Med, e50Lo, e50Hi := bootstrapMedianCI95(e2eP50Ratios, 203)
			e99Med, e99Lo, e99Hi := bootstrapMedianCI95(e2eP99Ratios, 204)

			t.Logf("tokens=%d blocks=%d bottleneck=%d c=%d R=%d N=%d/round:",
				promptTokens, fx.totalBlocks, bottleneckBlocks, concurrency, rounds, concurrency*opsPerWorker)
			t.Logf("  radix-mutex   p50=%.1f us  p99=%.1f us", baseP50s[mid]/1e3, baseP99s[mid]/1e3)
			t.Logf("  hint-probe    p50=%.1f us  p99=%.1f us  speedup_p50=%.2fx [%.2fx, %.2fx]  speedup_p99=%.2fx [%.2fx, %.2fx]",
				probeP50s[mid]/1e3, probeP99s[mid]/1e3, p50Med, p50Lo, p50Hi, p99Med, p99Lo, p99Hi)
			t.Logf("  hint-e2e(+O(N) hash) p50=%.1f us  p99=%.1f us  speedup_p50=%.2fx [%.2fx, %.2fx]  speedup_p99=%.2fx [%.2fx, %.2fx]",
				e2eP50s[mid]/1e3, e2eP99s[mid]/1e3, e50Med, e50Lo, e50Hi, e99Med, e99Lo, e99Hi)
			t.Logf("  accuracy: exact=%d/%d stale_over=%d stale_under=%d", sumExact, sumOps, sumOver, sumUnder)

			if p50Lo < 1.15 {
				t.Fatalf("probe-only p50 speedup CI lower bound %.2fx < 1.15x", p50Lo)
			}
		})
	}
}

func BenchmarkHintIndexProbe200K(b *testing.B) {
	fx := newHintBenchFixture(200_000, 16, 4, 2048, 64)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			hashes := fx.promptHashes[i%len(fx.promptHashes)]
			curMin := len(hashes)
			for s := range fx.numStages {
				ep, _ := fx.hintIndices[s].ProbeAttention(hashes[:curMin])
				if ep < curMin {
					curMin = ep
				}
			}
			if curMin != fx.expectedMinEnd {
				b.Fatalf("got %d, want %d", curMin, fx.expectedMinEnd)
			}
			i++
		}
	})
}

func BenchmarkRadixMutexProbe200K(b *testing.B) {
	fx := newHintBenchFixture(200_000, 16, 4, 2048, 64)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			toks := fx.prompts[i%len(fx.prompts)]
			query := toks[:len(toks)-1]
			fx.radixMu.Lock()
			minEp := fx.totalBlocks
			for s := range fx.numStages {
				if minEp == 0 {
					break
				}
				q := query
				if limit := minEp * fx.blockSize; limit < len(q) {
					q = q[:limit]
				}
				matched, _, _ := fx.trees[s].MatchPrefix(q)
				ep := matched / fx.blockSize
				if ep < minEp {
					minEp = ep
				}
			}
			fx.radixMu.Unlock()
			if minEp != fx.expectedMinEnd {
				b.Fatalf("got %d, want %d", minEp, fx.expectedMinEnd)
			}
			i++
		}
	})
}
