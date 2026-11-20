//go:build !tpu

package main

import (
	"os"
	"testing"
	"time"
)

func TestServePPWavePPBenchGateClosed(t *testing.T) {
	if os.Getenv(ppWavePPBenchEnv) == "1" {
		t.Skip("closed-gate control skipped while native gate is open")
	}
	if os.Getenv(ppWavePPBenchEnv) != "" {
		t.Fatalf("%s=%q, want unset or 1", ppWavePPBenchEnv, os.Getenv(ppWavePPBenchEnv))
	}
}

func TestServePPBenchWorkloadAndIdealBound(t *testing.T) {
	bySession := buildPPBenchWorkload(128000, 128256, ppBenchSessions, ppBenchTurnsPerSession)
	if len(bySession) != ppBenchSessions {
		t.Fatalf("sessions = %d, want %d", len(bySession), ppBenchSessions)
	}
	wantPrompt := []int{768, 832, 896, 960}
	wantIdeal := []int{0, 768, 832, 896}
	wantWarm := []bool{false, true, true, true}
	var totalPrompt, totalIdeal int
	for s, turns := range bySession {
		if len(turns) != ppBenchTurnsPerSession {
			t.Fatalf("session %d turns = %d, want %d", s, len(turns), ppBenchTurnsPerSession)
		}
		for turn, req := range turns {
			if len(req.Prompt) != wantPrompt[turn] {
				t.Fatalf("%s len(Prompt)=%d, want %d", req.Key, len(req.Prompt), wantPrompt[turn])
			}
			if req.IdealCached != wantIdeal[turn] || req.Warm != wantWarm[turn] {
				t.Fatalf("%s IdealCached=%d Warm=%v, want %d %v", req.Key, req.IdealCached, req.Warm, wantIdeal[turn], wantWarm[turn])
			}
			totalPrompt += len(req.Prompt)
			totalIdeal += req.IdealCached
		}
	}
	if totalPrompt != 13824 || totalIdeal != 9984 {
		t.Fatalf("totalPrompt=%d totalIdeal=%d, want 13824 9984", totalPrompt, totalIdeal)
	}
}

func TestServePPBenchPairedStatsAndControls(t *testing.T) {
	makeRound := func(coldTTFT, warmTTFT, tpot time.Duration, decodeToks int, srvHit, srvTot uint64, outSalt int32) ppBenchRoundMetrics {
		obs := make([]ppBenchObservation, 0, 8)
		for i := range 8 {
			warm := i%2 == 1
			ttft := coldTTFT
			ideal := 0
			if warm {
				ttft = warmTTFT
				ideal = 1024
			}
			toks := []int32{int32(10 + i), outSalt}
			obs = append(obs, ppBenchObservation{
				Key:              "k-" + string(rune('a'+i)),
				Warm:             warm,
				PromptTokens:     1152,
				IdealCached:      ideal,
				TTFT:             ttft,
				E2E:              ttft + time.Duration(max(0, decodeToks-1))*tpot,
				TPOT:             tpot,
				MaxITL:           tpot + time.Millisecond,
				CompletionTokens: decodeToks,
				OutputSHA256:     hashTokenIDs(toks),
			})
		}
		return summarizePPBenchRound(obs, 500*time.Millisecond, ppBenchDecodeTokens, srvHit, srvTot)
	}

	// 1. Positive control: 4x warm TTFT win, ~1.00x TPOT, identical outputs, hit rate <= ideal.
	var base, cand []ppBenchRoundMetrics
	for r := range 7 {
		jitter := time.Duration(r%3) * 100 * time.Microsecond
		base = append(base, makeRound(40*time.Millisecond+jitter, 45*time.Millisecond+jitter, 5*time.Millisecond, ppBenchDecodeTokens, 0, 9216, 1))
		cand = append(cand, makeRound(40*time.Millisecond+jitter, 10*time.Millisecond+jitter, 5*time.Millisecond, ppBenchDecodeTokens, 4096, 9216, 1))
	}
	v := ppBenchComparePaired(base, cand, ppBenchMinSpeedup, ppBenchTPOTTol, 1)
	if !v.Pass {
		t.Fatalf("positive control rejected: %+v", v)
	}
	if v.WarmTTFTP50Ratio < 4.0 {
		t.Fatalf("warm TTFT speedup = %.2fx, want >= 4.0x", v.WarmTTFTP50Ratio)
	}

	// 2. A/A null control: must FAIL min-speedup 1.02.
	vAA := ppBenchComparePaired(base, base, ppBenchMinSpeedup, ppBenchTPOTTol, 1)
	if vAA.Pass {
		t.Fatalf("A/A null control falsely passed min-speedup 1.02: %+v", vAA)
	}

	// 3. TPOT regression mutant: fast TTFT bought with 15% slower decode must fail.
	var slowDecode []ppBenchRoundMetrics
	for r := range 7 {
		jitter := time.Duration(r%3) * 100 * time.Microsecond
		slowDecode = append(slowDecode, makeRound(40*time.Millisecond+jitter, 10*time.Millisecond+jitter, 5800*time.Microsecond, ppBenchDecodeTokens, 4096, 9216, 1))
	}
	vTPOT := ppBenchComparePaired(base, slowDecode, ppBenchMinSpeedup, ppBenchTPOTTol, 1)
	if vTPOT.Pass {
		t.Fatalf("TPOT regression mutant survived: %+v", vTPOT)
	}

	// 4. Corrupted output mutant must fail.
	var badOut []ppBenchRoundMetrics
	for range 7 {
		badOut = append(badOut, makeRound(40*time.Millisecond, 10*time.Millisecond, 5*time.Millisecond, ppBenchDecodeTokens, 4096, 9216, 999))
	}
	vOut := ppBenchComparePaired(base, badOut, ppBenchMinSpeedup, ppBenchTPOTTol, 1)
	if vOut.Pass {
		t.Fatalf("corrupted output mutant survived: %+v", vOut)
	}

	// 5. Inflated server hit-rate mutant (> ideal bound) must fail.
	var badHit []ppBenchRoundMetrics
	for range 7 {
		badHit = append(badHit, makeRound(40*time.Millisecond, 10*time.Millisecond, 5*time.Millisecond, ppBenchDecodeTokens, 9000, 9216, 1))
	}
	vHit := ppBenchComparePaired(base, badHit, ppBenchMinSpeedup, ppBenchTPOTTol, 1)
	if vHit.Pass || !vHit.HitRateBoundViolation {
		t.Fatalf("inflated hit-rate mutant survived: %+v", vHit)
	}

	// 6. Truncated decode false-win mutant must fail.
	var trunc []ppBenchRoundMetrics
	for range 7 {
		trunc = append(trunc, makeRound(40*time.Millisecond, 10*time.Millisecond, 5*time.Millisecond, 16, 4096, 9216, 1))
	}
	vTrunc := ppBenchComparePaired(base, trunc, ppBenchMinSpeedup, ppBenchTPOTTol, 1)
	if vTrunc.Pass || !vTrunc.TruncatedViolation {
		t.Fatalf("truncated decode mutant survived: %+v", vTrunc)
	}
}
