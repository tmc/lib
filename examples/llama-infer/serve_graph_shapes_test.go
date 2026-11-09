//go:build !tpu

package main

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func warmTestSnapshot(promptCap int, budget bool) *servesettings.Snapshot {
	s := &servesettings.Snapshot{Prefill: servesettings.Prefill{PromptRowsPerStep: promptCap, ChunkRows: 512, BurstPrefillTokens: 2048}}
	if budget {
		s.Scheduler = servesettings.Scheduler{StepBudgetMS: 14, DecodeBaseMS: 10.75, DecodeRowMS: .035, PromptRowMS: .029}
	}
	return s
}

func TestWarmMixedShapeCoverage(t *testing.T) {
	for _, tiled := range []bool{false, true} {
		for _, cap := range []int{1, 128, 256, 512} {
			for _, budget := range []bool{false, true} {
				t.Run(fmt.Sprintf("tiled=%v/cap=%d/budget=%v", tiled, cap, budget), func(t *testing.T) {
					snap := warmTestSnapshot(cap, budget)
					shapes := settingsWarmShapes(snap, tiled, 64)
					prepared := make(map[serveShape]bool)
					for _, sh := range shapes {
						if sh.outputs > sh.rows || sh.singles > sh.rows || sh.rows > 4096 || sh.outputs > 64 {
							t.Fatalf("unsafe shape %+v", sh)
						}
						prepared[sh] = true
					}
					policy := admissionPolicyFromSnapshot(snap)
					rng := rand.New(rand.NewPCG(1, 2))
					// Generate real per-sequence contiguous prompt chunks. The
					// attention tile count uses the same 16-row grouping as layout;
					// output completion is independent of chunk length.
					for decode := 1; decode <= 64; decode++ {
						limit, _ := policy.promptRows(decode, min(cap, 512-decode))
						for trial := 0; trial < 120; trial++ {
							if limit == 0 || decode == 64 {
								continue
							}
							remaining := 1 + rng.IntN(limit)
							prompt := remaining
							outputs, singles, hasTiles := decode, decode, false
							for seq := decode; seq < 64 && remaining > 0; seq++ {
								chunk := remaining
								if seq < 63 {
									chunk = 1 + rng.IntN(remaining)
								}
								remaining -= chunk
								if rng.IntN(2) == 0 {
									outputs++
								}
								if !tiled {
									singles += chunk
								} else {
									hasTiles = hasTiles || chunk >= 2
									if chunk%16 == 1 {
										singles++
									}
								}
							}
							if remaining != 0 {
								t.Fatal("test generator failed to consume prompt rows")
							}
							sh := serveShapeForCounts(decode+prompt, outputs, singles, hasTiles)
							if !prepared[sh] {
								t.Fatalf("decode=%d prompt=%d outputs=%d singles=%d tiles=%v: unprepared %+v", decode, prompt, outputs, singles, hasTiles, sh)
							}
						}
					}
				})
			}
		}
	}
}

func TestWarmPrefillOnlyShapeCoverage(t *testing.T) {
	s := defaultServeSettingsSnapshot()
	shapes := settingsWarmShapes(s, true, 64)
	set := make(map[serveShape]bool, len(shapes))
	for _, sh := range shapes {
		set[sh] = true
	}
	for _, rows := range []int{17, 300, 511} {
		sh := serveShapeForCounts(rows, 1, 0, true)
		if !set[sh] {
			t.Fatalf("prefill-only rows=%d shape=%+v not warmed", rows, sh)
		}
		shTail := serveShapeForCounts(rows, 1, 1, true)
		if !set[shTail] {
			t.Fatalf("prefill-only with singleton tail rows=%d shape=%+v not warmed", rows, shTail)
		}
	}
}

func TestWarmShapeBudgetAndCount(t *testing.T) {
	for _, tiled := range []bool{false, true} {
		for _, cap := range []int{128, 256, 512} {
			for _, budget := range []bool{false, true} {
				snap := warmTestSnapshot(cap, budget)
				shapes := settingsWarmShapes(snap, tiled, 64)
				if !slices.Equal(shapes, settingsWarmShapes(snap, tiled, 64)) {
					t.Fatal("warm shapes are not deterministic")
				}
				t.Logf("tiled=%v prompt_cap=%d budget14ms=%v burst2048 shapes=%d", tiled, cap, budget, len(shapes))
				baseline := *snap
				baseline.Prefill.BurstPrefillTokens = 512
				t.Logf("tiled=%v prompt_cap=%d budget14ms=%v burst512 shapes=%d", tiled, cap, budget, len(settingsWarmShapes(&baseline, tiled, 64)))
				// The wide opening prefill rows are separate from the mixed
				// budget. A rows=480 graph with tiles and decode singleton rows
				// must exist only when the mixed policy can produce that width.
				wantWide := !budget && cap >= 512
				foundWide := slices.Contains(shapes, serveShapeForCounts(480, 4, 4, true))
				if tiled && foundWide != wantWide {
					t.Fatalf("mixed row budget ignored: cap=%d budget=%v found480=%v", cap, budget, foundWide)
				}
			}
		}
	}
}

func TestWarmShapesCoverMultiplier(t *testing.T) {
	for _, tiled := range []bool{false, true} {
		snap := warmTestSnapshot(512, false)
		snap.Scheduler = servesettings.Scheduler{StepBudgetMult: 1.3, DecodeBaseMS: 10.75, DecodeRowMS: .035, PromptRowMS: .029}
		prepared := make(map[serveShape]bool)
		for _, sh := range settingsWarmShapes(snap, tiled, 64) {
			prepared[sh] = true
		}
		policy := admissionPolicyFromSnapshot(snap)
		for decode := 1; decode < 64; decode++ {
			limit, _ := policy.promptRows(decode, 512-decode)
			for prompt := 1; prompt <= limit; prompt++ {
				singles := decode + prompt
				if tiled {
					singles = decode
					if prompt%16 == 1 {
						singles++
					}
				}
				for _, outputs := range []int{decode, decode + 1} {
					sh := serveShapeForCounts(decode+prompt, outputs, singles, tiled && prompt > 1)
					if !prepared[sh] {
						t.Fatalf("multiplier budget missed decode=%d prompt=%d: %+v", decode, prompt, sh)
					}
				}
			}
		}
	}
}

func TestGraphSettingsChanges(t *testing.T) {
	prev := warmTestSnapshot(512, true)
	for _, tt := range []struct {
		name   string
		change func(*servesettings.Snapshot)
		warm   bool
	}{
		{"same", func(s *servesettings.Snapshot) {}, false},
		{"budget off", func(s *servesettings.Snapshot) { s.Scheduler.StepBudgetMS = 0 }, true},
		{"budget tighter", func(s *servesettings.Snapshot) { s.Scheduler.StepBudgetMS = 12 }, true},
		{"multiplier", func(s *servesettings.Snapshot) { s.Scheduler.StepBudgetMult = 1.3 }, true},
		{"decode intercept", func(s *servesettings.Snapshot) { s.Scheduler.DecodeBaseMS++ }, true},
		{"decode slope", func(s *servesettings.Snapshot) { s.Scheduler.DecodeRowMS++ }, true},
		{"prompt slope", func(s *servesettings.Snapshot) { s.Scheduler.PromptRowMS++ }, true},
		{"mixed prompt cap", func(s *servesettings.Snapshot) { s.Prefill.PromptRowsPerStep = 128 }, true},
		{"chunk", func(s *servesettings.Snapshot) { s.Prefill.ChunkRows = 1024 }, true},
		{"burst", func(s *servesettings.Snapshot) { s.Prefill.BurstPrefillTokens = 4096 }, true},
		{"attention", func(s *servesettings.Snapshot) { s.Prefill.UntiledAttention = true }, true},
		{"eager", func(s *servesettings.Snapshot) { s.Prefill.Eager = true }, true},
		{"pre capture graphs", func(s *servesettings.Snapshot) { s.Prefill.PreCaptureGraphs = true }, true},
		{"instrumentation enabled", func(s *servesettings.Snapshot) { s.Tracing.IKETEnabled = true }, true},
		{"substage writes", func(s *servesettings.Snapshot) { s.Tracing.IKETSubStages = true }, true},
		{"gemm event capture", func(s *servesettings.Snapshot) { s.Tracing.IKETGEMMTimestamps = true }, true},
		{"generation only", func(s *servesettings.Snapshot) { s.Generation++ }, false},
		{"burst coalesce", func(s *servesettings.Snapshot) { s.Scheduler.BurstCoalesceMS = 2 }, false},
		{"host timing", func(s *servesettings.Snapshot) { s.Tracing.HostTiming = true }, false},
		{"log path", func(s *servesettings.Snapshot) { s.Tracing.StepLogPath = "steps.jsonl" }, false},
		{"sampling rate", func(s *servesettings.Snapshot) { s.Tracing.BaselineSampleOneInN = 7 }, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			next := *prev
			tt.change(&next)
			if got := serveGraphSettingsChanged(prev, &next); got != tt.warm {
				t.Fatalf("needs warm=%v, want %v", got, tt.warm)
			}
		})
	}
}

func TestGraphSettingsDisableInstrumentation(t *testing.T) {
	prev := warmTestSnapshot(512, false)
	prev.Tracing.IKETEnabled = true
	next := *prev
	next.Tracing.IKETEnabled = false
	if !serveGraphSettingsChanged(prev, &next) {
		t.Fatal("disabling instrumentation did not request warming")
	}
}
