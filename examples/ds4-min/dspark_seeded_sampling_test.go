package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/sampler"
)

func TestDSparkSeededSamplingMatchesOrdinary(t *testing.T) {
	const vocab, limit = 8, 9
	prompt := []int{1, 2}
	tok := newSyntheticTokenizer(vocab)
	for _, tc := range []struct {
		name    string
		drafts  []int
		topK    int
		topP    float32
		stop    bool
		batches int
		accept  int
	}{
		{"partial", []int{5, 6, 3}, 0, 1, false, 1, 1},
		{"full", []int{5, 4, 3}, 4, .95, false, 1, 3},
		{"first_rejection", []int{6, 4, 3}, 0, .95, false, 0, 0},
		{"sampled_stop", []int{5, 6, 3}, 4, 1, true, 1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logits := func(history []int, compressor uint64, vocab int) []float32 {
				if len(history) > 5 {
					return defaultSyntheticLogits(history, compressor, vocab)
				}
				values := make([]float32, vocab)
				for i := range values {
					values[i] = -20
				}
				switch len(history) {
				case 2:
					values[3] = 10
				case 3:
					values[5] = 10
				case 4:
					switch {
					case tc.stop:
						values[vocab-1] = 10
					case tc.name == "full":
						values[4] = 10
					default:
						values[1], values[2] = 4, 3.2
					}
				case 5:
					values[3] = 10
				}
				return values
			}
			params := sampler.Params{Temperature: .8, TopP: tc.topP, TopK: tc.topK, MinP: .05}
			for _, seed := range []uint64{1, 42, 10007} {
				t.Run(fmt.Sprint(seed), func(t *testing.T) {
					dir := t.TempDir()
					ordinaryPath, speculativePath := filepath.Join(dir, "ordinary.jsonl"), filepath.Join(dir, "speculative.jsonl")
					open := func(path string) *sampleTranscript {
						t.Helper()
						transcript, err := newSampleTranscript(path)
						if err != nil {
							t.Fatal(err)
						}
						return transcript
					}
					read := func(path string) []byte {
						t.Helper()
						data, err := os.ReadFile(path)
						if err != nil {
							t.Fatal(err)
						}
						return data
					}
					sessionFor := func(b *syntheticSpecBackend) *session {
						t.Helper()
						s, err := newSession(b, 64, tok.stops)
						if err != nil {
							t.Fatal(err)
						}
						if err := s.Sync(prompt); err != nil {
							t.Fatal(err)
						}
						return s
					}

					referenceBackend := newSyntheticSpecBackend(vocab, false, logits)
					reference := sessionFor(referenceBackend)
					trace := open(ordinaryPath)
					rng := sampler.RNG{State: seed}
					smp := sampler.New(vocab)
					var want []int
					for i := 0; i < limit; i++ {
						before := rng.State
						token := smp.Sample(reference.logits, params, &rng)
						stop := tok.IsStopForMode(token, ThinkHigh)
						if err := trace.Decision(i, token, before, rng.State, stop); err != nil {
							t.Fatal(err)
						}
						if stop {
							break
						}
						want = append(want, token)
						if _, err := reference.Accept(token); err != nil {
							t.Fatal(err)
						}
					}
					if err := trace.Close(); err != nil {
						t.Fatal(err)
					}
					if tc.stop != (len(want) < limit) {
						t.Fatal("ordinary did not exercise the specified stop or token budget")
					}

					var proposed bool
					drafter := &syntheticScriptedDrafter{
						proposeFn: func([]int, int, int, int) []int {
							if proposed {
								return nil
							}
							proposed = true
							return tc.drafts
						},
					}
					backend := newSyntheticSpecBackend(vocab, true, logits)
					s := sessionFor(backend)
					ctrl := &dsparkCLIController{
						verifier: backend, drafter: drafter, maxDrafts: 5, seededSampling: true,
					}
					trace = open(speculativePath)
					draftRNG := sampler.RNG{State: seed}
					cfg := config{tokens: limit, sampling: params, thinkMode: ThinkHigh}
					var out bytes.Buffer
					var text textAssembler
					_, got, stats, err := runSpeculativeDecode(s, ctrl, cfg, tok, sampler.New(vocab), &draftRNG, trace, &text, &out, &bytes.Buffer{})
					if err != nil {
						t.Fatal(err)
					}
					if err := trace.Close(); err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(got, want) || draftRNG != rng || !bytes.Equal(read(ordinaryPath), read(speculativePath)) {
						t.Fatalf("seeded output differs: ordinary IDs %v rng %v, DSpark IDs %v rng %v", want, rng, got, draftRNG)
					}
					if !slices.Equal(backend.kv, referenceBackend.kv) || backend.compressor != referenceBackend.compressor ||
						!slices.Equal(s.logits, reference.logits) {
						t.Fatal("committed target frontier differs from ordinary")
					}
					if backend.batchCalls != tc.batches || stats.Accepted != tc.accept || stats.Drafted != len(tc.drafts) {
						t.Fatalf("wrong speculative coverage: %d verifier batches, stats %+v", backend.batchCalls, stats)
					}
				})
			}
		})
	}
}

func BenchmarkDSparkSampleDraft(b *testing.B) {
	logits := make([]float32, 129280)
	for i := range logits {
		logits[i] = -4 - float32(i%120)/8
	}
	logits[8340], logits[8341] = 4, 3.5
	params := sampler.Default
	params.Temperature = .6
	for _, tc := range []struct {
		name   string
		seeded bool
	}{{"point_mass", false}, {"ordinary_draw", true}} {
		b.Run(tc.name, func(b *testing.B) {
			sample := newDSparkDraftSample(sampler.New(len(logits)), params, tc.seeded)
			rng := sampler.RNG{State: 42}
			b.ReportAllocs()
			for b.Loop() {
				if _, _, err := sample(logits, 8340, &rng); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
