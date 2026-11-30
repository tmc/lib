package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
	"github.com/tmc/lib/examples/ds4-min/sampler"
)

const (
	defaultDSparkDraftTokens = 5
	defaultDSparkConfidence  = float32(0.7)
)

// dsparkRunStats tracks speculative decoding counters for one CLI generation.
type dsparkRunStats struct {
	Cycles   int
	Drafted  int
	Accepted int
	Declined int
}

// AcceptRate returns the fraction of drafted tokens accepted by the target.
func (s dsparkRunStats) AcceptRate() float64 {
	if s.Drafted <= 0 {
		return 0
	}
	return float64(s.Accepted) / float64(s.Drafted)
}

// AvgAccepted returns the mean number of accepted draft tokens per cycle.
func (s dsparkRunStats) AvgAccepted() float64 {
	if s.Cycles <= 0 {
		return 0
	}
	return float64(s.Accepted) / float64(s.Cycles)
}

// dsparkPreparedDrafter is the minimal drafter contract required by the CLI
// speculative loop. Both the native CUDA DSpark drafter and host test doubles
// satisfy it.
type dsparkPreparedDrafter interface {
	dsv4.Drafter
	dsv4.DraftLifecycle
	PrepareHistory(history []int) error
}

// dsparkCLIController owns the speculative verifier, drafter, and any support
// model resources bound to one request session.
type dsparkCLIController struct {
	verifier       dsv4.SampledVerifier
	drafter        dsparkPreparedDrafter
	maxDrafts      int
	incoming       func(history []int, seed, maxDrafts int) ([]int, error)
	seededSampling bool
	closeOwner     func() error
	closed         bool
}

func (c *dsparkCLIController) Close() error {
	if c == nil || c.closed {
		return nil
	}
	c.closed = true
	if c.closeOwner != nil {
		return c.closeOwner()
	}
	return nil
}

// dsparkStopFilteredDrafter truncates any proposed suffix before the first stop
// token so that stop tokens are never evaluated by the target verifier. The
// next cycle's boundary check then observes the stop token directly, keeping
// the final KV state and logits identical to non-speculative decode.
type dsparkStopFilteredDrafter struct {
	inner dsparkPreparedDrafter
	stop  func(int) bool
}

func (d *dsparkStopFilteredDrafter) Draft(token, pos, max int) ([]int, error) {
	drafts, err := d.inner.Draft(token, pos, max)
	if err != nil {
		return nil, err
	}
	for i, id := range drafts {
		if d.stop(id) {
			return append([]int(nil), drafts[:i]...), nil
		}
	}
	return drafts, nil
}

func (d *dsparkStopFilteredDrafter) PreparedSeed() (int, int, error) {
	return d.inner.PreparedSeed()
}

func (d *dsparkStopFilteredDrafter) CommitDrafts(n int) error {
	return d.inner.CommitDrafts(n)
}

func (d *dsparkStopFilteredDrafter) DiscardDrafts() error {
	return d.inner.DiscardDrafts()
}

type dsparkPointMassRNG struct{ rng *sampler.RNG }

func (r dsparkPointMassRNG) Float32() float32 { return r.rng.Float32() }

// dsparkDraftSample returns the target token and whether the draft represents
// it. The caller owns the tentative RNG state until the target prefix commits.
type dsparkDraftSample func(logits []float32, draft int, rng *sampler.RNG) (token int, accepted bool, err error)

func newDSparkDraftSample(smp *sampler.Sampler, params sampler.Params, seeded bool) dsparkDraftSample {
	if seeded {
		return func(logits []float32, draft int, rng *sampler.RNG) (int, bool, error) {
			if draft < 0 || draft >= len(logits) {
				return 0, false, fmt.Errorf("draft token %d is outside target logits", draft)
			}
			if err := checkFiniteLogits("dspark sampled verifier", logits); err != nil {
				return 0, false, err
			}
			for _, v := range []float32{params.Temperature, params.TopP, params.MinP} {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					return 0, false, errors.New("dspark sampling requires finite parameters")
				}
			}
			// Draw the ordinary target token directly. Accepting it when
			// it equals the draft preserves both its probability and its
			// ordinary seeded RNG sequence.
			token := smp.Sample(logits, params, rng)
			return token, token == draft, nil
		}
	}
	return func(logits []float32, draft int, rng *sampler.RNG) (int, bool, error) {
		p, err := smp.Probabilities(logits, params)
		if err != nil {
			return 0, false, err
		}
		return dsv4.PointMassVerify(p, draft, dsparkPointMassRNG{rng})
	}
}

// runSpeculativeDecode executes speculative generation on s using ctrl.
// When cfg.sampling.Temperature == 0 it uses dsv4.Speculator.VerifyPrepared
// (exact greedy verification). At positive temperature it verifies sampled
// drafts against the target distribution and rolls back rejected KV rows.
func runSpeculativeDecode(
	s *session,
	ctrl *dsparkCLIController,
	cfg config,
	tok *tokenizer,
	smp *sampler.Sampler,
	rng *sampler.RNG,
	transcript *sampleTranscript,
	text *textAssembler,
	stdout, stderr io.Writer,
) (generated int, generatedIDs []int, stats dsparkRunStats, err error) {
	if s == nil || ctrl == nil || ctrl.closed || ctrl.verifier == nil || ctrl.drafter == nil {
		return 0, nil, dsparkRunStats{}, dsv4.ErrClosed
	}
	stopFn := func(id int) bool { return tok.IsStopForMode(id, cfg.thinkMode) }
	filtered := &dsparkStopFilteredDrafter{inner: ctrl.drafter, stop: stopFn}
	sampleDraft := newDSparkDraftSample(smp, cfg.sampling, ctrl.seededSampling)

	var spec *dsv4.Speculator
	if cfg.sampling.Temperature == 0 {
		spec, err = dsv4.NewSpeculatorWithLimits(ctrl.verifier, filtered, dsv4.SpeculativeLimits{
			MaxDrafts: dsv4.DefaultSpeculativeLimits.MaxDrafts,
			VocabSize: len(tok.tokens),
		})
		if err != nil {
			return 0, nil, stats, fmt.Errorf("dspark speculator: %w", err)
		}
		defer func() { err = errors.Join(err, spec.Close()) }()
	}

	generatedIDs = make([]int, 0, cfg.tokens)
	emitToken := func(id int, beforeRNG, afterRNG uint64) (stopped bool, emitErr error) {
		isStop := stopFn(id)
		if transcript != nil {
			if err := transcript.Decision(generated, id, beforeRNG, afterRNG, isStop); err != nil {
				return false, err
			}
		}
		if isStop {
			return true, nil
		}
		fragment, err := tok.Decode([]int{id})
		if err != nil {
			return false, err
		}
		out, err := text.Add(fragment)
		if err != nil {
			return false, err
		}
		if _, err := io.WriteString(stdout, out); err != nil {
			return false, fmt.Errorf("write output: %w", err)
		}
		generated++
		generatedIDs = append(generatedIDs, id)
		if cfg.checkingLogits() {
			fmt.Fprintf(stderr, "ds4-min: accepted token %d=%d\n", generated, id)
		}
		return false, nil
	}

	for generated < cfg.tokens {
		// Step 1: emit and commit one ordinary boundary token from current logits.
		before := rng.State
		first := smp.Sample(s.logits, cfg.sampling, rng)
		stopped, emitErr := emitToken(first, before, rng.State)
		if emitErr != nil {
			return generated, generatedIDs, stats, emitErr
		}
		if stopped {
			return generated, generatedIDs, stats, nil
		}
		if ctrl.incoming != nil && (cfg.sampling.Temperature == 0 || ctrl.seededSampling) {
			remaining := min(cfg.tokens-generated, s.context-len(s.tokens)-1)
			var draw dsparkDraftSample
			if cfg.sampling.Temperature > 0 {
				draw = sampleDraft
			}
			if err := runIncomingDSparkCycle(s, ctrl, first, min(ctrl.maxDrafts, remaining), len(tok.tokens), stopFn, draw, rng, emitToken, &stats); err != nil {
				return generated, generatedIDs, stats, err
			}
			continue
		}
		if _, err := s.Accept(first); err != nil {
			return generated, generatedIDs, stats, err
		}
		if generated >= cfg.tokens {
			return generated, generatedIDs, stats, nil
		}

		// Step 2: bound draft width by remaining token budget, context, and model cap.
		rem := min(cfg.tokens-generated, s.context-len(s.tokens))
		maxDrafts := min(ctrl.maxDrafts, rem)
		if maxDrafts <= 0 {
			continue
		}

		if err := ctrl.drafter.PrepareHistory(s.tokens); err != nil {
			return generated, generatedIDs, stats, fmt.Errorf("dspark prepare: %w", err)
		}

		if cfg.sampling.Temperature == 0 {
			res, err := spec.VerifyPrepared(first, len(s.tokens), maxDrafts)
			if err != nil {
				return generated, generatedIDs, stats, fmt.Errorf("dspark verify: %w", err)
			}
			stats.Cycles++
			if res.Declined {
				stats.Declined++
				continue
			}
			stats.Drafted += len(res.Drafts)
			stats.Accepted += res.Accepted
			if res.Committed > 0 {
				accepted := res.Drafts[:res.Committed]
				s.tokens = append(s.tokens, accepted...)
				s.logits = append(s.logits[:0], ctrl.verifier.CurrentLogits()...)
				for _, id := range accepted {
					stopped, emitErr := emitToken(id, rng.State, rng.State)
					if emitErr != nil {
						return generated, generatedIDs, stats, emitErr
					}
					if stopped {
						return generated, generatedIDs, stats, nil
					}
				}
			}
			continue
		}

		cycle, stopped, err := runSampledDSparkCycle(s, ctrl.verifier, filtered, sampleDraft, rng, first, maxDrafts, emitToken)
		if err != nil {
			return generated, generatedIDs, stats, err
		}
		stats.Cycles++
		if cycle.declined {
			stats.Declined++
		} else {
			stats.Drafted += cycle.drafted
			stats.Accepted += cycle.accepted
		}
		if stopped {
			return generated, generatedIDs, stats, nil
		}
	}
	return generated, generatedIDs, stats, nil
}

// runIncomingDSparkCycle includes the already selected seed as row zero.
// The seed is committed only by verification or the scalar fallback.
func runIncomingDSparkCycle(s *session, ctrl *dsparkCLIController, seed, maxDrafts, vocab int,
	stop func(int) bool, draw dsparkDraftSample, rng *sampler.RNG,
	emitToken func(id int, beforeRNG, afterRNG uint64) (bool, error), stats *dsparkRunStats) error {
	if maxDrafts < 1 {
		_, err := s.Accept(seed)
		return err
	}
	proposal, err := ctrl.incoming(s.tokens, seed, maxDrafts)
	if err != nil {
		return fmt.Errorf("dspark incoming proposal: %w", err)
	}
	if len(proposal) > maxDrafts {
		return errors.New("dspark incoming proposal exceeds the draft limit")
	}
	for i, id := range proposal {
		if id < 0 || id >= vocab {
			return fmt.Errorf("dspark incoming draft token %d out of range", id)
		}
		if stop(id) {
			proposal = proposal[:i]
			break
		}
	}
	stats.Cycles++
	if len(proposal) == 0 {
		stats.Declined++
		_, err := s.Accept(seed)
		return err
	}
	drafts := append([]int{seed}, proposal...)
	v := ctrl.verifier
	tops, err := v.VerifyBatch(seed, drafts, len(s.tokens))
	if err != nil {
		return fmt.Errorf("dspark incoming verify: %w", err)
	}
	abort := func(cause error) error {
		if err := v.CommitPrefix(0); err != nil {
			return errors.Join(cause, dsv4.ErrDesynchronized, err)
		}
		return cause
	}
	if len(tops) != len(drafts) || (draw == nil && tops[0] != seed) {
		return abort(errors.New("dspark incoming verification changed the selected seed or row count"))
	}
	states := make([]uint64, len(drafts))
	states[0] = rng.State
	n := 1
	for n < len(drafts) {
		states[n] = states[n-1]
		if draw == nil {
			if tops[n] != drafts[n] {
				break
			}
		} else {
			// Row n-1 follows the seed or the preceding accepted draft.
			// Leave a mismatch's RNG draw for the next incoming seed.
			logits, err := v.RowLogits(n - 1)
			if err != nil {
				return abort(fmt.Errorf("dspark incoming verifier row %d: %w", n-1, err))
			}
			if len(logits) != vocab {
				return abort(fmt.Errorf("dspark incoming verifier row %d has %d logits, want %d", n-1, len(logits), vocab))
			}
			next := sampler.RNG{State: states[n-1]}
			_, accept, err := draw(logits, drafts[n], &next)
			if err != nil {
				return abort(fmt.Errorf("dspark incoming sample draft %d: %w", n, err))
			}
			if !accept {
				break
			}
			states[n] = next.State
		}
		n++
	}
	if err := v.CommitPrefix(n); err != nil {
		return fmt.Errorf("dspark incoming commit: %w", err)
	}
	s.tokens = append(s.tokens, drafts[:n]...)
	s.logits = append(s.logits[:0], v.CurrentLogits()...)
	stats.Drafted += len(proposal)
	stats.Accepted += n - 1
	rng.State = states[n-1]
	for i := 1; i < n; i++ {
		if _, err := emitToken(drafts[i], states[i-1], states[i]); err != nil {
			return err
		}
	}
	return nil
}

type sampledDSparkCycleStats struct {
	drafted  int
	accepted int
	declined bool
}

func runSampledDSparkCycle(
	s *session,
	verifier dsv4.SampledVerifier,
	drafter *dsparkStopFilteredDrafter,
	sampleDraft dsparkDraftSample,
	rng *sampler.RNG,
	seed int,
	maxDrafts int,
	emitToken func(id int, beforeRNG, afterRNG uint64) (bool, error),
) (stats sampledDSparkCycleStats, stopped bool, err error) {
	pos := len(s.tokens)
	drafts, err := drafter.Draft(seed, pos, maxDrafts)
	if err != nil {
		return stats, false, errors.Join(fmt.Errorf("dspark draft: %w", err), drafter.DiscardDrafts())
	}
	if len(drafts) == 0 {
		stats.declined = true
		return stats, false, drafter.DiscardDrafts()
	}
	stats.drafted = len(drafts)

	rngCopy := *rng
	before0 := rngCopy.State
	corr0, ok0, err := sampleDraft(s.logits, drafts[0], &rngCopy)
	if err != nil {
		return stats, false, errors.Join(fmt.Errorf("dspark sample draft 0: %w", err), drafter.DiscardDrafts())
	}
	if !ok0 {
		if err := drafter.DiscardDrafts(); err != nil {
			return stats, false, fmt.Errorf("dspark discard drafts: %w", err)
		}
		*rng = rngCopy
		stopped, err := emitToken(corr0, before0, rng.State)
		if err != nil || stopped {
			return stats, stopped, err
		}
		if _, err := s.Accept(corr0); err != nil {
			return stats, false, err
		}
		return stats, false, nil
	}

	frontier, err := verifier.Snapshot()
	if err != nil {
		return stats, false, errors.Join(fmt.Errorf("dspark snapshot: %w", err), drafter.DiscardDrafts())
	}
	if frontier == nil {
		return stats, false, errors.Join(errors.New("dspark snapshot: nil frontier"), drafter.DiscardDrafts())
	}
	defer func() {
		if closeErr := frontier.Close(); closeErr != nil {
			err = errors.Join(err, fmt.Errorf("dspark close frontier: %w", closeErr))
		}
	}()

	rollback := func(cause error) error {
		if restoreErr := verifier.Restore(frontier); restoreErr != nil {
			cause = errors.Join(cause, dsv4.ErrDesynchronized, restoreErr)
		}
		if discardErr := drafter.DiscardDrafts(); discardErr != nil {
			cause = errors.Join(cause, dsv4.ErrDesynchronized, discardErr)
		}
		return cause
	}

	var tops []int
	if v, ok := verifier.(interface {
		VerifyBatchFromSnapshot(int, []int, int, dsv4.Snapshot) ([]int, error)
	}); ok {
		tops, err = v.VerifyBatchFromSnapshot(seed, drafts, pos, frontier)
	} else {
		tops, err = verifier.VerifyBatch(seed, drafts, pos)
	}
	if err != nil {
		return stats, false, rollback(fmt.Errorf("dspark verify batch: %w", err))
	}
	if len(tops) != len(drafts) {
		return stats, false, rollback(fmt.Errorf("dspark verify batch: got %d rows, want %d", len(tops), len(drafts)))
	}

	type rngSpan struct{ before, after uint64 }
	spans := make([]rngSpan, 0, len(drafts)+1)
	spans = append(spans, rngSpan{before: before0, after: rngCopy.State})

	accepted := 1
	correction := -1
	var corrSpan rngSpan
	for i := 1; i < len(drafts); i++ {
		rowLogits, err := verifier.RowLogits(i - 1)
		if err != nil {
			return stats, false, rollback(fmt.Errorf("dspark row logits %d: %w", i-1, err))
		}
		beforeI := rngCopy.State
		corr, ok, err := sampleDraft(rowLogits, drafts[i], &rngCopy)
		if err != nil {
			return stats, false, rollback(fmt.Errorf("dspark sample draft %d: %w", i, err))
		}
		if !ok {
			correction = corr
			corrSpan = rngSpan{before: beforeI, after: rngCopy.State}
			break
		}
		spans = append(spans, rngSpan{before: beforeI, after: rngCopy.State})
		accepted++
	}

	if err := verifier.CommitPrefix(accepted); err != nil {
		return stats, false, rollback(fmt.Errorf("dspark commit prefix %d: %w", accepted, err))
	}
	if err := drafter.CommitDrafts(accepted); err != nil {
		return stats, false, rollback(fmt.Errorf("dspark commit drafts %d: %w", accepted, err))
	}

	*rng = rngCopy
	stats.accepted = accepted
	s.tokens = append(s.tokens, drafts[:accepted]...)
	s.logits = append(s.logits[:0], verifier.CurrentLogits()...)

	for i := 0; i < accepted; i++ {
		stopped, err := emitToken(drafts[i], spans[i].before, spans[i].after)
		if err != nil || stopped {
			return stats, stopped, err
		}
	}
	if correction >= 0 {
		stopped, err := emitToken(correction, corrSpan.before, corrSpan.after)
		if err != nil || stopped {
			return stats, stopped, err
		}
		if _, err := s.Accept(correction); err != nil {
			return stats, false, err
		}
	}
	return stats, false, nil
}

func validateDSparkCLIConfig(cfg config, draftTokensSet bool) error {
	if cfg.dsparkModel == "" {
		if cfg.dsparkSHA256 != "" {
			return errors.New("dspark-sha256 requires dspark-model")
		}
		if draftTokensSet {
			return errors.New("dspark-draft-tokens requires dspark-model")
		}
		return nil
	}
	if cfg.dsparkSHA256 != "" {
		digest, err := hex.DecodeString(cfg.dsparkSHA256)
		if err != nil || len(digest) != sha256.Size || hex.EncodeToString(digest) != cfg.dsparkSHA256 {
			return errors.New("dspark-sha256 must be a lowercase full SHA-256 digest")
		}
	}
	if cfg.dsparkDraftTokens < 1 || cfg.dsparkDraftTokens > dsv4.DefaultSpeculativeLimits.MaxDrafts {
		return fmt.Errorf("dspark-draft-tokens must be in [1,%d]", dsv4.DefaultSpeculativeLimits.MaxDrafts)
	}
	if cfg.backend != "cuda" {
		return errors.New("dspark-model requires -backend cuda")
	}
	if cfg.family == "v41" {
		return errors.New("dspark-model is unsupported for v41")
	}
	if cfg.streaming.enabled || cfg.streaming.cold || cfg.streaming.autoCache || cfg.streaming.budget != "" || cfg.streaming.preload != 0 {
		return errors.New("dspark-model does not support ssd streaming or its modifiers")
	}
	if cfg.interactive || cfg.perplexityFile != "" || cfg.decodeConsistency != 0 || cfg.evalSuite != "" || cfg.collectors.dataset != "" || cfg.collectors.imatrix != "" || cfg.kvLoad != "" || cfg.kvSave != "" || cfg.dumpLogprobs != "" || cfg.decodeLogitsDir != "" || cfg.sampledTraceDir != "" {
		return errors.New("dspark-model does not support the selected persistence, evaluation or per-token observation mode")
	}
	return nil
}

func readDSparkCLIModel(f *os.File, size int64, expectedSHA string) (*dsparkModel, error) {
	if expectedSHA == "" {
		var err error
		expectedSHA, err = sha256File(f)
		if err != nil {
			return nil, fmt.Errorf("hash dspark model: %w", err)
		}
	}
	return readDSparkModel(f, size, expectedSHA)
}

func sha256File(r io.Reader) (string, error) {
	h := sha256.New()
	buf := make([]byte, 1<<20)
	if _, err := io.CopyBuffer(h, r, buf); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
