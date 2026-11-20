package dsv4

import (
	"io"
	"math"
	"math/rand"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/sampler"
)

// chiSquaredCrit9999 returns the upper 0.9999 quantile (alpha = 1e-4) of the
// chi-squared distribution for the degrees of freedom used by our small-vocab
// frequency regression tests.
func chiSquaredCrit9999(df int) float64 {
	switch df {
	case 1:
		return 15.14
	case 2:
		return 18.42
	case 3:
		return 21.11
	case 4:
		return 23.51
	case 5:
		return 25.74
	case 8:
		return 31.83
	case 26:
		return 61.16
	default:
		// Wilson-Hilferty approximation at z = 3.719 (one-sided 1e-4).
		k := float64(df)
		c := 1 - 2/(9*k) + 3.719*math.Sqrt(2/(9*k))
		return k * c * c * c
	}
}

type freqStats struct {
	chi2   float64
	tv     float64
	maxSE  float64
	df     int
	crit   float64
	zeroOK bool
}

func evalFreqStats(counts []int, want []float64, total int) freqStats {
	var chi2, tv, maxSE float64
	support := 0
	zeroOK := true
	n := float64(total)
	for i, p := range want {
		obs := float64(counts[i])
		hat := obs / n
		tv += 0.5 * math.Abs(hat-p)
		if p == 0 {
			if counts[i] != 0 {
				zeroOK = false
			}
			continue
		}
		support++
		exp := n * p
		diff := obs - exp
		chi2 += (diff * diff) / exp
		if se := math.Sqrt(p * (1 - p) / n); se > maxSE {
			maxSE = se
		}
	}
	df := max(support-1, 1)
	return freqStats{
		chi2:   chi2,
		tv:     tv,
		maxSE:  maxSE,
		df:     df,
		crit:   chiSquaredCrit9999(df),
		zeroOK: zeroOK,
	}
}

// generalSpeculativeVerify performs standard speculative acceptance using an
// explicitly supplied proposal distribution q (accept with min(1, p[x]/q[x]),
// else sample from normalized max(0, p - q)). When the drafter actually draws
// from q, this preserves p exactly; when q does not match the actual proposal
// distribution (e.g. using full softmax q_soft for a greedy top-1 drafter),
// both acceptance rate and output frequencies are distorted.
func generalSpeculativeVerify(p, q []float64, draft int, rng *rand.Rand) (token int, accepted bool) {
	acceptProb := 1.0
	if q[draft] > 0 {
		if ratio := p[draft] / q[draft]; ratio < acceptProb {
			acceptProb = ratio
		}
	}
	if rng.Float64() < acceptProb {
		return draft, true
	}
	var rem float64
	residual := make([]float64, len(p))
	for i := range p {
		if d := p[i] - q[i]; d > 0 {
			residual[i] = d
			rem += d
		}
	}
	if rem <= 0 {
		return draft, true
	}
	u := rng.Float64() * rem
	for i, r := range residual {
		if r <= 0 {
			continue
		}
		if u < r {
			return i, false
		}
		u -= r
	}
	for i := len(residual) - 1; i >= 0; i-- {
		if residual[i] > 0 {
			return i, false
		}
	}
	return draft, false
}

func sampleCategorical(probs []float64, rng *rand.Rand) int {
	u := rng.Float64()
	for i, p := range probs {
		if u < p {
			return i
		}
		u -= p
	}
	return len(probs) - 1
}

// TestSpeculativeTop1DrafterProposalProbCounterexample implements Row 17:
//   - A greedy/top-1 drafter deterministically proposes x* = argmax(q_soft), so
//     its actual proposal probability is the point mass q(x*) = 1.
//   - dsv4.PointMassVerify and dsv4.ExactVerify use q(x*) = 1 and preserve the
//     target distribution p exactly (passing chi-squared, TV, and acceptance
//     rate checks).
//   - Counterexample: plugging q_soft(x*) < 1 into standard speculative
//     acceptance min(1, p(x*)/q_soft(x*)) for that top-1 drafter inflates
//     acceptance and severely distorts output frequencies, even though every
//     emitted token has valid positive target probability (which score checks
//     miss, while frequency checks catch immediately).
func TestSpeculativeTop1DrafterProposalProbCounterexample(t *testing.T) {
	const draws = 100000
	const tvLimit = 0.006

	cases := []struct {
		name  string
		p     []float64
		qSoft []float64
		top1  int
	}{
		{
			name:  "target_exceeds_draft_softmax",
			p:     []float64{0.50, 0.25, 0.15, 0.10},
			qSoft: []float64{0.40, 0.35, 0.15, 0.10},
			top1:  0, // min(1, 0.50/0.40) = 1.00 -> collapses to always accept!
		},
		{
			name:  "target_below_draft_softmax",
			p:     []float64{0.30, 0.35, 0.25, 0.10},
			qSoft: []float64{0.55, 0.20, 0.15, 0.10},
			top1:  0, // min(1, 0.30/0.55) = 0.545 != 0.30, token 3 gets 0 mass!
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p32 := make([]float32, len(tc.p))
			for i, v := range tc.p {
				p32[i] = float32(v)
			}

			// 1. Correct verifier for top-1 drafter: actual proposal q(x*) = 1
			// via production dsv4.PointMassVerify.
			pmCounts := make([]int, len(tc.p))
			pmAccepted := 0
			pmRNG := sampler.RNG{State: 1701}
			for i := 0; i < draws; i++ {
				tok, ok, err := PointMassVerify(p32, tc.top1, &pmRNG)
				if err != nil {
					t.Fatal(err)
				}
				pmCounts[tok]++
				if ok {
					pmAccepted++
				}
			}
			pmStats := evalFreqStats(pmCounts, tc.p, draws)
			if !pmStats.zeroOK || pmStats.chi2 >= pmStats.crit || pmStats.tv >= tvLimit {
				t.Fatalf("PointMassVerify failed distribution gate: %+v", pmStats)
			}
			wantAcc := tc.p[tc.top1]
			accSE := math.Sqrt(wantAcc * (1 - wantAcc) / draws)
			gotAcc := float64(pmAccepted) / draws
			if math.Abs(gotAcc-wantAcc) > 4.5*accSE {
				t.Fatalf("PointMassVerify acceptance=%g want=%g (se=%g)", gotAcc, wantAcc, accSE)
			}

			// 2. Also verify dsv4.ExactVerify (float64 point-mass reference).
			exCounts := make([]int, len(tc.p))
			exAccepted := 0
			exRNG := rand.New(rand.NewSource(1702))
			for i := 0; i < draws; i++ {
				tok, ok, err := ExactVerify(tc.p, tc.top1, exRNG)
				if err != nil {
					t.Fatal(err)
				}
				exCounts[tok]++
				if ok {
					exAccepted++
				}
			}
			exStats := evalFreqStats(exCounts, tc.p, draws)
			if !exStats.zeroOK || exStats.chi2 >= exStats.crit || exStats.tv >= tvLimit {
				t.Fatalf("ExactVerify failed distribution gate: %+v", exStats)
			}

			// 3. Counterexample: top-1 drafter paired with buggy verifier that
			// plugs q_soft(x*) instead of actual q(x*) = 1.
			bugCounts := make([]int, len(tc.p))
			bugAccepted := 0
			bugRNG := rand.New(rand.NewSource(1703))
			for i := 0; i < draws; i++ {
				tok, ok := generalSpeculativeVerify(tc.p, tc.qSoft, tc.top1, bugRNG)
				if tc.p[tok] <= 0 {
					t.Fatalf("unexpected zero-support token %d", tok)
				}
				bugCounts[tok]++
				if ok {
					bugAccepted++
				}
			}
			bugStats := evalFreqStats(bugCounts, tc.p, draws)
			bugAcc := float64(bugAccepted) / draws
			wantBugAcc := math.Min(1, tc.p[tc.top1]/tc.qSoft[tc.top1])
			if math.Abs(bugAcc-wantBugAcc) > 0.01 {
				t.Fatalf("counterexample acceptance=%g want theoretical distorted rate %g", bugAcc, wantBugAcc)
			}
			if bugStats.chi2 < bugStats.crit || bugStats.tv < 0.20 {
				t.Fatalf("frequency gate failed to catch top-1/q_soft mismatch: %+v", bugStats)
			}
			t.Logf("%s: PointMass(chi2=%.2f tv=%.4f acc=%.4f se=%.4f) Exact(chi2=%.2f tv=%.4f) BuggyQSoft(chi2=%.1f tv=%.4f acc=%.4f vs want %.4f)",
				tc.name, pmStats.chi2, pmStats.tv, gotAcc, pmStats.maxSE,
				exStats.chi2, exStats.tv, bugStats.chi2, bugStats.tv, bugAcc, wantAcc)
		})
	}

	// Stochastic drafter control: using actual q preserves p with optimal
	// acceptance sum_x min(p(x), q(x)); using an un-truncated q_soft when the
	// drafter actually sampled top-2 truncated q_trunc distorts p; using
	// point-mass q=1 on a stochastic drafter preserves p but drops acceptance
	// to sum_x p(x)*q(x).
	t.Run("stochastic_drafter_actual_vs_mismatched_q", func(t *testing.T) {
		p := []float64{0.40, 0.30, 0.20, 0.10}
		qSoft := []float64{0.35, 0.35, 0.20, 0.10}
		qTrunc := []float64{0.50, 0.50, 0.0, 0.0} // top-2 truncated proposal

		// Matched stochastic proposal q = qSoft.
		rng := rand.New(rand.NewSource(1710))
		counts := make([]int, len(p))
		accepted := 0
		for i := 0; i < draws; i++ {
			d := sampleCategorical(qSoft, rng)
			tok, ok := generalSpeculativeVerify(p, qSoft, d, rng)
			counts[tok]++
			if ok {
				accepted++
			}
		}
		st := evalFreqStats(counts, p, draws)
		optAcc := 0.0
		for i := range p {
			optAcc += math.Min(p[i], qSoft[i])
		}
		gotAcc := float64(accepted) / draws
		if st.chi2 >= st.crit || st.tv >= tvLimit || math.Abs(gotAcc-optAcc) > 0.008 {
			t.Fatalf("matched stochastic verifier failed: stats=%+v acc=%g want=%g", st, gotAcc, optAcc)
		}

		// Mismatched: drafter samples from qTrunc, verifier plugs in qSoft.
		rngBad := rand.New(rand.NewSource(1711))
		badCounts := make([]int, len(p))
		for i := 0; i < draws; i++ {
			d := sampleCategorical(qTrunc, rngBad)
			tok, _ := generalSpeculativeVerify(p, qSoft, d, rngBad)
			badCounts[tok]++
		}
		badSt := evalFreqStats(badCounts, p, draws)
		if badSt.chi2 < badSt.crit || badSt.tv < 0.05 {
			t.Fatalf("truncated-proposal mismatch was not caught: %+v", badSt)
		}

		// Point-mass q=1 on a stochastic drafter: distribution stays p,
		// acceptance drops from sum min(p,q) to sum p*q.
		p32 := []float32{0.40, 0.30, 0.20, 0.10}
		pmRNG := sampler.RNG{State: 1712}
		draftRNG := rand.New(rand.NewSource(1713))
		pmCounts := make([]int, len(p))
		pmAcc := 0
		for i := 0; i < draws; i++ {
			d := sampleCategorical(qSoft, draftRNG)
			tok, ok, err := PointMassVerify(p32, d, &pmRNG)
			if err != nil {
				t.Fatal(err)
			}
			pmCounts[tok]++
			if ok {
				pmAcc++
			}
		}
		pmSt := evalFreqStats(pmCounts, p, draws)
		wantDotAcc := 0.0
		for i := range p {
			wantDotAcc += p[i] * qSoft[i]
		}
		gotPMAcc := float64(pmAcc) / draws
		if pmSt.chi2 >= pmSt.crit || pmSt.tv >= tvLimit || math.Abs(gotPMAcc-wantDotAcc) > 0.008 {
			t.Fatalf("stochastic+PointMass failed: stats=%+v acc=%g want=%g", pmSt, gotPMAcc, wantDotAcc)
		}
		t.Logf("stochastic: matched(chi2=%.2f acc=%.4f~%.4f) mismatchTrunc(chi2=%.1f tv=%.4f) pointMass(chi2=%.2f acc=%.4f~%.4f)",
			st.chi2, gotAcc, optAcc, badSt.chi2, badSt.tv, pmSt.chi2, gotPMAcc, wantDotAcc)
	})
}

// TestSpeculativeAcceptanceByBucket implements Row 22's per-bucket acceptance
// calibration check across low, mid, and high target probabilities.
func TestSpeculativeAcceptanceByBucket(t *testing.T) {
	const draws = 50000
	buckets := []float64{0.05, 0.20, 0.50, 0.80, 0.95}
	for bi, p0 := range buckets {
		rem := 1 - p0
		p := []float64{p0, rem * 0.5, rem * 0.3, rem * 0.2}
		p32 := []float32{float32(p[0]), float32(p[1]), float32(p[2]), float32(p[3])}

		counts := make([]int, 4)
		accepted := 0
		rng := sampler.RNG{State: uint64(2200 + bi)}
		for i := 0; i < draws; i++ {
			tok, ok, err := PointMassVerify(p32, 0, &rng)
			if err != nil {
				t.Fatal(err)
			}
			counts[tok]++
			if ok {
				accepted++
			}
		}
		st := evalFreqStats(counts, p, draws)
		acc := float64(accepted) / draws
		se := math.Sqrt(p0 * (1 - p0) / draws)
		if st.chi2 >= st.crit || st.tv >= 0.008 || math.Abs(acc-p0) > 4.5*se {
			t.Fatalf("bucket p0=%.2f failed: acc=%.4f se=%.4f stats=%+v", p0, acc, se, st)
		}

		// Negative control: +0.03 acceptance bias must fail this bucket's 4.5-SE bound.
		biased := math.Min(1, p0+0.03)
		if math.Abs(biased-p0) <= 4.5*se {
			t.Fatalf("bucket p0=%.2f lacks detection power for +0.03 bias (4.5*se=%g)", p0, 4.5*se)
		}
		t.Logf("bucket p0=%.2f: acc=%.4f se=%.4f chi2=%.2f (crit %.2f) tv=%.4f",
			p0, acc, se, st.chi2, st.crit, st.tv)
	}
}

type markovSpecBackend struct {
	// transition[prev] holds the next-token logits over vocab=4 (tokens 0..2
	// active, token 3 stop with very negative logit so probability is 0).
	transition [][]float32
	state      *markovSpecState
}

type markovSpecState struct {
	history []int
}

func (s *markovSpecState) Reset() error { s.history = s.history[:0]; return nil }
func (s *markovSpecState) Snapshot() (Snapshot, error) {
	return &speculativeSnapshot{values: append([]int(nil), s.history...)}, nil
}
func (s *markovSpecState) Restore(snap Snapshot) error {
	s.history = append(s.history[:0], snap.(*speculativeSnapshot).values...)
	return nil
}
func (s *markovSpecState) Save(w io.Writer) error { return nil }
func (s *markovSpecState) Load(r io.Reader) error { return nil }
func (s *markovSpecState) Close() error                                         { return nil }

func (b *markovSpecBackend) NewState(int) (State, error) {
	b.state = &markovSpecState{}
	return b.state, nil
}
func (b *markovSpecBackend) Close() error { return nil }
func (b *markovSpecBackend) Eval(s State, tok, pos int) error {
	st := s.(*markovSpecState)
	st.history = append(st.history, tok)
	return nil
}
func (b *markovSpecBackend) Logits(s State) []float32 {
	h := s.(*markovSpecState).history
	return b.transition[h[len(h)-1]]
}

type markovSpecVerifier struct {
	b    *markovSpecBackend
	base int
	rows [][]float32
}

func (v *markovSpecVerifier) BoundTo(s State) bool { return s == v.b.state }
func (v *markovSpecVerifier) CurrentLogits() []float32 {
	return v.b.Logits(v.b.state)
}
func (v *markovSpecVerifier) Snapshot() (Snapshot, error) { return v.b.state.Snapshot() }
func (v *markovSpecVerifier) Restore(s Snapshot) error    { return v.b.state.Restore(s) }
func (v *markovSpecVerifier) VerifyBatch(_ int, drafts []int, pos int) ([]int, error) {
	v.base = pos
	v.rows = v.rows[:0]
	tops := make([]int, len(drafts))
	for i, d := range drafts {
		tops[i] = argmax(v.CurrentLogits())
		v.b.state.history = append(v.b.state.history, d)
		v.rows = append(v.rows, v.CurrentLogits())
	}
	return tops, nil
}
func (v *markovSpecVerifier) RowLogits(i int) ([]float32, error) { return v.rows[i], nil }
func (v *markovSpecVerifier) CommitPrefix(n int) error {
	v.b.state.history = v.b.state.history[:v.base+n]
	return nil
}

type markovTop1Drafter struct {
	draftNext []int // deterministic top-1 next token per state
	seed, pos int
}

func (d *markovTop1Drafter) Observe(int, int) error         { return nil }
func (d *markovTop1Drafter) Prepare(seed, pos int) error    { d.seed, d.pos = seed, pos; return nil }
func (d *markovTop1Drafter) PreparedSeed() (int, int, error) { return d.seed, d.pos, nil }
func (d *markovTop1Drafter) CommitDrafts(int) error         { return nil }
func (d *markovTop1Drafter) DiscardDrafts() error           { return nil }
func (d *markovTop1Drafter) Draft(seed, pos, max int) ([]int, error) {
	out := make([]int, max)
	cur := seed
	for i := range out {
		cur = d.draftNext[cur]
		out[i] = cur
	}
	return out, nil
}

// TestSpeculativeJointTokenFrequencyRegression implements Row 22 end-to-end
// through dsv4.SampledSession on a 3-state Markov model:
//   - ExactSampling preserves exact joint 2-token (9 cells) and joint 3-token
//     (27 cells) frequencies while exercising real draft acceptance and
//     rejection cycles.
//   - OpportunisticSampling (negative control: accepts greedy suffixes at T>0)
//     is decisively caught by the joint 2-token and 3-token chi-squared/TV gate.
func TestSpeculativeJointTokenFrequencyRegression(t *testing.T) {
	// Transition probabilities over active tokens {0, 1, 2}; token 3 is stop
	// with negligible logit (-80).
	transProb := [3][3]float64{
		{0.55, 0.30, 0.15}, // after token 0
		{0.20, 0.50, 0.30}, // after token 1
		{0.35, 0.25, 0.40}, // after token 2
	}
	logits := make([][]float32, 3)
	for s := 0; s < 3; s++ {
		logits[s] = []float32{
			float32(math.Log(transProb[s][0])),
			float32(math.Log(transProb[s][1])),
			float32(math.Log(transProb[s][2])),
			-80,
		}
	}
	// Compute exact normalized transition probabilities from sampler.Probabilities
	// (confirming they match transProb to float32 precision).
	smp := sampler.New(4)
	params := sampler.Params{Temperature: 1, TopP: 1}
	var exactP [3][3]float64
	for s := 0; s < 3; s++ {
		p32, err := smp.Probabilities(logits[s], params)
		if err != nil {
			t.Fatal(err)
		}
		for nxt := 0; nxt < 3; nxt++ {
			exactP[s][nxt] = float64(p32[nxt])
		}
	}
	// Exact theoretical joint 2-token (9 cells) and 3-token (27 cells)
	// probabilities starting from prompt token 0.
	want2 := make([]float64, 9)
	want3 := make([]float64, 27)
	for t0 := 0; t0 < 3; t0++ {
		p0 := exactP[0][t0]
		for t1 := 0; t1 < 3; t1++ {
			p01 := p0 * exactP[t0][t1]
			want2[t0*3+t1] = p01
			for t2 := 0; t2 < 3; t2++ {
				want3[t0*9+t1*3+t2] = p01 * exactP[t1][t2]
			}
		}
	}

	const trials = 25000
	runMode := func(t *testing.T, mode SampledMode) (st2, st3 freqStats, drafted, accepted, rejected int) {
		t.Helper()
		counts2 := make([]int, 9)
		counts3 := make([]int, 27)
		b := &markovSpecBackend{transition: logits}
		// Deterministic top-1 drafter matching the target mode on every state
		// (0->0, 1->1, 2->2), ensuring high acceptance AND non-zero rejections.
		d := &markovTop1Drafter{draftNext: []int{0, 1, 2}}
		rng := sampler.RNG{State: 22022}

		sess, err := NewSession(b, 32, NewStopSet(3))
		if err != nil {
			t.Fatal(err)
		}
		defer sess.Close()
		v := &markovSpecVerifier{b: b}

		for i := 0; i < trials; i++ {
			if err := sess.Reset(); err != nil {
				t.Fatal(err)
			}
			if err := sess.Sync([]int{0}); err != nil {
				t.Fatal(err)
			}
			ss, err := NewSampledSession(sess, v, d, params, rng, mode, SampledPolicy{}, 2)
			if err != nil {
				t.Fatal(err)
			}
			var seq []int
			for len(seq) < 3 {
				// Pass budget >= 12 so SampledPolicy.Allow permits drafting.
				cyc, err := ss.Next(12)
				if err != nil {
					t.Fatal(err)
				}
				if cyc.Drafted {
					drafted++
					accepted += cyc.Accepted
					if cyc.Accepted < 2 {
						rejected++
					}
				}
				seq = append(seq, cyc.Tokens...)
			}
			rng = ss.Random()
			if err := ss.Close(); err != nil {
				t.Fatal(err)
			}
			counts2[seq[0]*3+seq[1]]++
			counts3[seq[0]*9+seq[1]*3+seq[2]]++
		}
		return evalFreqStats(counts2, want2, trials), evalFreqStats(counts3, want3, trials), drafted, accepted, rejected
	}

	t.Run("exact_sampling_preserves_joint_2_and_3_tokens", func(t *testing.T) {
		st2, st3, drafted, accepted, rejected := runMode(t, ExactSampling)
		if drafted < trials || accepted == 0 || rejected == 0 {
			t.Fatalf("speculation was vacuous: drafted=%d accepted=%d rejected=%d", drafted, accepted, rejected)
		}
		if st2.chi2 >= st2.crit || st2.tv >= 0.015 {
			t.Fatalf("joint 2-token distribution failed: %+v", st2)
		}
		if st3.chi2 >= st3.crit || st3.tv >= 0.025 {
			t.Fatalf("joint 3-token distribution failed: %+v", st3)
		}
		t.Logf("ExactSampling (N=%d drafted=%d accepted=%d rejected=%d): joint2(chi2=%.2f/%.2f tv=%.4f se=%.4f) joint3(chi2=%.2f/%.2f tv=%.4f se=%.4f)",
			trials, drafted, accepted, rejected,
			st2.chi2, st2.crit, st2.tv, st2.maxSE,
			st3.chi2, st3.crit, st3.tv, st3.maxSE)
	})

	t.Run("opportunistic_sampling_rejected_by_joint_gate", func(t *testing.T) {
		st2, st3, drafted, accepted, _ := runMode(t, OpportunisticSampling)
		if drafted == 0 || accepted == 0 {
			t.Fatalf("opportunistic control did not draft: drafted=%d accepted=%d", drafted, accepted)
		}
		if st2.chi2 < st2.crit || st3.chi2 < st3.crit {
			t.Fatalf("joint frequency gate failed to catch OpportunisticSampling distortion: joint2=%+v joint3=%+v", st2, st3)
		}
		t.Logf("OpportunisticSampling caught: joint2(chi2=%.1f tv=%.4f) joint3(chi2=%.1f tv=%.4f)",
			st2.chi2, st2.tv, st3.chi2, st3.tv)
	})
}
