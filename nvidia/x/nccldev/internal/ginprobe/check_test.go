package ginprobe

import (
	"errors"
	"slices"
	"strings"
	"testing"
	"time"
)

// run is a simulated two-rank run: the raw metadata words of each rank and
// the destination's readback.
type run struct {
	cfg   Config
	meta  [2][]uint64
	words []uint32
}

// simulate returns the run a correct kernel and a working transport would
// produce for ops: the put lands and raises its signal only if ops has
// OpPut, the data-free signal only if ops has OpSignal.
func simulate(ops Ops) run {
	const n = 64
	r := run{cfg: Config{Ops: ops, Src: 0, Dst: 1, Words: n, Seed: 7, Signal0: 4, BarrierSignals: 2}}
	for rank := range 2 {
		m := make([]uint64, MetaWords)
		m[MetaMagic] = MetaMagicValue
		m[MetaRank], m[MetaNRanks] = uint64(rank), 2
		m[MetaLsaRank], m[MetaLsaSize] = 0, 1
		m[MetaStatus] = StatusBarrier1 | StatusBarrier2
		m[MetaBarSignal0] = 0
		m[MetaBarrier1NS], m[MetaBarrier2NS] = 9000, 8000
		r.meta[rank] = m
	}
	src, dst := r.meta[0], r.meta[1]
	src[MetaStatus] |= StatusSource
	if ops&OpPut != 0 {
		src[MetaStatus] |= StatusPutIssued
		src[MetaPutNS] = 1200
	}
	if ops&OpSignal != 0 {
		src[MetaStatus] |= StatusSignalIssued
		src[MetaSignalNS] = 700
	}
	if ops&OpFlush != 0 {
		src[MetaStatus] |= StatusFlushed
		src[MetaFlushNS] = 3000
	}
	dst[MetaStatus] |= StatusDest | StatusWordsRead
	dst[MetaPutBase], dst[MetaSigBase] = 10, 20
	dst[MetaPutGot], dst[MetaSigGot] = 10, 20
	r.words = make([]uint32, n)
	if ops&OpPut != 0 {
		dst[MetaStatus] |= StatusPutSeen | StatusWaitReturned
		dst[MetaPutGot] = 11
		dst[MetaPutWaitNS] = 5000
		for i := range r.words {
			r.words[i] = Word(r.cfg.Seed, i)
		}
	} else {
		dst[MetaStatus] |= StatusPutTimeout
		dst[MetaPutWaitNS] = 100e6
	}
	if ops&OpSignal != 0 {
		dst[MetaStatus] |= StatusSigSeen
		dst[MetaSigGot] = 21
	} else {
		dst[MetaStatus] |= StatusSigTimeout
	}
	return r
}

func (r run) evaluate(t *testing.T) (Result, error) {
	t.Helper()
	var metas []Meta
	for _, w := range r.meta {
		m, err := DecodeMeta(w)
		if err != nil {
			return Result{}, err
		}
		metas = append(metas, m)
	}
	return Evaluate(r.cfg, metas, r.words)
}

func TestEvaluateCorrectRuns(t *testing.T) {
	for _, tt := range []struct {
		ops     Ops
		outcome Outcome
		control bool
	}{
		{OpsAll, OutcomeDelivered, false},
		{OpPut, OutcomeDelivered, false},
		{OpPut | OpFlush, OutcomeDelivered, false},
		{OpsAll &^ OpPut, OutcomeTimedOut, true},
		{OpSignal, OutcomeTimedOut, true},
		{0, OutcomeTimedOut, true},
	} {
		r, err := simulate(tt.ops).evaluate(t)
		if err != nil {
			t.Fatalf("%v: %v", tt.ops, err)
		}
		if r.Outcome != tt.outcome {
			t.Errorf("%v: outcome %v, want %v", tt.ops, r.Outcome, tt.outcome)
		}
		pos, ctl := r.Err(), r.ControlErr()
		if tt.control {
			if ctl != nil {
				t.Errorf("%v: ControlErr = %v, want nil", tt.ops, ctl)
			}
			if pos == nil {
				t.Errorf("%v: Err = nil for a control", tt.ops)
			}
		} else {
			if pos != nil {
				t.Errorf("%v: Err = %v, want nil", tt.ops, pos)
			}
			if ctl == nil {
				t.Errorf("%v: ControlErr = nil for a delivered put", tt.ops)
			}
		}
		if r.Problems != nil {
			t.Errorf("%v: problems %q", tt.ops, r.Problems)
		}
	}
	r, _ := simulate(OpsAll).evaluate(t)
	if r.Put != 1200*time.Nanosecond || r.Flush != 3000*time.Nanosecond || r.PutWait != 5000*time.Nanosecond || r.Barrier1 != 9000*time.Nanosecond {
		t.Errorf("timings put %v flush %v wait %v barrier %v", r.Put, r.Flush, r.PutWait, r.Barrier1)
	}
}

// TestEvaluateMutations plants one defect at a time into a correct run and
// requires the checker to report it, with the message that names it.
func TestEvaluateMutations(t *testing.T) {
	for _, tt := range []struct {
		name    string
		ops     Ops
		mutate  func(*run)
		outcome Outcome // 0: not checked
		want    string  // substring of the error
		control bool    // judge with ControlErr instead of Err
	}{
		{
			name:    "one wrong word",
			ops:     OpsAll,
			mutate:  func(r *run) { r.words[17] ^= 1 },
			outcome: OutcomeCorrupt,
			want:    "1 of 64 words differ (word 17 = 0x80070010, want 0x80070011)",
		},
		{
			name:    "stale pattern from another seed",
			ops:     OpsAll,
			mutate:  func(r *run) { r.cfg.Seed = 8 },
			outcome: OutcomeCorrupt,
			want:    "64 of 64 words differ",
		},
		{
			name: "missing put signal",
			ops:  OpsAll,
			mutate: func(r *run) {
				r.meta[1][MetaStatus] &^= StatusPutSeen | StatusWaitReturned
				r.meta[1][MetaStatus] |= StatusPutTimeout
				r.meta[1][MetaPutGot] = 10
			},
			outcome: OutcomeDataWithoutSignal,
			want:    "landed but the put signal did not rise",
		},
		{
			name: "nothing arrived",
			ops:  OpsAll,
			mutate: func(r *run) {
				r.meta[1][MetaStatus] &^= StatusPutSeen | StatusWaitReturned
				r.meta[1][MetaStatus] |= StatusPutTimeout
				clear(r.words)
			},
			outcome: OutcomeTimedOut,
			want:    "put signal did not rise; 64 of 64 words differ",
		},
		{
			name: "half arrived",
			ops:  OpsAll,
			mutate: func(r *run) {
				r.meta[1][MetaStatus] &^= StatusPutSeen | StatusWaitReturned
				r.meta[1][MetaStatus] |= StatusPutTimeout
				clear(r.words[32:])
			},
			outcome: OutcomePartial,
			want:    "32 of 64 words differ",
		},
		{
			name:   "data-free signal missing",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[1][MetaStatus] = r.meta[1][MetaStatus]&^StatusSigSeen | StatusSigTimeout },
			want:   "data-free signal did not rise",
		},
		{
			name:   "signal rose twice",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[1][MetaPutGot] = 12 },
			want:   "put signal rose by 2, want 1",
		},
		{
			name:   "wait did not return",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[1][MetaStatus] &^= StatusWaitReturned },
			want:   "ncclGinWaitSignal did not return",
		},
		{
			name:   "kernel ignored ops and skipped the put",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[0][MetaStatus] &^= StatusPutIssued },
			want:   "source issued put: false, want true",
		},
		{
			name:   "peer in the LSA team",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[0][MetaLsaSize] = 2 },
			want:   "LSA would carry this",
		},
		{
			name:   "second barrier missing",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[0][MetaStatus] &^= StatusBarrier2 },
			want:   "rank 0 did not complete both GIN barriers",
		},
		{
			name:   "roles swapped",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[0][MetaStatus] |= StatusDest },
			want:   "rank 0 roles source=true destination=true",
		},
		{
			name:   "rank reports wrong size",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[1][MetaNRanks] = 3 },
			want:   "rank 1 reported rank 1 of 3",
		},
		{
			name:   "probe signals alias barrier signals",
			ops:    OpsAll,
			mutate: func(r *run) { r.cfg.Signal0 = 1 },
			want:   "overlap barrier signals [0, 2)",
		},
		{
			name:   "readback skipped",
			ops:    OpsAll,
			mutate: func(r *run) { r.meta[1][MetaStatus] &^= StatusWordsRead },
			want:   "destination did not read its window region",
		},
		{
			name: "both seen and timed out",
			ops:  OpsAll,
			mutate: func(r *run) {
				r.meta[1][MetaStatus] |= StatusPutTimeout
			},
			want: "put signal seen=true and timed out=true",
		},
		{
			name: "control: put signal rose without a put",
			ops:  OpsAll &^ OpPut,
			mutate: func(r *run) {
				r.meta[1][MetaStatus] = r.meta[1][MetaStatus]&^StatusPutTimeout | StatusPutSeen | StatusWaitReturned
				r.meta[1][MetaPutGot] = 11
			},
			control: true,
			want:    "put signal rose without a put",
		},
		{
			name: "control: pattern present without a put",
			ops:  OpsAll &^ OpPut,
			mutate: func(r *run) {
				for i := range r.words {
					r.words[i] = Word(r.cfg.Seed, i)
				}
			},
			control: true,
			outcome: OutcomeDataWithoutSignal,
			want:    "64 of 64 words matched without a put",
		},
		{
			name:    "control: one word present",
			ops:     OpsAll &^ OpPut,
			mutate:  func(r *run) { r.words[5] = Word(r.cfg.Seed, 5) },
			control: true,
			outcome: OutcomePartial,
			want:    "1 of 64 words matched without a put",
		},
		{
			name:    "control: destination deaf",
			ops:     OpsAll &^ OpPut,
			mutate:  func(r *run) { r.meta[1][MetaStatus] = r.meta[1][MetaStatus]&^StatusSigSeen | StatusSigTimeout },
			control: true,
			want:    "destination's silence shows nothing",
		},
		{
			name:    "control: kernel issued the put anyway",
			ops:     OpsAll &^ OpPut,
			mutate:  func(r *run) { r.meta[0][MetaStatus] |= StatusPutIssued },
			control: true,
			want:    "source issued put: true, want false",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := simulate(tt.ops)
			tt.mutate(&r)
			res, err := r.evaluate(t)
			if err != nil {
				t.Fatal(err)
			}
			if tt.outcome != 0 && res.Outcome != tt.outcome {
				t.Errorf("outcome %v, want %v", res.Outcome, tt.outcome)
			}
			judge := res.Err
			if tt.control {
				judge = res.ControlErr
			}
			got := judge()
			if got == nil {
				t.Fatalf("planted defect not reported (result %+v)", res)
			}
			if !strings.Contains(got.Error(), tt.want) {
				t.Errorf("error %q does not contain %q", got, tt.want)
			}
		})
	}
}

func TestDecodeMeta(t *testing.T) {
	good := simulate(OpsAll).meta[1]
	if _, err := DecodeMeta(good); err != nil {
		t.Fatalf("valid metadata: %v", err)
	}
	for _, tt := range []struct {
		name string
		w    func() []uint64
		want string
	}{
		{"short", func() []uint64 { return good[:MetaWords-1] }, "17 metadata words"},
		{"no magic", func() []uint64 { w := append([]uint64(nil), good...); w[MetaMagic] = 0; return w }, "kernel did not finish"},
		{"unknown status", func() []uint64 { w := append([]uint64(nil), good...); w[MetaStatus] |= 1 << 20; return w }, "unknown status bits"},
	} {
		_, err := DecodeMeta(tt.w())
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: %v, want error containing %q", tt.name, err, tt.want)
		}
	}
}

func TestEvaluateArguments(t *testing.T) {
	r := simulate(OpsAll)
	var metas []Meta
	for _, w := range r.meta {
		m, _ := DecodeMeta(w)
		metas = append(metas, m)
	}
	for _, tt := range []struct {
		name  string
		cfg   func(Config) Config
		words []uint32
	}{
		{"same rank", func(c Config) Config { c.Dst = 0; return c }, r.words},
		{"rank out of range", func(c Config) Config { c.Dst = 2; return c }, r.words},
		{"short readback", func(c Config) Config { return c }, r.words[:10]},
	} {
		if _, err := Evaluate(tt.cfg(r.cfg), metas, tt.words); err == nil {
			t.Errorf("%s: Evaluate succeeded", tt.name)
		}
	}
}

func TestErrLSA(t *testing.T) {
	r := simulate(OpsAll)
	r.meta[0][MetaLsaSize] = 2
	res, _ := r.evaluate(t)
	if err := res.Err(); !errors.Is(err, ErrLSA) {
		t.Errorf("Err = %v, want ErrLSA", err)
	}
}

func TestCountMismatches(t *testing.T) {
	words := []uint32{Word(3, 0), 0, Word(3, 2), Word(4, 3)}
	if n, first := CountMismatches(3, words); n != 2 || first != 1 {
		t.Errorf("CountMismatches = %d, %d, want 2, 1", n, first)
	}
	if n, first := CountMismatches(3, words[:1]); n != 0 || first != -1 {
		t.Errorf("CountMismatches = %d, %d, want 0, -1", n, first)
	}
}

func TestMedian(t *testing.T) {
	for _, tt := range []struct {
		in   []time.Duration
		want time.Duration
	}{
		{nil, 0},
		{[]time.Duration{5}, 5},
		{[]time.Duration{9, 1, 5}, 5},
		{[]time.Duration{4, 1, 3, 2}, 2},
		{[]time.Duration{1, 1000000, 2}, 2}, // one outlier does not move it
	} {
		in := append([]time.Duration(nil), tt.in...)
		if got := Median(tt.in); got != tt.want {
			t.Errorf("Median(%v) = %v, want %v", tt.in, got, tt.want)
		}
		for i := range in {
			if in[i] != tt.in[i] {
				t.Errorf("Median reordered its input")
			}
		}
	}
}

func TestOutcomeString(t *testing.T) {
	seen := make(map[string]bool)
	for o := OutcomeDelivered; o <= OutcomeTimedOut; o++ {
		s := o.String()
		if seen[s] || strings.HasPrefix(s, "Outcome(") {
			t.Errorf("outcome %d: string %q not distinct", o, s)
		}
		seen[s] = true
	}
}

// TestEvaluateAcrossHosts judges a four-rank run on two hosts of two GPUs:
// ranks 0 and 1 form one LSA team, 2 and 3 the other. Rank 0's put to
// rank 2 is off LSA though both teams have two ranks; a put to rank 1 is
// not.
func TestEvaluateAcrossHosts(t *testing.T) {
	sim := simulate(OpsAll)
	evaluate := func(dst int) Result {
		t.Helper()
		cfg := sim.cfg
		cfg.Dst, cfg.BarrierSignals = dst, 4
		var metas []Meta
		for rank := range 4 {
			var w []uint64
			switch rank {
			case cfg.Src:
				w = slices.Clone(sim.meta[0])
			case dst:
				w = slices.Clone(sim.meta[1])
			default:
				w = make([]uint64, MetaWords)
				w[MetaMagic], w[MetaStatus] = MetaMagicValue, StatusBarrier1|StatusBarrier2
			}
			w[MetaRank], w[MetaNRanks] = uint64(rank), 4
			w[MetaLsaRank], w[MetaLsaSize] = uint64(rank%2), 2
			m, err := DecodeMeta(w)
			if err != nil {
				t.Fatal(err)
			}
			metas = append(metas, m)
		}
		r, err := Evaluate(cfg, metas, sim.words)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	if r := evaluate(2); r.PeerInLsa || r.Err() != nil {
		t.Errorf("rank 0 -> 2: PeerInLsa %t, Err %v; want false, nil", r.PeerInLsa, r.Err())
	}
	if r := evaluate(1); !r.PeerInLsa || !errors.Is(r.Err(), ErrLSA) {
		t.Errorf("rank 0 -> 1: PeerInLsa %t, Err %v; want true, ErrLSA", r.PeerInLsa, r.Err())
	}
}

func TestMetaInLsa(t *testing.T) {
	for _, tt := range []struct {
		name                   string
		rank, lsaRank, lsaSize int
		peer                   int
		want                   bool
	}{
		{"alone", 0, 0, 1, 1, false},
		{"alone, peer below", 1, 0, 1, 0, false},
		{"pair", 0, 0, 2, 1, true},
		{"second team", 2, 0, 2, 3, true},
		{"other team", 2, 0, 2, 1, false},
		{"empty team", 0, 0, 0, 1, true},
		{"lsa rank outside team", 0, 1, 1, 5, true},
	} {
		m := Meta{Rank: tt.rank, LsaRank: tt.lsaRank, LsaSize: tt.lsaSize}
		if got := m.inLsa(tt.peer); got != tt.want {
			t.Errorf("%s: inLsa(%d) = %t, want %t", tt.name, tt.peer, got, tt.want)
		}
	}
}
