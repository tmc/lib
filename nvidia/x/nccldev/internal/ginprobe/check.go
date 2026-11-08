package ginprobe

import (
	"errors"
	"fmt"
	"slices"
	"time"
)

// Meta is one rank's decoded metadata.
type Meta struct {
	Rank, NRanks     int
	LsaRank, LsaSize int
	Status           uint64
	// PutBase and PutGot are signal Signal0 before the first barrier and
	// when the destination stopped waiting; SigBase and SigGot the same
	// for Signal0+1. Only the destination records them.
	PutBase, PutGot uint64
	SigBase, SigGot uint64
	// Device-timed intervals, from %globaltimer.
	Barrier1, Put, Signal, Flush time.Duration
	PutWait, SigWait, Barrier2   time.Duration
	// BarrierSignal0 is the first signal of the world GIN barrier.
	BarrierSignal0 uint64
}

// DecodeMeta decodes the [MetaWords] words a rank wrote.
func DecodeMeta(w []uint64) (Meta, error) {
	if len(w) != MetaWords {
		return Meta{}, fmt.Errorf("ginprobe: %d metadata words, want %d", len(w), MetaWords)
	}
	if w[MetaMagic] != MetaMagicValue {
		return Meta{}, fmt.Errorf("ginprobe: metadata magic %#x, want %#x: kernel did not finish", w[MetaMagic], uint64(MetaMagicValue))
	}
	if w[MetaStatus] >= statusKnownBitsLimit {
		return Meta{}, fmt.Errorf("ginprobe: unknown status bits %#x", w[MetaStatus])
	}
	ns := func(i int) time.Duration { return time.Duration(w[i]) }
	return Meta{
		Rank:           int(w[MetaRank]),
		NRanks:         int(w[MetaNRanks]),
		LsaRank:        int(w[MetaLsaRank]),
		LsaSize:        int(w[MetaLsaSize]),
		Status:         w[MetaStatus],
		PutBase:        w[MetaPutBase],
		PutGot:         w[MetaPutGot],
		SigBase:        w[MetaSigBase],
		SigGot:         w[MetaSigGot],
		Barrier1:       ns(MetaBarrier1NS),
		Put:            ns(MetaPutNS),
		Signal:         ns(MetaSignalNS),
		Flush:          ns(MetaFlushNS),
		PutWait:        ns(MetaPutWaitNS),
		SigWait:        ns(MetaSigWaitNS),
		Barrier2:       ns(MetaBarrier2NS),
		BarrierSignal0: w[MetaBarSignal0],
	}, nil
}

func (m Meta) has(bit uint64) bool { return m.Status&bit != 0 }

// An Outcome classifies what the destination saw of the put.
type Outcome int

const (
	// OutcomeDelivered: the put signal rose and every word matched.
	OutcomeDelivered Outcome = iota + 1
	// OutcomeCorrupt: the put signal rose but some word did not match.
	OutcomeCorrupt
	// OutcomeDataWithoutSignal: every word matched but the put signal
	// did not rise before the deadline.
	OutcomeDataWithoutSignal
	// OutcomePartial: the put signal did not rise and some, not all,
	// words matched.
	OutcomePartial
	// OutcomeTimedOut: the put signal did not rise and no word matched.
	OutcomeTimedOut
)

func (o Outcome) String() string {
	switch o {
	case OutcomeDelivered:
		return "delivered"
	case OutcomeCorrupt:
		return "signal-with-wrong-data"
	case OutcomeDataWithoutSignal:
		return "data-without-signal"
	case OutcomePartial:
		return "partial-data-without-signal"
	case OutcomeTimedOut:
		return "signal-timeout-no-data"
	}
	return fmt.Sprintf("Outcome(%d)", int(o))
}

// MarshalText implements encoding.TextMarshaler.
func (o Outcome) MarshalText() ([]byte, error) { return []byte(o.String()), nil }

// A Config is what a run asked the kernel to do.
type Config struct {
	Ops      Ops
	Src, Dst int
	Words    int
	Seed     uint32
	Signal0  uint64
	// BarrierSignals is the number of signals the world GIN barrier
	// uses (barrier count times world size); with Signal0 it lets
	// Evaluate refuse a run whose probe signals alias the barrier's.
	BarrierSignals int
}

// A Result is the judged output of one run.
type Result struct {
	Ops        Ops
	Outcome    Outcome
	Mismatches int // words of the readback that differ from the pattern
	Words      int
	// FirstBad is the index of the first mismatched word, or -1.
	FirstBad      int
	FirstGot      uint32
	FirstWant     uint32
	PutSignalSeen bool
	PutTimedOut   bool
	SignalSeen    bool // the data-free signal on Signal0+1 rose
	SignalTimeout bool
	LsaSize       int // the source's LSA team size
	// PeerInLsa reports that the destination is in the source's LSA
	// team, or the source in the destination's, as the ranks reported
	// them. An LSA team is consecutive world ranks.
	PeerInLsa bool
	// Problems are failures of the run itself, independent of Ops:
	// a kernel that ignored Ops, a missing barrier, aliased signals.
	Problems []string
	// Device-timed intervals: Put, Signal and Flush on the source;
	// PutWait and SigWait on the destination; barriers on the source.
	Put, Signal, Flush, PutWait, SigWait, Barrier1, Barrier2 time.Duration
}

// CountMismatches returns how many of words differ from the pattern of
// seed, and the first index that does, or -1.
func CountMismatches(seed uint32, words []uint32) (n, first int) {
	first = -1
	for i, w := range words {
		if w != Word(seed, i) {
			n++
			if first < 0 {
				first = i
			}
		}
	}
	return n, first
}

// Evaluate judges a run from every rank's metadata, indexed by world rank,
// and the destination's readback of its window region.
func Evaluate(cfg Config, metas []Meta, words []uint32) (Result, error) {
	if cfg.Src < 0 || cfg.Src >= len(metas) || cfg.Dst < 0 || cfg.Dst >= len(metas) || cfg.Src == cfg.Dst {
		return Result{}, fmt.Errorf("ginprobe: source %d and destination %d not distinct ranks of %d", cfg.Src, cfg.Dst, len(metas))
	}
	if len(words) != cfg.Words {
		return Result{}, fmt.Errorf("ginprobe: readback has %d words, want %d", len(words), cfg.Words)
	}
	src, dst := metas[cfg.Src], metas[cfg.Dst]
	r := Result{Ops: cfg.Ops, Words: cfg.Words, LsaSize: src.LsaSize, FirstBad: -1}
	r.PeerInLsa = src.inLsa(cfg.Dst) || dst.inLsa(cfg.Src)
	problem := func(format string, args ...any) { r.Problems = append(r.Problems, fmt.Sprintf(format, args...)) }

	for i, m := range metas {
		if m.Rank != i || m.NRanks != len(metas) {
			problem("rank %d reported rank %d of %d", i, m.Rank, m.NRanks)
		}
		if !m.has(StatusBarrier1) || !m.has(StatusBarrier2) {
			problem("rank %d did not complete both GIN barriers (status %#x)", i, m.Status)
		}
		if m.has(StatusInvalidRole) {
			problem("rank %d rejected source %d and destination %d", i, cfg.Src, cfg.Dst)
		}
		wantSrc, wantDst := i == cfg.Src, i == cfg.Dst
		if m.has(StatusSource) != wantSrc || m.has(StatusDest) != wantDst {
			problem("rank %d roles source=%t destination=%t, want %t, %t", i, m.has(StatusSource), m.has(StatusDest), wantSrc, wantDst)
		}
	}
	for _, c := range []struct {
		op  Ops
		bit uint64
	}{{OpPut, StatusPutIssued}, {OpSignal, StatusSignalIssued}, {OpFlush, StatusFlushed}} {
		if want := cfg.Ops&c.op != 0; src.has(c.bit) != want {
			problem("source issued %v: %t, want %t", c.op, src.has(c.bit), want)
		}
	}
	if !dst.has(StatusWordsRead) {
		problem("destination did not read its window region")
	}
	if cfg.BarrierSignals > 0 {
		lo, hi := dst.BarrierSignal0, dst.BarrierSignal0+uint64(cfg.BarrierSignals)
		if cfg.Signal0 < hi && cfg.Signal0+2 > lo {
			problem("probe signals [%d, %d) overlap barrier signals [%d, %d)", cfg.Signal0, cfg.Signal0+2, lo, hi)
		}
	}

	r.PutSignalSeen, r.PutTimedOut = dst.has(StatusPutSeen), dst.has(StatusPutTimeout)
	r.SignalSeen, r.SignalTimeout = dst.has(StatusSigSeen), dst.has(StatusSigTimeout)
	if r.PutSignalSeen == r.PutTimedOut {
		problem("put signal seen=%t and timed out=%t", r.PutSignalSeen, r.PutTimedOut)
	}
	if r.SignalSeen == r.SignalTimeout {
		problem("data-free signal seen=%t and timed out=%t", r.SignalSeen, r.SignalTimeout)
	}
	if r.PutSignalSeen && !dst.has(StatusWaitReturned) {
		problem("put signal seen but ncclGinWaitSignal did not return")
	}
	if r.PutSignalSeen && dst.PutGot-dst.PutBase != 1 {
		problem("put signal rose by %d, want 1", dst.PutGot-dst.PutBase)
	}
	if r.SignalSeen && dst.SigGot-dst.SigBase != 1 {
		problem("data-free signal rose by %d, want 1", dst.SigGot-dst.SigBase)
	}

	r.Mismatches, r.FirstBad = CountMismatches(cfg.Seed, words)
	if r.FirstBad >= 0 {
		r.FirstGot, r.FirstWant = words[r.FirstBad], Word(cfg.Seed, r.FirstBad)
	}
	switch {
	case r.PutSignalSeen && r.Mismatches == 0:
		r.Outcome = OutcomeDelivered
	case r.PutSignalSeen:
		r.Outcome = OutcomeCorrupt
	case r.Mismatches == 0:
		r.Outcome = OutcomeDataWithoutSignal
	case r.Mismatches < r.Words:
		r.Outcome = OutcomePartial
	default:
		r.Outcome = OutcomeTimedOut
	}
	r.Put, r.Signal, r.Flush = src.Put, src.Signal, src.Flush
	r.PutWait, r.SigWait = dst.PutWait, dst.SigWait
	r.Barrier1, r.Barrier2 = src.Barrier1, src.Barrier2
	return r, nil
}

// ErrLSA reports a destination inside the source's LSA team: NCCL would
// serve its window by load/store, so the run cannot show GIN executed.
var ErrLSA = errors.New("ginprobe: LSA would carry this; GIN not exercised")

func (r Result) common() []error {
	var errs []error
	for _, p := range r.Problems {
		errs = append(errs, errors.New("ginprobe: "+p))
	}
	if r.PeerInLsa {
		errs = append(errs, fmt.Errorf("source and destination share an LSA team (source's has %d ranks): %w", r.LsaSize, ErrLSA))
	}
	return errs
}

// inLsa reports whether world rank peer is in m's LSA team, which holds
// the LsaSize consecutive world ranks starting at Rank-LsaRank. A team
// that does not contain m itself contains every peer: the report is
// corrupt, and the run must not count as off LSA.
func (m Meta) inLsa(peer int) bool {
	if m.LsaSize < 1 || m.LsaRank < 0 || m.LsaRank >= m.LsaSize {
		return true
	}
	lo := m.Rank - m.LsaRank
	return peer >= lo && peer < lo+m.LsaSize
}

// Err returns nil if the run delivered the put: the put signal rose by one,
// every word matched, every requested operation was issued, and the
// destination was outside the source's LSA team. If [OpSignal] was requested, the data-free
// signal must also have risen.
func (r Result) Err() error {
	errs := r.common()
	if r.Ops&OpPut == 0 {
		errs = append(errs, errors.New("ginprobe: put not requested"))
	}
	switch r.Outcome {
	case OutcomeDelivered:
	case OutcomeCorrupt:
		errs = append(errs, fmt.Errorf("ginprobe: %v: put signal rose but %d of %d words differ (word %d = %#x, want %#x)",
			r.Outcome, r.Mismatches, r.Words, r.FirstBad, r.FirstGot, r.FirstWant))
	case OutcomeDataWithoutSignal:
		errs = append(errs, fmt.Errorf("ginprobe: %v: all %d words landed but the put signal did not rise", r.Outcome, r.Words))
	default:
		errs = append(errs, fmt.Errorf("ginprobe: %v: put signal did not rise; %d of %d words differ (word %d = %#x, want %#x)",
			r.Outcome, r.Mismatches, r.Words, r.FirstBad, r.FirstGot, r.FirstWant))
	}
	if r.Ops&OpSignal != 0 && !r.SignalSeen {
		errs = append(errs, errors.New("ginprobe: data-free signal did not rise"))
	}
	return errors.Join(errs...)
}

// ControlErr returns nil if the run was a valid control: the put was not
// requested, its signal timed out and no word of the pattern landed. If
// [OpSignal] was requested, the data-free signal must still have risen,
// which shows the destination was listening.
func (r Result) ControlErr() error {
	errs := r.common()
	if r.Ops&OpPut != 0 {
		errs = append(errs, errors.New("ginprobe: control requested the put"))
	}
	switch r.Outcome {
	case OutcomeTimedOut:
	case OutcomeDelivered, OutcomeCorrupt:
		errs = append(errs, fmt.Errorf("ginprobe: control: %v: put signal rose without a put", r.Outcome))
	default:
		errs = append(errs, fmt.Errorf("ginprobe: control: %v: %d of %d words matched without a put", r.Outcome, r.Words-r.Mismatches, r.Words))
	}
	if r.Ops&OpSignal != 0 && !r.SignalSeen {
		errs = append(errs, errors.New("ginprobe: control: data-free signal did not rise, so the destination's silence shows nothing"))
	}
	return errors.Join(errs...)
}

// Median returns the median of ds, the lower of the two middle values for
// an even count, or 0 for none.
func Median(ds []time.Duration) time.Duration {
	if len(ds) == 0 {
		return 0
	}
	s := slices.Clone(ds)
	slices.Sort(s)
	return s[(len(s)-1)/2]
}
