package bwprobe

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
)

// Units of a rate.
const (
	BytesPerSecond     = "bytes per second" // read plus written
	ReadBytesPerSecond = "bytes read per second"
	FLOPPerSecond      = "flop per second"
	FMAPerSecond       = "fma per second" // multiply-adds, over all lanes
)

// PerUnit returns what one counted chunk of the work is worth, and the
// unit of its rate.
func PerUnit(work string) (float64, string) {
	switch work {
	case WorkFMA:
		return ChunkFLOPs, FLOPPerSecond
	case WorkStream:
		return ChunkBytes, ReadBytesPerSecond
	case WorkDep:
		return DepChunkFMAs, FMAPerSecond
	}
	return 2 * ChunkBytes, BytesPerSecond
}

// A Measured is one launch of a sample.
type Measured struct {
	Part
	Rate    float64 `json:"rate"`
	Unit    string  `json:"unit"`
	SMsSeen []int   `json:"sms_seen"`
	Chunks  uint64  `json:"chunks"`
	SpanNS  uint64  `json:"span_ns"`

	// BlocksPerSM is, for each SM of SMsSeen, the blocks that ran on it;
	// shape arms only.
	BlocksPerSM []int `json:"blocks_per_sm,omitempty"`

	// ReadBytes and WrittenBytes are the bytes of the counted chunks as
	// the kernel tallied them; write-mix arms only.
	ReadBytes    uint64 `json:"read_bytes,omitempty"`
	WrittenBytes uint64 `json:"written_bytes,omitempty"`
}

// A Sample is one run of an arm: one line of the probe's JSONL output.
type Sample struct {
	Probe       string     `json:"probe"`
	Arm         string     `json:"arm"`
	Kind        string     `json:"kind"`
	Process     int        `json:"process"`
	Rep         int        `json:"rep"` // 0 in the first half of the process's order, 1 in the second
	Order       int        `json:"order"`
	Try         int        `json:"try"`
	Discard     string     `json:"discard,omitempty"`
	WindowNS    uint64     `json:"window_ns"`
	Parts       []Measured `json:"parts,omitempty"`
	Overlap     float64    `json:"overlap,omitempty"`   // share of the window every part was counting
	Fill        string     `json:"fill,omitempty"`      // check arms: what the buffers hold
	Pool        []int      `json:"pool,omitempty"`      // check arms: pool units by index
	HostNS      int64      `json:"host_ns,omitempty"`   // check arms: host wall time from launch to the end of the wait
	DeviceNS    uint64     `json:"device_ns,omitempty"` // check arms: first block start to last block end
	CubinSHA256 string     `json:"cubin_sha256"`
	Driver      string     `json:"driver"`
	Toolkit     string     `json:"toolkit"`
}

// A Log appends samples to a new JSONL file.
type Log struct {
	f     *os.File
	enc   *json.Encoder
	order int
}

// Create creates the file at path. It fails if the file exists.
func Create(path string) (*Log, error) {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return nil, fmt.Errorf("create sample log: %w", err)
	}
	return &Log{f: f, enc: json.NewEncoder(f)}, nil
}

// Write appends s, setting its Order to its position in the file.
func (l *Log) Write(s Sample) error {
	s.Order = l.order
	l.order++
	if err := l.enc.Encode(s); err != nil {
		return fmt.Errorf("write sample: %w", err)
	}
	return nil
}

// Close closes the file.
func (l *Log) Close() error { return l.f.Close() }

// ReadSamples reads JSONL samples from r.
func ReadSamples(r io.Reader) ([]Sample, error) {
	var out []Sample
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var s Sample
		if err := json.Unmarshal(sc.Bytes(), &s); err != nil {
			return nil, fmt.Errorf("sample %d: %w", len(out), err)
		}
		out = append(out, s)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read samples: %w", err)
	}
	return out, nil
}

// A Spread is the median and range of a set of values.
type Spread struct {
	Median float64 `json:"median"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
}

func spread(v []float64) Spread {
	v = slices.Sorted(slices.Values(v))
	n := len(v)
	if n == 0 {
		return Spread{}
	}
	med := v[n/2]
	if n%2 == 0 {
		med = (v[n/2-1] + v[n/2]) / 2
	}
	return Spread{Median: med, Min: v[0], Max: v[n-1]}
}

// perProcess holds, for one arm, the mean over each process's counted
// samples of every part's rate and of the overlap.
type perProcess struct {
	rates    map[int][]float64 // process -> rate of each part
	overlap  map[int]float64
	discards int
	sms      [][]int // per part, the SMs of every counted run
}

func byArm(samples []Sample) (map[string]*perProcess, map[string]Arm, []string) {
	type acc struct {
		sum     []float64
		overlap float64
		n       int
	}
	sums := make(map[string]map[int]*acc)
	arms := make(map[string]Arm)
	discards := make(map[string]int)
	smsSeen := make(map[string][][]int)
	var names []string
	for _, s := range samples {
		if _, ok := arms[s.Arm]; !ok {
			a := Arm{Name: s.Arm, Kind: s.Kind}
			for _, m := range s.Parts {
				a.Parts = append(a.Parts, m.Part)
			}
			arms[s.Arm] = a
			names = append(names, s.Arm)
			sums[s.Arm] = make(map[int]*acc)
		}
		if s.Discard != "" {
			discards[s.Arm]++
			continue
		}
		if len(arms[s.Arm].Parts) == 0 {
			a := arms[s.Arm]
			for _, m := range s.Parts {
				a.Parts = append(a.Parts, m.Part)
			}
			arms[s.Arm] = a
		}
		x := sums[s.Arm][s.Process]
		if x == nil {
			x = &acc{sum: make([]float64, len(s.Parts))}
			sums[s.Arm][s.Process] = x
		}
		for i, m := range s.Parts {
			if i < len(x.sum) {
				x.sum[i] += m.Rate
			}
		}
		x.overlap += s.Overlap
		x.n++
		seen := smsSeen[s.Arm]
		for len(seen) < len(s.Parts) {
			seen = append(seen, nil)
		}
		for i, m := range s.Parts {
			seen[i] = append(seen[i], m.SMsSeen...)
		}
		smsSeen[s.Arm] = seen
	}
	out := make(map[string]*perProcess)
	for name, procs := range sums {
		pp := &perProcess{rates: make(map[int][]float64), overlap: make(map[int]float64), discards: discards[name]}
		for _, sms := range smsSeen[name] {
			slices.Sort(sms)
			pp.sms = append(pp.sms, slices.Compact(sms))
		}
		for p, x := range procs {
			r := make([]float64, len(x.sum))
			for i, v := range x.sum {
				r[i] = v / float64(x.n)
			}
			pp.rates[p], pp.overlap[p] = r, x.overlap/float64(x.n)
		}
		out[name] = pp
	}
	return out, arms, names
}

// Reduce turns samples into the measured part of a record: the alone
// arms, the pairs, the streams and the A/A control. A streams total is
// the shares' rates added within each process. A value is a median over processes
// of each process's mean over its counted samples. A pair side's ratio to
// alone is taken within each process, against the alone arm of the same
// work in a green context of the same size; a pair of the same work on
// both sides also gets the ratio of its sum to that work alone on the
// union of the two shares. An arm without counted samples is left out; a
// pair whose alone arm has none has no ratio.
func Reduce(samples []Sample) (alone []Alone, pairs []Pair, streams []Streams, aa AA) {
	pp, arms, names := byArm(samples)
	procs := func(p *perProcess) []int {
		var out []int
		for k := range p.rates {
			out = append(out, k)
		}
		slices.Sort(out)
		return out
	}
	// ratio returns, over the processes that have both, num part i
	// over den part 0.
	ratio := func(num *perProcess, i int, sum bool, den *perProcess) *Spread {
		if den == nil {
			return nil
		}
		var v []float64
		for _, p := range procs(num) {
			d, ok := den.rates[p]
			if !ok || d[0] <= 0 {
				continue
			}
			x := num.rates[p][i]
			if sum {
				x = num.rates[p][0] + num.rates[p][1]
			}
			v = append(v, x/d[0])
		}
		if len(v) == 0 {
			return nil
		}
		s := spread(v)
		return &s
	}
	col := func(p *perProcess, f func(r []float64, proc int) float64) Spread {
		var v []float64
		for _, k := range procs(p) {
			v = append(v, f(p.rates[k], k))
		}
		return spread(v)
	}
	for _, name := range names {
		a, p := arms[name], pp[name]
		if len(p.rates) == 0 {
			continue
		}
		switch a.Kind {
		case KindAlone:
			q := a.Parts[0]
			alone = append(alone, Alone{Work: q.Work, Restrict: q.Restrict, SMs: q.SMs, N: len(p.rates), Discards: p.discards, SMsSeen: p.sms[0],
				Rate: col(p, func(r []float64, _ int) float64 { return r[0] })})
		case KindAA:
			of := AloneName(a.Parts[0])
			if r := ratio(p, 0, false, pp[of]); r != nil {
				aa = AA{Arm: name, Of: of, N: len(p.rates), Ratio: *r}
			}
		case KindPair:
			x := Pair{N: len(p.rates), Discards: p.discards,
				Overlap: col(p, func(_ []float64, k int) float64 { return p.overlap[k] })}
			for i, q := range a.Parts {
				s := Side{Work: q.Work, SMs: q.SMs, SMsSeen: p.sms[i], Rate: col(p, func(r []float64, _ int) float64 { return r[i] })}
				if r := ratio(p, i, false, pp[AloneName(q)]); r != nil {
					s.OfAlone = *r
				}
				if i == 0 {
					x.A = s
				} else {
					x.B = s
				}
			}
			if _, u0 := PerUnit(x.A.Work); u0 == BytesPerSecond {
				if _, u1 := PerUnit(x.B.Work); u1 == BytesPerSecond {
					s := col(p, func(r []float64, _ int) float64 { return r[0] + r[1] })
					x.Sum = &s
				}
			}
			if x.A.Work == x.B.Work {
				union := a.Parts[0]
				union.SMs += a.Parts[1].SMs
				union.Units += a.Parts[1].Units
				x.OfUnion = ratio(p, 0, true, pp[AloneName(union)])
			}
			pairs = append(pairs, x)
		case KindStreams:
			x := Streams{Launches: len(a.Parts), Equal: true, N: len(p.rates), Discards: p.discards,
				Total: col(p, func(r []float64, _ int) float64 {
					sum := 0.0
					for _, v := range r {
						sum += v
					}
					return sum
				}),
				Overlap: col(p, func(_ []float64, k int) float64 { return p.overlap[k] })}
			for i, q := range a.Parts {
				sh := Side{Work: q.Work, SMs: q.SMs, SMsSeen: p.sms[i], Rate: col(p, func(r []float64, _ int) float64 { return r[i] })}
				if r := ratio(p, i, false, pp[AloneName(q)]); r != nil {
					sh.OfAlone = *r
				}
				x.Shares = append(x.Shares, sh)
				x.Equal = x.Equal && q.SMs == a.Parts[0].SMs
			}
			streams = append(streams, x)
		}
	}
	return alone, pairs, streams, aa
}
