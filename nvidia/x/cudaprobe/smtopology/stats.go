package smtopology

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
)

// Arms of a pair, for [Sample.Kind].
const (
	ArmNull       = "null"       // the interferer runs a register-only loop
	ArmInterfered = "interfered" // the interferer uses the resource
	ArmNull2      = "null2"      // the null arm again
)

// A Sample is one launch: one line of the probe's JSONL output. The first
// fields are the ones every probe of the campaign writes; NS is device
// time.
type Sample struct {
	Probe       string  `json:"probe"`
	Arm         string  `json:"arm"`  // Level + "/" + Kind
	Null        bool    `json:"null"` // Kind is ArmNull2
	Sample      int     `json:"sample"`
	Order       int     `json:"order"`
	NS          float64 `json:"ns"` // 0 when the launch was discarded
	Unit        string  `json:"unit"`
	Units       int     `json:"units"` // how many units the sweep ranges over: the device's SMs
	CodeBytes   int     `json:"code_bytes"`
	CubinSHA256 string  `json:"cubin_sha256"`
	Driver      string  `json:"driver"`
	Toolkit     string  `json:"toolkit"`
	Note        string  `json:"note"`

	Level      string `json:"level"`           // such as "icache-100+100" or "l2"
	Footprint  int    `json:"footprint_bytes"` // code bytes of the two blocks, or bytes the interferer streams
	Stage      string `json:"stage"`           // "rows", "confirm" or "limit"
	Process    int    `json:"process"`         // which fresh process launched it
	Victim     int    `json:"victim"`
	Interferer int    `json:"interferer"`
	Kind       string `json:"kind"`
	Discard    string `json:"discard,omitempty"` // why the launch does not count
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

// A Cell is what was measured for one pair: over the N processes in which
// all three arms counted, the ratio of the victim's time interfered to
// its time in the null arm, the same ratio for the second null arm, and
// the victim's time in the null arm and interfered.
type Cell struct {
	N            int
	Ratio        Spread // interfered / null
	Null         Spread // null2 / null
	NullNS       float64
	InterferedNS float64
}

// A Matrix is the coupling measured at one level: a cell per pair that
// was measured, and the launches behind them. Its pairs index units, of
// which there are Units; the units of this package's probe are the SMs of
// one device, but nothing in a Matrix or in the functions over it depends
// on what a unit is.
type Matrix struct {
	Units    int
	Cells    map[Pair]Cell
	Launches int            // every launch made, discarded ones included
	Discards map[string]int // discarded launches by reason
}

// Reduce collects the samples of one level into a matrix.
func Reduce(samples []Sample, level string) Matrix {
	m := Matrix{Cells: make(map[Pair]Cell), Discards: make(map[string]int)}
	type key struct {
		p       Pair
		stage   string
		process int
	}
	arms := make(map[key]map[string]float64)
	for _, s := range samples {
		if s.Level != level {
			continue
		}
		m.Units = s.Units
		m.Launches++
		if s.Discard != "" {
			m.Discards[s.Discard]++
			continue
		}
		k := key{Pair{s.Victim, s.Interferer}, s.Stage, s.Process}
		if arms[k] == nil {
			arms[k] = make(map[string]float64)
		}
		arms[k][s.Kind] = s.NS
	}
	type series struct{ ratio, null, nullNS, ns []float64 }
	by := make(map[Pair]*series)
	for k, a := range arms {
		null, x, null2 := a[ArmNull], a[ArmInterfered], a[ArmNull2]
		if null <= 0 || x <= 0 || null2 <= 0 {
			continue
		}
		s := by[k.p]
		if s == nil {
			s = new(series)
			by[k.p] = s
		}
		s.ratio = append(s.ratio, x/null)
		s.null = append(s.null, null2/null)
		s.nullNS = append(s.nullNS, null)
		s.ns = append(s.ns, x)
	}
	for p, s := range by {
		m.Cells[p] = Cell{N: len(s.ratio), Ratio: spread(s.ratio), Null: spread(s.null), NullNS: spread(s.nullNS).Median, InterferedNS: spread(s.ns).Median}
	}
	return m
}

// PerUnit returns, for each unit that was a victim at the level, the
// spread of its time in the given arm over every launch that counted,
// controls excluded, in unit order.
func PerUnit(samples []Sample, level, kind string) []UnitValue {
	by := make(map[int][]float64)
	units := 0
	for _, s := range samples {
		if s.Level == level && s.Kind == kind && s.Discard == "" && s.Victim != s.Interferer {
			by[s.Victim] = append(by[s.Victim], s.NS)
			units = s.Units
		}
	}
	var out []UnitValue
	for u := range units {
		if v := by[u]; len(v) > 0 {
			out = append(out, UnitValue{Unit: u, N: len(v), Spread: spread(v)})
		}
	}
	return out
}

// Pairs returns the pairs of m that were measured, in order.
func (m Matrix) Pairs() []Pair {
	out := make([]Pair, 0, len(m.Cells))
	for p := range m.Cells {
		out = append(out, p)
	}
	slices.SortFunc(out, func(a, b Pair) int {
		if a.Victim != b.Victim {
			return a.Victim - b.Victim
		}
		return a.Interferer - b.Interferer
	})
	return out
}

// ThresholdFactor is how many null spreads a ratio must lie above 1 for
// its pair to count as coupled.
const ThresholdFactor = 3

// ThresholdRule states how [Matrix.Threshold] derives the threshold.
const ThresholdRule = "1 + 3 * max over measured pairs of |median over processes of victim(null2)/victim(null) - 1|"

// Threshold returns the null spread of m, the largest distance from 1 of
// any pair's median null2/null ratio, and the threshold derived from it:
// a pair is coupled only if its median interfered/null ratio exceeds
// 1 + [ThresholdFactor] spreads.
func (m Matrix) Threshold() (nullSpread, threshold float64) {
	for _, c := range m.Cells {
		nullSpread = max(nullSpread, math.Abs(c.Null.Median-1))
	}
	return nullSpread, 1 + ThresholdFactor*nullSpread
}

// Coupled returns the pairs of m, controls excluded, whose ratio exceeds
// threshold, in order.
func (m Matrix) Coupled(threshold float64) []Pair {
	var out []Pair
	for _, p := range m.Pairs() {
		if !p.Control() && m.Cells[p].Ratio.Median > threshold {
			out = append(out, p)
		}
	}
	return out
}

// Sets returns the sets of two or more units the coupled pairs connect,
// each in increasing order, ordered by their first member. A pair couples
// its two units whichever was the victim. No pairs yield no sets.
//
// The sets are connected components: a chain, A coupled to B and B to C,
// yields the one set {A, B, C} whether or not A and C are coupled.
// [Summarize] counts the sets that are not coupled throughout.
func Sets(units int, coupled []Pair) [][]int {
	parent := make([]int, units)
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		if parent[i] != i {
			parent[i] = find(parent[i])
		}
		return parent[i]
	}
	for _, p := range coupled {
		if a, b := find(p.Victim), find(p.Interferer); a != b {
			parent[max(a, b)] = min(a, b)
		}
	}
	members := make(map[int][]int)
	for u := range units {
		r := find(u)
		members[r] = append(members[r], u)
	}
	var out [][]int
	for sm := range units {
		if s := members[sm]; len(s) > 1 {
			out = append(out, s)
		}
	}
	return out
}

// Nested returns the pairs of units that are coupled more strongly to each
// other than to anything else in their set: for each of the two as
// victim, the other is the coupled interferer with the highest ratio, and
// that ratio exceeds the victim's next highest by more than the threshold
// factor. A victim with a single coupled interferer has no next highest
// and contributes nothing: its set is already the pair. Nested finds
// pairs only, not larger sets within sets.
func Nested(m Matrix, threshold float64) [][]int {
	best := make(map[int]int)
	rows := make(map[int][]Pair)
	for _, p := range m.Coupled(threshold) {
		rows[p.Victim] = append(rows[p.Victim], p)
	}
	for v, row := range rows {
		if len(row) < 2 {
			continue
		}
		slices.SortFunc(row, func(a, b Pair) int {
			return cmpFloat(m.Cells[b].Ratio.Median, m.Cells[a].Ratio.Median)
		})
		if m.Cells[row[0]].Ratio.Median > threshold*m.Cells[row[1]].Ratio.Median {
			best[v] = row[0].Interferer
		}
	}
	var out [][]int
	for sm := range m.Units {
		if j, ok := best[sm]; ok && j > sm {
			if i, ok := best[j]; ok && i == sm {
				out = append(out, []int{sm, j})
			}
		}
	}
	return out
}

func cmpFloat(a, b float64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}
