package icacheprobe

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// A Sample is one line of a probe's JSONL output. NS is device time.
type Sample struct {
	Probe       string  `json:"probe"`
	Arm         string  `json:"arm"`
	Null        bool    `json:"null"`
	Sample      int     `json:"sample"`
	Order       int     `json:"order"`
	NS          float64 `json:"ns"`
	Unit        string  `json:"unit"`
	SMs         int     `json:"sms"`
	CodeBytes   int     `json:"code_bytes"`
	CubinSHA256 string  `json:"cubin_sha256"`
	Driver      string  `json:"driver"`
	Toolkit     string  `json:"toolkit"`
	Note        string  `json:"note"`
	// SMID and Partner are set by probes that time one SM while one
	// other SM runs something else; a Partner of -1 means none did.
	SMID    *int `json:"smid,omitempty"`
	Partner *int `json:"partner,omitempty"`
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

// Stats summarizes one arm's samples.
type Stats struct {
	N                int
	Median, Min, Max float64
	CV               float64 // standard deviation over mean
}

// Summarize returns the statistics of each arm.
func Summarize(samples []Sample) map[string]Stats {
	by := make(map[string][]float64)
	for _, s := range samples {
		by[s.Arm] = append(by[s.Arm], s.NS)
	}
	out := make(map[string]Stats, len(by))
	for arm, v := range by {
		slices.Sort(v)
		n := len(v)
		med := timing.Median(v)
		var sum, sq float64
		for _, x := range v {
			sum += x
		}
		mean := sum / float64(n)
		for _, x := range v {
			sq += (x - mean) * (x - mean)
		}
		st := Stats{N: n, Median: med, Min: v[0], Max: v[n-1]}
		if n > 1 && mean != 0 {
			st.CV = math.Sqrt(sq/float64(n-1)) / mean
		}
		out[arm] = st
	}
	return out
}

// A Comparison asks how an arm's median relates to the sum of its
// controls' medians, judged against a null arm that repeats NullOf.
type Comparison struct {
	Arm      string
	Controls []string
	Null     string
	NullOf   string
}

// A Result is the outcome of a Comparison.
type Result struct {
	Comparison
	ArmNS, ControlNS float64 // medians; ControlNS is the sum over Controls
	Ratio            float64 // ArmNS / ControlNS
	NullSpread       float64 // the larger of the null arm's offset from NullOf and its own range, relative
	Resolved         bool    // |Ratio-1| > NullSpread
}

// Compare evaluates each comparison over the samples.
func Compare(samples []Sample, cmps []Comparison) ([]Result, error) {
	st := Summarize(samples)
	get := func(arm string) (Stats, error) {
		s, ok := st[arm]
		if !ok || s.Median == 0 {
			return s, fmt.Errorf("no samples for arm %q", arm)
		}
		return s, nil
	}
	var out []Result
	for _, c := range cmps {
		r := Result{Comparison: c}
		a, err := get(c.Arm)
		if err != nil {
			return nil, err
		}
		r.ArmNS = a.Median
		for _, name := range c.Controls {
			s, err := get(name)
			if err != nil {
				return nil, err
			}
			r.ControlNS += s.Median
		}
		null, err := get(c.Null)
		if err != nil {
			return nil, err
		}
		of, err := get(c.NullOf)
		if err != nil {
			return nil, err
		}
		r.Ratio = r.ArmNS / r.ControlNS
		r.NullSpread = max(math.Abs(null.Median/of.Median-1), (null.Max-null.Min)/null.Median)
		r.Resolved = math.Abs(r.Ratio-1) > r.NullSpread
		out = append(out, r)
	}
	return out, nil
}

// Report prints every arm's statistics in first-seen order, then the
// comparisons.
func Report(w io.Writer, samples []Sample, cmps []Comparison) error {
	res, err := Compare(samples, cmps)
	if err != nil {
		return err
	}
	st := Summarize(samples)
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "arm\tn\tmedian\tmin\tmax\tcv%\tcode bytes\t")
	seen := make(map[string]bool)
	for _, s := range samples {
		if seen[s.Arm] {
			continue
		}
		seen[s.Arm] = true
		a := st[s.Arm]
		fmt.Fprintf(tw, "%s\t%d\t%.1f\t%.1f\t%.1f\t%.2f\t%d\t\n", s.Arm, a.N, a.Median, a.Min, a.Max, 100*a.CV, s.CodeBytes)
	}
	fmt.Fprintln(tw, "\t\t\t\t\t\t\t")
	fmt.Fprintln(tw, "arm\tcontrol\tarm ns\tcontrol ns\tratio\tnull spread\tverdict\t")
	for _, r := range res {
		verdict := "unresolved"
		if r.Resolved {
			verdict = fmt.Sprintf("%+.1f ns", r.ArmNS-r.ControlNS)
		}
		fmt.Fprintf(tw, "%s\t%s\t%.1f\t%.1f\t%.4f\t%.4f\t%s\t\n", r.Arm, strings.Join(r.Controls, "+"), r.ArmNS, r.ControlNS, r.Ratio, r.NullSpread, verdict)
	}
	return tw.Flush()
}

// Fit returns the least-squares line y = a + b*x through the points and
// the root mean square of its residuals.
func Fit(x, y []float64) (a, b, rms float64) {
	n := float64(len(x))
	var sx, sy, sxx, sxy float64
	for i := range x {
		sx += x[i]
		sy += y[i]
		sxx += x[i] * x[i]
		sxy += x[i] * y[i]
	}
	if d := n*sxx - sx*sx; d != 0 {
		b = (n*sxy - sx*sy) / d
	}
	a = (sy - b*sx) / n
	for i := range x {
		r := y[i] - a - b*x[i]
		rms += r * r
	}
	return a, b, math.Sqrt(rms / n)
}
