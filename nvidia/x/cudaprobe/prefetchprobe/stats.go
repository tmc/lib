package prefetchprobe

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
)

// A Sample is one line of the probe's JSONL output. NS is device time.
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

func median(v []float64) float64 {
	v = slices.Sorted(slices.Values(v))
	n := len(v)
	if n == 0 {
		return 0
	}
	if n%2 == 0 {
		return (v[n/2-1] + v[n/2]) / 2
	}
	return v[n/2]
}

func summarize(v []float64) Stats {
	st := Stats{N: len(v), Median: median(v)}
	if len(v) == 0 {
		return st
	}
	st.Min, st.Max = slices.Min(v), slices.Max(v)
	var sum, sq float64
	for _, x := range v {
		sum += x
	}
	mean := sum / float64(len(v))
	for _, x := range v {
		sq += (x - mean) * (x - mean)
	}
	if len(v) > 1 && mean != 0 {
		st.CV = math.Sqrt(sq/float64(len(v)-1)) / mean
	}
	return st
}

// A Result is one arm's statistics and its comparison with its control.
type Result struct {
	Emit
	Stats
	Ratio float64 // median over the control's median; 0 for a control

	// NullSpread is how far the null arm, which repeats the control,
	// lands from the control, relative to the control's median: the
	// larger of the two medians' difference and the median difference
	// between the two in the same sample.
	NullSpread float64
	Resolved   bool // |Ratio-1| > NullSpread
}

// Compare summarizes the samples of every emit of the arms, in plan
// order, skipping emits with no samples. An arm whose control or null has
// no samples is an error.
func Compare(samples []Sample, arms []Arm) ([]Result, error) {
	by := make(map[string]map[int]float64) // arm, then sample number
	for _, s := range samples {
		if by[s.Arm] == nil {
			by[s.Arm] = make(map[int]float64)
		}
		by[s.Arm][s.Sample] = s.NS
	}
	values := func(arm string) []float64 {
		var v []float64
		for _, x := range by[arm] {
			v = append(v, x)
		}
		return v
	}
	var out []Result
	for _, a := range arms {
		for _, st := range a.Steps {
			for _, e := range st.Emit {
				if len(by[e.Arm]) == 0 {
					continue
				}
				r := Result{Emit: e, Stats: summarize(values(e.Arm))}
				if e.Control == "" {
					out = append(out, r)
					continue
				}
				of := e.NullOf
				if of == "" {
					of = e.Control
				}
				ctl, null, ofm := median(values(e.Control)), median(values(e.Null)), median(values(of))
				if ctl == 0 || null == 0 || ofm == 0 {
					return nil, fmt.Errorf("arm %s: no samples for control %s or null %s", e.Arm, e.Control, e.Null)
				}
				var paired []float64
				for i, x := range by[e.Null] {
					if y, ok := by[of][i]; ok {
						paired = append(paired, math.Abs(x-y))
					}
				}
				r.Ratio = r.Median / ctl
				r.NullSpread = max(math.Abs(null-ofm), median(paired)) / ofm
				r.Resolved = math.Abs(r.Ratio-1) > r.NullSpread
				out = append(out, r)
			}
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no samples match the plan")
	}
	return out, nil
}

// Report prints the statistics of every arm, one table per probe. The
// verdict column is the arm's difference from its control, or
// "unresolved" when that is within the null spread.
func Report(w io.Writer, samples []Sample, arms []Arm) error {
	res, err := Compare(samples, arms)
	if err != nil {
		return err
	}
	slices.SortStableFunc(res, func(a, b Result) int { return strings.Compare(a.Probe, b.Probe) })
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	probe := ""
	for _, r := range res {
		if r.Probe != probe {
			if probe != "" {
				fmt.Fprintln(tw, "\t\t\t\t\t\t\t\t\t\t")
			}
			probe = r.Probe
			fmt.Fprintf(tw, "%s arm\tn\tmedian ns\tmin\tmax\tcv%%\tcontrol\tratio\tnull spread\tverdict\t\n", probe)
		}
		fmt.Fprintf(tw, "%s\t%d\t%.0f\t%.0f\t%.0f\t%.1f\t", r.Arm, r.N, r.Median, r.Min, r.Max, 100*r.CV)
		if r.Control == "" {
			fmt.Fprint(tw, "\t\t\t\t\n")
			continue
		}
		verdict := "unresolved"
		if r.Resolved {
			verdict = fmt.Sprintf("%+.1f%%", 100*(r.Ratio-1))
		}
		fmt.Fprintf(tw, "%s\t%.3f\t%.3f\t%s\t\n", r.Control, r.Ratio, r.NullSpread, verdict)
	}
	return tw.Flush()
}
