package syncprobe

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// A Sample is one timed launch, one line of a probe's JSONL.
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

// Read decodes JSONL samples from r.
func Read(r io.Reader) ([]Sample, error) {
	var out []Sample
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for line := 1; sc.Scan(); line++ {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var s Sample
		if err := json.Unmarshal(sc.Bytes(), &s); err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		out = append(out, s)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read samples: %w", err)
	}
	return out, nil
}

// A Row summarizes one arm against its control.
type Row struct {
	Arm, Control, Unit string
	N                  int
	Median, Min, Max   float64
	CV                 float64 // standard deviation over mean
	Ratio              float64 // Median over the control's median; 0 without a control
	Verdict            string  // "control", "resolved", "unresolved" or ""
}

// Summarize returns one row per arm in order of first appearance. The
// control of an arm is named by control; an arm it maps to "" has none.
//
// The null spread of a control is the distance between the largest and
// the smallest sample of the control and of the samples of the same arm
// marked null, which are repeats of it. An arm whose median differs from
// its control's median by no more than that spread is unresolved.
func Summarize(samples []Sample, control func(arm string) string) []Row {
	var order []string
	by := make(map[string][]float64)
	nulls := make(map[string][]float64)
	unit := make(map[string]string)
	for _, s := range samples {
		if s.Null {
			nulls[s.Arm] = append(nulls[s.Arm], s.NS)
			continue
		}
		if _, ok := by[s.Arm]; !ok {
			order = append(order, s.Arm)
			unit[s.Arm] = s.Unit
		}
		by[s.Arm] = append(by[s.Arm], s.NS)
	}
	var rows []Row
	for _, arm := range order {
		v := by[arm]
		row := Row{
			Arm: arm, Unit: unit[arm], N: len(v),
			Median: median(v), Min: slices.Min(v), Max: slices.Max(v), CV: cv(v),
		}
		row.Control = control(arm)
		c, ok := by[row.Control]
		switch {
		case row.Control == arm:
			row.Verdict = "control"
			row.Ratio = 1
		case ok:
			all := slices.Concat(c, nulls[row.Control])
			spread := slices.Max(all) - slices.Min(all)
			row.Ratio = row.Median / median(c)
			row.Verdict = "resolved"
			if math.Abs(row.Median-median(c)) <= spread {
				row.Verdict = "unresolved"
			}
		default:
			row.Control = ""
		}
		rows = append(rows, row)
	}
	return rows
}

// Fprint writes rows as a table.
func Fprint(w io.Writer, rows []Row) error {
	tw := tabwriter.NewWriter(w, 0, 8, 2, ' ', 0)
	fmt.Fprintln(tw, "arm\tn\tmedian\tmin\tmax\tcv\tcontrol\tratio\tverdict\tunit")
	for _, r := range rows {
		ratio := "-"
		if r.Control != "" {
			ratio = fmt.Sprintf("%.2f", r.Ratio)
		}
		fmt.Fprintf(tw, "%s\t%d\t%.1f\t%.1f\t%.1f\t%.3f\t%s\t%s\t%s\t%s\n",
			r.Arm, r.N, r.Median, r.Min, r.Max, r.CV, r.Control, ratio, r.Verdict, r.Unit)
	}
	if err := tw.Flush(); err != nil {
		return fmt.Errorf("write table: %w", err)
	}
	return nil
}

// Control returns the control arm of a P4 or P5 arm. A P4 arm is
// "op/load/reps". With 8192 repetitions its control is the same arm with
// 4096, which costs the same per repetition; under a load it is the same
// op on an idle SM; otherwise it is the empty loop. A P5 arm is "proto/slot/k/load" and its control
// is the fenced protocol A with the same buffer and load; the control of
// a "proto.reset" arm is "A.reset". A neighbour arm is
// "nb/work/poll/where/n" and its control is the same work with no
// pollers. Other arms have no control.
func Control(arm string) string {
	f := strings.Split(arm, "/")
	switch {
	case len(f) == 5 && f[0] == "nb":
		return "nb/" + f[1] + "/none/none/0"
	case len(f) == 3 && f[2] == "8192":
		return f[0] + "/" + f[1] + "/4096"
	case len(f) == 3 && f[1] != "idle":
		return f[0] + "/idle/" + f[2]
	case len(f) == 3:
		return "empty/idle/" + f[2]
	case len(f) == 4 && strings.HasSuffix(f[0], ".reset"):
		return "A.reset/" + strings.Join(f[1:], "/")
	case len(f) == 4:
		return "A/" + strings.Join(f[1:], "/")
	}
	return ""
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	return timing.Median(slices.Sorted(slices.Values(v)))
}

func cv(v []float64) float64 {
	var sum float64
	for _, x := range v {
		sum += x
	}
	mean := sum / float64(len(v))
	if len(v) < 2 || mean == 0 {
		return 0
	}
	var ss float64
	for _, x := range v {
		ss += (x - mean) * (x - mean)
	}
	return math.Sqrt(ss/float64(len(v)-1)) / mean
}
