package launchprobe

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
	"text/tabwriter"
)

// A Sample is one metric of one chain, one line of the probe's JSONL.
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

// An SMSample is one SM's landing gap in one chain, one line of the
// probe's per-SM JSONL.
type SMSample struct {
	Run    int     `json:"run"`
	Device int     `json:"device"`
	SMID   int     `json:"smid"`
	Metric string  `json:"metric"`
	NS     float64 `json:"ns"`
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

// A Landing is the landing gap of one block: from the end of the last
// block that ran the previous piece on SM to this block's landing there.
// It is negative when the block landed while its predecessor still ran.
type Landing struct {
	Piece int // the piece the block runs
	SM    int
	NS    float64
}

// A Chain is the reduction of one chain's stamps.
type Chain struct {
	// Gaps[i] is the time from the last block's end of piece i to the
	// first block's start of piece i+1.
	Gaps []float64
	// Span is the time from the first start of the first piece to the
	// last end of the last piece, and Sum the sum over pieces of the time
	// from the piece's first start to its last end. Span less Sum is the
	// sum of Gaps: the time no piece ran.
	Span, Sum float64
	// Medians over blocks and pieces: the spin (end less code), the code
	// block (code less start) and the wait (start less land).
	Work, Code, Wait float64
	// Stagger is the median over pieces of the time from the piece's
	// first start to its last start.
	Stagger float64
	// Landings holds one entry per block of pieces 1 and up whose SM also
	// ran the previous piece.
	Landings []Landing
	// Ahead is the median, over the blocks of pieces 1 and up, of the time
	// from the block's landing to the previous piece's last end: positive
	// when blocks are resident before the piece they wait for is over.
	Ahead  float64
	Early  int    // blocks that landed before the previous piece's last end
	Moved  int    // blocks whose SM did not run the previous piece
	SMs    int    // distinct SMs over the chain
	Shared int    // blocks beyond the first on an SM within one piece
	Polls  uint64 // polls over all waits
}

// Idle returns the time in the chain's span that no piece ran.
func (c Chain) Idle() float64 { return c.Span - c.Sum }

// Analyze reduces the stamps of a chain of pieces pieces on grid blocks,
// [Words] words per piece and block as the kernels of [Source] write
// them. It returns an error if a block wrote no stamps, a wait timed out,
// or a block's stamps run backward.
func Analyze(stamps []uint64, pieces, grid int) (Chain, error) {
	if pieces < 1 || grid < 1 || len(stamps) != pieces*grid*Words {
		return Chain{}, fmt.Errorf("analyze: %d words for %d pieces of %d blocks", len(stamps), pieces, grid)
	}
	var (
		c                       Chain
		work, code, wait, stags []float64
		ahead                   []float64
		first, last, prevLast   uint64
		prevEnd                 map[int]uint64
		seen                    = make(map[int]bool)
	)
	for p := range pieces {
		var minStart, maxStart, maxEnd uint64
		end := make(map[int]uint64)
		for b := range grid {
			s := stamps[(p*grid+b)*Words:][:Words]
			land, start, mid, stop, sm := s[0], s[1], s[2], s[3], int(s[4])-1
			switch {
			case sm < 0:
				return Chain{}, fmt.Errorf("analyze: piece %d block %d wrote no stamps", p, b)
			case s[5]&TimedOut != 0:
				return Chain{}, fmt.Errorf("analyze: piece %d block %d: wait timed out after %d polls", p, b, s[5]&^TimedOut)
			case land > start || start > mid || mid > stop:
				return Chain{}, fmt.Errorf("analyze: piece %d block %d: stamps %d %d %d %d run backward", p, b, land, start, mid, stop)
			}
			c.Polls += s[5]
			work = append(work, float64(stop-mid))
			code = append(code, float64(mid-start))
			wait = append(wait, float64(start-land))
			if b == 0 || start < minStart {
				minStart = start
			}
			maxStart, maxEnd = max(maxStart, start), max(maxEnd, stop)
			if _, ok := end[sm]; ok {
				c.Shared++
			}
			end[sm] = max(end[sm], stop)
			seen[sm] = true
			if p == 0 {
				continue
			}
			if land < prevLast {
				c.Early++
			}
			ahead = append(ahead, diff(prevLast, land))
			if e, ok := prevEnd[sm]; ok {
				c.Landings = append(c.Landings, Landing{Piece: p, SM: sm, NS: diff(land, e)})
			} else {
				c.Moved++
			}
		}
		if p == 0 {
			first = minStart
		} else {
			c.Gaps = append(c.Gaps, diff(minStart, prevLast))
		}
		c.Sum += diff(maxEnd, minStart)
		stags = append(stags, float64(maxStart-minStart))
		prevEnd, prevLast, last = end, maxEnd, maxEnd
	}
	c.Span = diff(last, first)
	c.Work, c.Code, c.Wait, c.Stagger, c.Ahead = Median(work), Median(code), Median(wait), Median(stags), Median(ahead)
	c.SMs = len(seen)
	return c, nil
}

// diff returns a less b as a signed number of nanoseconds.
func diff(a, b uint64) float64 { return float64(int64(a - b)) }

// A Row summarizes one arm against its control.
type Row struct {
	Arm, Control, Unit string
	N                  int
	Median, Min, Max   float64
	CV                 float64 // standard deviation over mean
	Delta              float64 // Median less the control's median
	Ratio              float64 // Median over the control's median; 0 without a control
	Spread             float64 // the control's null spread
	Verdict            string  // "control", "resolved", "unresolved" or ""
}

// Summarize returns one row per arm in order of first appearance. The
// control of an arm is named by control; an arm it maps to "" has none.
//
// The null spread of a control is the distance between the largest and
// the smallest sample of the control and of the samples of the same arm
// marked null, which are repeats of it. An arm whose median differs from
// its control's median by no more than that spread, or by no more than
// two steps of the timer, tick, is unresolved.
func Summarize(samples []Sample, control func(arm string) string, tick float64) []Row {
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
			Median: Median(v), Min: slices.Min(v), Max: slices.Max(v), CV: cv(v),
		}
		row.Control = control(arm)
		c, ok := by[row.Control]
		switch {
		case row.Control == arm:
			all := slices.Concat(c, nulls[arm])
			row.Spread = slices.Max(all) - slices.Min(all)
			row.Verdict = "control"
			row.Ratio = 1
		case ok:
			all := slices.Concat(c, nulls[row.Control])
			row.Spread = slices.Max(all) - slices.Min(all)
			row.Delta = row.Median - Median(c)
			if m := Median(c); m != 0 {
				row.Ratio = row.Median / m
			}
			row.Verdict = "resolved"
			if math.Abs(row.Delta) <= max(row.Spread, 2*tick) {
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
	fmt.Fprintln(tw, "arm\tn\tmedian\tmin\tmax\tcv\tcontrol\tdelta\tratio\tnull spread\tverdict\tunit")
	for _, r := range rows {
		delta, ratio, spread := "-", "-", "-"
		if r.Control != "" {
			delta, ratio, spread = fmt.Sprintf("%.0f", r.Delta), fmt.Sprintf("%.2f", r.Ratio), fmt.Sprintf("%.0f", r.Spread)
		}
		fmt.Fprintf(tw, "%s\t%d\t%.0f\t%.0f\t%.0f\t%.3f\t%s\t%s\t%s\t%s\t%s\t%s\n",
			r.Arm, r.N, r.Median, r.Min, r.Max, r.CV, r.Control, delta, ratio, spread, r.Verdict, r.Unit)
	}
	if err := tw.Flush(); err != nil {
		return fmt.Errorf("write table: %w", err)
	}
	return nil
}

// Control returns the control arm of an arm. An arm is
// "metric:mode/grid/fit/code/span". Its control is the stream arm with
// the same metric and the same other parts, which is its own control,
// with two exceptions that are the probe's known-answer and code
// comparisons: the stream arm of span 160 is controlled by that of span
// 80, and the stream arm whose kernels alternate two large code blocks
// ("bigalt") by the one that repeats one ("bigsame"). Other strings have
// no control.
func Control(arm string) string {
	metric, rest, ok := strings.Cut(arm, ":")
	f := strings.Split(rest, "/")
	if !ok || len(f) != 5 {
		return ""
	}
	if f[0] == "stream" {
		switch {
		case f[4] == "160":
			f[4] = "80"
		case f[3] == "bigalt":
			f[3] = "bigsame"
		}
	}
	f[0] = "stream"
	return metric + ":" + strings.Join(f, "/")
}

// Median returns the median of v, or 0 if v is empty.
func Median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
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
