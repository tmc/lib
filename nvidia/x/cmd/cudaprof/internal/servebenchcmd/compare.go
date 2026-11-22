package servebenchcmd

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"slices"
	"strings"
	"text/tabwriter"
)

func compareCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("compare", flag.ContinueOnError)
	fs.SetOutput(stderr)
	allowContended := fs.Bool("allow-contended", false, "compare contended records, labelling the table CONTENDED")
	allowDrift := fs.Bool("allow-clock-drift", false, "compare records whose SM clocks differ or were reduced, labelling the table DRIFT")
	requireEnv := fs.Bool("require-environment", false, "refuse records whose run environment was not observed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		return errors.New("compare: want two arguments: A.json[,A2.json...] B.json[,B2.json...]")
	}
	a, err := readSide(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	b, err := readSide(fs.Arg(1))
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	ref := a.recs[0]
	var contended []string
	for _, s := range []*side{a, b} {
		for i, r := range s.recs {
			name := s.names[i]
			if err := sameTraffic(ref, r); err != nil {
				return fmt.Errorf("compare: %s vs %s: %w", s.names[0], name, err)
			}
			for _, p := range r.Points {
				if !p.Valid {
					return fmt.Errorf("compare: %s: concurrency %d is invalid: %s", name, p.Concurrency, p.Invalid)
				}
			}
			if r.Contended {
				contended = append(contended, name)
			}
		}
	}
	if err := pairSets(a, b); err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	env := judgeEnvironments(a, b)
	for _, name := range env.contended {
		if !slices.Contains(contended, name) {
			contended = append(contended, name)
		}
	}
	if len(contended) > 0 && !*allowContended {
		return fmt.Errorf("compare: contended records (another process on the measured GPU): %s; rerun or pass -allow-contended", strings.Join(contended, ", "))
	}
	if len(env.drift) > 0 && !*allowDrift {
		return fmt.Errorf("compare: environment void: %s; rerun or pass -allow-clock-drift", strings.Join(env.drift, "; "))
	}
	if len(env.unread) > 0 && *requireEnv {
		return fmt.Errorf("compare: environment unchecked: %s", strings.Join(env.unread, "; "))
	}

	if len(env.unread) > 0 {
		fmt.Fprintf(stdout, "UNCHECKED: %s\n", strings.Join(env.unread, "; "))
	}
	if len(env.drift) > 0 {
		fmt.Fprintf(stdout, "DRIFT: %s\n", strings.Join(env.drift, "; "))
	}
	if len(contended) > 0 {
		fmt.Fprintf(stdout, "CONTENDED: %s\n", strings.Join(contended, ", "))
	}
	fmt.Fprintf(stdout, "model %s rev %s dtype %s\n", ref.Model.ID, orNone(ref.Model.Revision), ref.Model.DType)
	fmt.Fprintf(stdout, "gpu %s driver %s\n", ref.GPU.Name, ref.GPU.Driver)
	w := &ref.Workload
	fmt.Fprintf(stdout, "workload %s api=%s n=%d prompt=%s output=%s ignore_eos=%v sha256=%.12s\n",
		orNone(w.Dataset), w.API, w.N, orNone(w.PromptLen), orNone(w.OutputLen), w.IgnoreEOS, w.Hash)
	fmt.Fprintf(stdout, "repeats A %s B %s\n", a.repeats(), b.repeats())
	fmt.Fprintf(stdout, "slo ttft<=%gs tpot<=%gs; percentiles interpolated; latencies in ms\n", w.SLOTTFT, w.SLOTPOT)
	fmt.Fprintf(stdout, "A: %s (%d runs)\nB: %s (%d runs)\n", a.label(), len(a.recs), b.label(), len(b.recs))

	for k := range ref.Points {
		pa, pb := a.pool(k), b.pool(k)
		fmt.Fprintf(stdout, "\nconcurrency %d", ref.Points[k].Concurrency)
		if ref.Points[k].Rate > 0 {
			fmt.Fprintf(stdout, " rate %g/s", ref.Points[k].Rate)
		}
		if ref.Points[k].OfferedLoadBound {
			fmt.Fprintf(stdout, " (offered-load-bound)")
		}
		fmt.Fprintln(stdout)
		tw := tabwriter.NewWriter(stdout, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "metric\tA\tB\tB/A\t")
		row := func(name string, x, y float64, f string) {
			ratio := "-"
			if x != 0 {
				ratio = fmt.Sprintf("%.3f", y/x)
			}
			fmt.Fprintf(tw, "%s\t"+f+"\t"+f+"\t%s\t\n", name, x, y, ratio)
		}
		sa, sb := pa.sum, pb.sum
		fmt.Fprintf(tw, "requests ok/sent\t%d/%d\t%d/%d\t\t\n", sa.Requests-sa.Failed, sa.Requests, sb.Requests-sb.Failed, sb.Requests)
		row("output tokens", float64(sa.OutputTokens), float64(sb.OutputTokens), "%.0f")
		row("output tok/s", sa.OutputRate, sb.OutputRate, "%.1f")
		if len(pa.rates) > 1 || len(pb.rates) > 1 {
			fmt.Fprintf(tw, "  per run\t%s\t%s\t\t\n", floats(pa.rates), floats(pb.rates))
		}
		row("requests/s", sa.RequestRate, sb.RequestRate, "%.3f")
		row("goodput req/s", sa.Goodput, sb.Goodput, "%.3f")
		ms := func(name string, x, y Dist) {
			row(name+" p50", x.Median*1e3, y.Median*1e3, "%.1f")
			row(name+" p90", x.P90*1e3, y.P90*1e3, "%.1f")
			row(name+" p99", x.P99*1e3, y.P99*1e3, "%.1f")
		}
		ms("ttft", sa.TTFT, sb.TTFT)
		ms("tpot", sa.TPOT, sb.TPOT)
		ms("itl", sa.ITL, sb.ITL)
		ms("e2e", sa.E2E, sb.E2E)
		tw.Flush()
		if sa.OutputTokens != sb.OutputTokens {
			fmt.Fprintf(stdout, "note: output token totals differ (%d vs %d); throughputs are per generated token\n", sa.OutputTokens, sb.OutputTokens)
		}
		if hits := a.prefixHits(k) + b.prefixHits(k); hits != "" {
			fmt.Fprintf(stdout, "note: prefix cache hit rate above %g%%:%s\n", maxPrefixHitRate*100, hits)
		}
		if sa.UsageMismatch+sb.UsageMismatch > 0 {
			fmt.Fprintf(stdout, "note: %d/%d requests report usage != stream tokens\n", sa.UsageMismatch, sb.UsageMismatch)
		}
		fmt.Fprintln(stdout, outputDivergence(a, b, k))
	}
	return nil
}

// A side is one or more repeat runs of one engine.
type side struct {
	names []string
	recs  []*Record
}

func readSide(arg string) (*side, error) {
	s := &side{}
	for name := range strings.SplitSeq(arg, ",") {
		r, err := readRecord(name)
		if err != nil {
			return nil, err
		}
		if len(s.recs) > 0 && r.Engine.label() != s.recs[0].Engine.label() {
			return nil, fmt.Errorf("%s: engine %s, want %s: one side holds repeats of one engine", name, r.Engine.label(), s.recs[0].Engine.label())
		}
		s.names = append(s.names, name)
		s.recs = append(s.recs, r)
	}
	return s, nil
}

func (s *side) label() string { return s.recs[0].Engine.label() }

func (e Engine) label() string {
	return fmt.Sprintf("%s %s commit %s", e.Name, orNone(e.Version), orNone(e.Commit))
}

type pooled struct {
	sum   *Summary
	rates []float64
}

// pool summarizes point k over all runs of s: requests are pooled and the
// durations summed.
func (s *side) pool(k int) pooled {
	var reqs []Request
	var dur float64
	var p pooled
	for _, r := range s.recs {
		pt := r.Points[k]
		reqs = append(reqs, pt.Requests...)
		dur += pt.Summary.Duration
		p.rates = append(p.rates, pt.Summary.OutputRate)
	}
	p.sum, _ = summarize(reqs, dur, &s.recs[0].Workload)
	return p
}

// repeats returns the -repeat values of s's records.
func (s *side) repeats() string {
	r := make([]string, len(s.recs))
	for i, rec := range s.recs {
		r[i] = fmt.Sprint(rec.Workload.Repeat)
	}
	return strings.Join(r, ",")
}

// prefixHits lists the records of s whose point k had a prefix-cache hit
// rate above maxPrefixHitRate, as kept by -allow-prefix-hits.
func (s *side) prefixHits(k int) string {
	var b strings.Builder
	for i, r := range s.recs {
		if pc := r.Points[k].PrefixCache; pc != nil && pc.Available && pc.HitRate > maxPrefixHitRate {
			fmt.Fprintf(&b, " %s %.1f%%", s.names[i], pc.HitRate*100)
		}
	}
	return b.String()
}

// outputDivergence compares the generated text of A's and B's requests at
// point k. Each record of a is paired with a record of b that sent the same
// prompt set, and requests within a pair by index. A request whose output
// was not hashed, because it failed or its record predates output hashes,
// is not compared.
func outputDivergence(a, b *side, k int) string {
	used := make([]bool, len(b.recs))
	var paired, differ int
	var where []string
	for i, ra := range a.recs {
		j := -1
		for jj, rb := range b.recs {
			if !used[jj] && rb.Points[k].PromptSet == ra.Points[k].PromptSet {
				j = jj
				break
			}
		}
		if j < 0 {
			continue // pairSets has already refused this
		}
		used[j] = true
		hb := map[int]string{}
		for _, q := range b.recs[j].Points[k].Requests {
			hb[q.Index] = q.OutputSHA256
		}
		var idx []string
		for _, q := range ra.Points[k].Requests {
			h := hb[q.Index]
			if q.OutputSHA256 == "" || h == "" {
				continue
			}
			paired++
			if q.OutputSHA256 != h {
				differ++
				idx = append(idx, fmt.Sprint(q.Index))
			}
		}
		if len(idx) > 0 {
			where = append(where, fmt.Sprintf("%s vs %s requests %s", a.names[i], b.names[j], strings.Join(idx, ",")))
		}
	}
	if paired == 0 {
		return "outputs: not compared: no request has output hashes on both sides"
	}
	if differ == 0 {
		return fmt.Sprintf("outputs: all %d paired requests match", paired)
	}
	return fmt.Sprintf("outputs: %d of %d paired requests differ: %s", differ, paired, strings.Join(where, "; "))
}

// pairSets reports an error unless a and b sent the same prompts: at each
// point, the multiset of prompt-set hashes over a's records must equal
// that over b's. Pooled ABBA arms pair when each side holds one record of
// each repeat. A record without prompt-set hashes is refused: it predates
// per-point prompt sets, so its points may have shared prompts.
func pairSets(a, b *side) error {
	for k, pt := range a.recs[0].Points {
		ha, err := a.setHashes(k)
		if err != nil {
			return err
		}
		hb, err := b.setHashes(k)
		if err != nil {
			return err
		}
		if !slices.Equal(ha, hb) {
			return fmt.Errorf("concurrency %d: prompt sets do not pair: A sent %s, B sent %s; give both sides the same -repeat values (A %s, B %s)",
				pt.Concurrency, shortHashes(ha), shortHashes(hb), a.repeats(), b.repeats())
		}
	}
	return nil
}

// setHashes returns the sorted prompt-set hashes of point k over s's
// records.
func (s *side) setHashes(k int) ([]string, error) {
	h := make([]string, len(s.recs))
	for i, r := range s.recs {
		pt := r.Points[k]
		if pt.PromptSet == "" {
			return nil, fmt.Errorf("%s: concurrency %d has no prompt set hash; the record predates per-point prompt sets, rerun it", s.names[i], pt.Concurrency)
		}
		h[i] = pt.PromptSet
	}
	slices.Sort(h)
	return h, nil
}

func shortHashes(h []string) string {
	s := make([]string, len(h))
	for i, x := range h {
		s[i] = x[:min(12, len(x))]
	}
	return "[" + strings.Join(s, " ") + "]"
}

// sameTraffic reports why a and b were not measured under the same
// model, GPU and traffic, or nil if they were.
func sameTraffic(a, b *Record) error {
	for _, r := range []*Record{a, b} {
		if r.GPU == nil || r.GPU.Error != "" || r.GPU.Name == "" {
			return errors.New("GPU unknown")
		}
	}
	wa, wb := a.Workload, b.Workload
	type check struct {
		what string
		x, y any
	}
	for _, c := range []check{
		{"model", a.Model.ID, b.Model.ID},
		{"model revision", a.Model.Revision, b.Model.Revision},
		{"dtype", a.Model.DType, b.Model.DType},
		{"GPU", a.GPU.Name, b.GPU.Name},
		{"driver", a.GPU.Driver, b.GPU.Driver},
		{"api", wa.API, wb.API},
		{"n", wa.N, wb.N},
		{"warmup", wa.Warmup, wb.Warmup},
		{"concurrency", fmt.Sprint(wa.Concurrency), fmt.Sprint(wb.Concurrency)},
		{"arrival", wa.Arrival, wb.Arrival},
		{"rate", wa.Rate, wb.Rate},
		{"rates", fmt.Sprint(wa.Rates), fmt.Sprint(wb.Rates)},
		{"SLO", [2]float64{wa.SLOTTFT, wa.SLOTPOT}, [2]float64{wb.SLOTTFT, wb.SLOTPOT}},
		{"points", len(a.Points), len(b.Points)},
		{"workload hash", wa.Hash, wb.Hash},
	} {
		if c.x != c.y {
			return fmt.Errorf("%s differs: %v vs %v", c.what, c.x, c.y)
		}
	}
	return nil
}

func floats(xs []float64) string {
	s := make([]string, len(xs))
	for i, x := range xs {
		s[i] = fmt.Sprintf("%.1f", x)
	}
	return strings.Join(s, " ")
}

func orNone(s string) string {
	if s == "" {
		return "-"
	}
	return s
}
