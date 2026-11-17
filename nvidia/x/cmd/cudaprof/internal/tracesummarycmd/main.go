package tracesummarycmd

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const (
	foldedCount   = "trace.folded.count"
	foldedFailed  = "trace.folded.failed"
	foldedTotalMs = "trace.folded.total_ms"
)

func Run(args []string) int {
	if err := run(args, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("tracesummary", flag.ContinueOnError)
	fs.SetOutput(stderr)
	diff := fs.Bool("diff", false, "compare two trace files")
	trim := fs.String("trim", "", "remove `prefix` from span names and attribute keys")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: tracesummary [-trim prefix] file...\n       tracesummary -diff [-trim prefix] old new")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	files := fs.Args()
	switch {
	case *diff && len(files) != 2:
		fs.Usage()
		return errors.New("tracesummary: -diff needs two files")
	case len(files) == 0:
		fs.Usage()
		return errors.New("tracesummary: no files")
	}
	if *diff {
		a, err := summarize(files[:1], *trim)
		if err != nil {
			return err
		}
		b, err := summarize(files[1:], *trim)
		if err != nil {
			return err
		}
		return printDiff(stdout, a, b)
	}
	t, err := summarize(files, *trim)
	if err != nil {
		return err
	}
	return printTable(stdout, t)
}

// A row sums the spans that share a path of names from the root.
type row struct {
	name     string
	depth    int
	n        int     // spans, counting folded ones
	totalMs  float64 // their summed duration
	plain    int     // spans not folded
	minMs    float64 // over plain spans
	maxMs    float64
	failed   int
	shared   map[string]any // attributes every plain span has, with one value
	first    uint64         // earliest start
	children []*row
}

// A tree holds the rows of one set of traces.
type tree struct {
	rows  map[string]*row // by path
	roots []*row
}

// summarize reads the files and groups their spans by path.
func summarize(files []string, trim string) (*tree, error) {
	var spans []cudaprof.Span
	for _, file := range files {
		s, err := readFile(file)
		if err != nil {
			return nil, err
		}
		spans = append(spans, s...)
	}
	type key struct{ trace, span string }
	byID := make(map[key]*cudaprof.Span, len(spans))
	for i := range spans {
		s := &spans[i]
		s.Name = strings.TrimPrefix(s.Name, trim)
		byID[key{s.TraceID, s.SpanID}] = s
	}
	paths := make(map[*cudaprof.Span]string)
	var path func(s *cudaprof.Span, depth int) string
	path = func(s *cudaprof.Span, depth int) string {
		if p, ok := paths[s]; ok {
			return p
		}
		p := s.Name
		parent := byID[key{s.TraceID, s.ParentID}]
		if s.ParentID != "" && parent != nil && depth < len(spans) {
			p = path(parent, depth+1) + "\x00" + s.Name
		}
		paths[s] = p
		return p
	}

	t := &tree{rows: make(map[string]*row)}
	for i := range spans {
		s := &spans[i]
		p := path(s, 0)
		r := t.rows[p]
		if r == nil {
			r = &row{name: s.Name, depth: strings.Count(p, "\x00"), first: s.Start, minMs: math.Inf(1), maxMs: math.Inf(-1)}
			t.rows[p] = r
		}
		r.add(s, trim)
	}
	for p, r := range t.rows {
		parent, _, ok := cut(p)
		if !ok {
			t.roots = append(t.roots, r)
			continue
		}
		t.rows[parent].children = append(t.rows[parent].children, r)
	}
	order(t.roots)
	return t, nil
}

// cut splits a path into its parent's path and its last name.
func cut(p string) (parent, name string, ok bool) {
	i := strings.LastIndexByte(p, 0)
	if i < 0 {
		return "", p, false
	}
	return p[:i], p[i+1:], true
}

// order sorts rows, and their children, by first start, then name.
func order(rows []*row) {
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].first != rows[j].first {
			return rows[i].first < rows[j].first
		}
		return rows[i].name < rows[j].name
	})
	for _, r := range rows {
		order(r.children)
	}
}

func (r *row) add(s *cudaprof.Span, trim string) {
	r.first = min(r.first, s.Start)
	ms := float64(s.End-s.Start) / 1e6
	if n, ok := number(s.Attrs[foldedCount]); ok {
		r.n += int(n)
		if total, ok := number(s.Attrs[foldedTotalMs]); ok {
			r.totalMs += total
		}
		if f, ok := number(s.Attrs[foldedFailed]); ok {
			r.failed += int(f)
		} else if s.Status == 2 {
			r.failed++
		}
		return
	}
	r.n++
	r.plain++
	r.totalMs += ms
	r.minMs = min(r.minMs, ms)
	r.maxMs = max(r.maxMs, ms)
	if s.Status == 2 {
		r.failed++
	}
	attrs := make(map[string]any, len(s.Attrs))
	for k, v := range s.Attrs {
		attrs[strings.TrimPrefix(k, trim)] = v
	}
	if r.plain == 1 {
		r.shared = attrs
		return
	}
	for k, v := range r.shared {
		if w, ok := attrs[k]; !ok || fmt.Sprint(w) != fmt.Sprint(v) {
			delete(r.shared, k)
		}
	}
}

// number returns v as a float64 if it is a number.
func number(v any) (float64, bool) {
	switch v := v.(type) {
	case float64:
		return v, true
	case int64:
		return float64(v), true
	}
	return 0, false
}

func readFile(name string) ([]cudaprof.Span, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, fmt.Errorf("tracesummary: %w", err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadTracesJSON(f)
	if err != nil {
		return nil, fmt.Errorf("tracesummary: %s: %w", name, err)
	}
	return spans, nil
}

// walk calls fn for each row in tree order.
func walk(rows []*row, fn func(*row)) {
	for _, r := range rows {
		fn(r)
		walk(r.children, fn)
	}
}

func printTable(w io.Writer, t *tree) error {
	tw, flush := table(w)
	fmt.Fprintln(tw, "span\tcount\ttotal_ms\tmean_ms\tmin_ms\tmax_ms\tfailed\tshared")
	walk(t.roots, func(r *row) {
		lo, hi := "-", "-"
		if r.plain > 0 {
			lo, hi = ms(r.minMs), ms(r.maxMs)
		}
		mean := "-"
		if r.n > 0 {
			mean = ms(r.totalMs / float64(r.n))
		}
		fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%s\t%s\t%d\t%s\n",
			label(r), r.n, ms(r.totalMs), mean, lo, hi, r.failed, attrs(r.shared))
	})
	return flush()
}

func printDiff(w io.Writer, a, b *tree) error {
	// The union of both trees: a's rows in order, then b's new rows
	// after their siblings.
	type pair struct{ a, b *row }
	var rows []pair
	var visit func(ar, br []*row)
	visit = func(ar, br []*row) {
		byName := make(map[string]*row, len(br))
		for _, r := range br {
			byName[r.name] = r
		}
		seen := make(map[string]bool)
		for _, r := range ar {
			o := byName[r.name]
			seen[r.name] = true
			rows = append(rows, pair{r, o})
			var oc []*row
			if o != nil {
				oc = o.children
			}
			visit(r.children, oc)
		}
		for _, r := range br {
			if !seen[r.name] {
				rows = append(rows, pair{nil, r})
				visit(nil, r.children)
			}
		}
	}
	visit(a.roots, b.roots)

	tw, flush := table(w)
	fmt.Fprintln(tw, "span\tcount_a\tcount_b\ttotal_ms_a\ttotal_ms_b\tdelta_ms\tdelta_pct")
	for _, p := range rows {
		r := p.a
		if r == nil {
			r = p.b
		}
		ca, cb, ta, tb, delta, pct := "-", "-", "-", "-", "-", "-"
		if p.a != nil {
			ca, ta = fmt.Sprint(p.a.n), ms(p.a.totalMs)
		}
		if p.b != nil {
			cb, tb = fmt.Sprint(p.b.n), ms(p.b.totalMs)
		}
		if p.a != nil && p.b != nil {
			d := p.b.totalMs - p.a.totalMs
			delta = fmt.Sprintf("%+.3f", d)
			if p.a.totalMs > 0 {
				pct = fmt.Sprintf("%+.1f%%", 100*d/p.a.totalMs)
			}
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", label(r), ca, cb, ta, tb, delta, pct)
	}
	return flush()
}

// table returns a tabwriter that writes aligned rows to w when flushed.
func table(w io.Writer) (*tabwriter.Writer, func() error) {
	var buf bytes.Buffer
	tw := tabwriter.NewWriter(&buf, 0, 0, 2, ' ', 0)
	return tw, func() error {
		if err := tw.Flush(); err != nil {
			return fmt.Errorf("tracesummary: %w", err)
		}
		// Padding before an empty last column leaves trailing spaces.
		var out strings.Builder
		for _, line := range strings.SplitAfter(buf.String(), "\n") {
			body, nl := strings.CutSuffix(line, "\n")
			out.WriteString(strings.TrimRight(body, " "))
			if nl {
				out.WriteByte('\n')
			}
		}
		if _, err := io.WriteString(w, out.String()); err != nil {
			return fmt.Errorf("tracesummary: %w", err)
		}
		return nil
	}
}

// label returns r's name indented by its depth.
func label(r *row) string {
	return strings.Repeat("  ", r.depth) + r.name
}

func ms(v float64) string { return fmt.Sprintf("%.3f", v) }

// attrs formats shared attributes as sorted key=value pairs.
func attrs(m map[string]any) string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "%s=%v", k, m[k])
	}
	return b.String()
}
