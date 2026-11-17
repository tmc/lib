package requesttracecmd

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// requestKeys are the mapped request attributes, in report order.
var requestKeys = []string{
	cudaprof.RequestIDKey,
	cudaprof.RequestInputTokensKey,
	cudaprof.RequestOutputTokensKey,
	cudaprof.RequestQueueKey,
	cudaprof.RequestPrefillKey,
	cudaprof.RequestTTFTKey,
	cudaprof.RequestDecodeKey,
	cudaprof.RequestE2EKey,
	cudaprof.RequestTTFTOtherKey,
}

func Run(args []string) int {
	if err := run(args, os.Stdout, os.Stderr); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, "requesttrace:", err)
		}
		return 1
	}
	return 0
}

func run(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("requesttrace", flag.ContinueOnError)
	fs.SetOutput(stderr)
	engine := fs.String("engine", "", "engine that wrote the traces: "+strings.Join([]string{cudaprof.EngineLlamaInfer, cudaprof.EngineVLLM, cudaprof.EngineSGLang}, ", "))
	out := fs.String("o", "", "write the mapped request spans to this cudaotlp JSONL `file`")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *engine == "" || fs.NArg() == 0 {
		return errors.New("usage: requesttrace -engine NAME [-o OUT.jsonl] TRACE...")
	}
	var reqs []cudaprof.Span
	for _, path := range fs.Args() {
		spans, err := readTraceFile(path)
		if err != nil {
			return err
		}
		mapped, err := cudaprof.MapRequestSpans(*engine, spans)
		if err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		reqs = append(reqs, mapped...)
	}
	printRequests(stdout, *engine, reqs)
	if *out == "" {
		return nil
	}
	var b bytes.Buffer
	if err := cudaprof.WriteSpansJSONL(&b, reqs); err != nil {
		return fmt.Errorf("write %s: %w", *out, err)
	}
	return os.WriteFile(*out, b.Bytes(), 0o644)
}

// readTraceFile reads OTLP/JSON (as an OpenTelemetry Collector file
// exporter writes it) or cudaotlp JSONL.
func readTraceFile(path string) ([]cudaprof.Span, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	read := cudaprof.ReadSpansJSONL
	if bytes.Contains(data, []byte(`"resourceSpans"`)) {
		read = cudaprof.ReadTracesJSON
	}
	spans, err := read(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	return spans, nil
}

// printRequests prints how many requests carry each field and, for the
// requests at or above the TTFT p99, the mean of each TTFT component over
// those that have it. A component no tail request has is "absent".
func printRequests(w io.Writer, engine string, reqs []cudaprof.Span) {
	fmt.Fprintf(w, "engine %s requests %d\n", engine, len(reqs))
	for _, k := range requestKeys {
		n := 0
		for _, r := range reqs {
			if _, ok := r.Attrs[k]; ok {
				n++
			}
		}
		fmt.Fprintf(w, "field %s %d/%d\n", k, n, len(reqs))
	}
	var ttft []float64
	for _, r := range reqs {
		if v, ok := r.Attrs[cudaprof.RequestTTFTKey].(float64); ok {
			ttft = append(ttft, v)
		}
	}
	if len(ttft) == 0 {
		fmt.Fprintf(w, "ttft absent\n")
		return
	}
	slices.Sort(ttft)
	p99 := quantile(ttft, 0.99)
	fmt.Fprintf(w, "ttft_ms p50 %.3f p99 %.3f n %d\n", quantile(ttft, 0.50), p99, len(ttft))
	var tail []cudaprof.Span
	for _, r := range reqs {
		if v, ok := r.Attrs[cudaprof.RequestTTFTKey].(float64); ok && v >= p99 {
			tail = append(tail, r)
		}
	}
	fmt.Fprintf(w, "tail ttft>=p99 requests %d:", len(tail))
	for _, k := range []string{cudaprof.RequestQueueKey, cudaprof.RequestPrefillKey, cudaprof.RequestTTFTOtherKey} {
		var sum float64
		n := 0
		for _, r := range tail {
			if v, ok := r.Attrs[k].(float64); ok {
				sum += v
				n++
			}
		}
		name := strings.TrimPrefix(k, "serve.request.")
		if n == 0 {
			fmt.Fprintf(w, " %s absent", name)
			continue
		}
		fmt.Fprintf(w, " %s %.3f (n %d)", name, sum/float64(n), n)
	}
	fmt.Fprintln(w)
}

// quantile returns the q-quantile of sorted s by linear interpolation
// between closest ranks.
func quantile(s []float64, q float64) float64 {
	pos := q * float64(len(s)-1)
	lo := math.Floor(pos)
	i := int(lo)
	if i+1 >= len(s) {
		return s[len(s)-1]
	}
	return s[i] + (pos-lo)*(s[i+1]-s[i])
}
