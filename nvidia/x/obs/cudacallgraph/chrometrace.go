package cudacallgraph

import (
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"path/filepath"
	"strconv"
	"strings"
)

// Keep string and numeric IDs distinct when joining host event intervals.
type traceID struct {
	value    string
	stringID bool
}

func (id *traceID) UnmarshalJSON(data []byte) error {
	if len(data) > 0 && data[0] == '"' {
		id.stringID = true
		return json.Unmarshal(data, &id.value)
	}
	var n json.Number
	if err := json.Unmarshal(data, &n); err != nil {
		return err
	}
	id.value = n.String()
	return nil
}

type traceEvent struct {
	Name     string
	category string
	PID, TID traceID
	TS, Dur  float64
	Args     struct {
		Correlation traceID `json:"correlation"`
		External    traceID `json:"External id"`
		Stream      traceID `json:"stream"`
	}
}

type traceKernel struct {
	index       int
	name        string
	stream      string
	correlation traceID
}

const chromeTraceLimit = 1 << 30

// ReadChromeTrace reads a PyTorch/Kineto Chrome trace, optionally gzip
// compressed. Up to 1 GiB of decoded JSON is accepted. CUDA runtime or
// driver events are joined to kernels using recorded correlation IDs.
// Ambiguous IDs leave the host unresolved.
func ReadChromeTrace(name string, r io.Reader) (*Graph, error) {
	return readChromeTrace(name, r, chromeTraceLimit)
}

func readChromeTrace(name string, r io.Reader, limit int64) (*Graph, error) {
	if strings.HasSuffix(name, ".gz") {
		z, err := gzip.NewReader(r)
		if err != nil {
			return nil, err
		}
		defer z.Close()
		r = z
	}
	bounded := &io.LimitedReader{R: r, N: limit + 1}
	hash := sha256.New()
	dec := json.NewDecoder(io.TeeReader(bounded, hash))
	runtime := make(map[traceID][]traceEvent)
	operators := make(map[traceID][]traceEvent)
	var kernels []traceKernel
	err := walkChromeTrace(dec, func(i int, category string, e traceEvent) {
		switch category {
		case "kernel":
			kernels = append(kernels, traceKernel{i, e.Name, e.Args.Stream.value, e.Args.Correlation})
		case "cuda_runtime", "cuda_driver":
			if id := e.Args.Correlation; id.value != "" && id.value != "0" {
				runtime[id] = append(runtime[id], e)
			}
		default:
			if id := e.Args.External; id.value != "" && id.value != "0" {
				operators[id] = append(operators[id], e)
			}
		}
	})
	if bounded.N == 0 {
		return nil, fmt.Errorf("Chrome trace exceeds %d bytes", limit)
	}
	if err != nil {
		return nil, fmt.Errorf("read Chrome trace %s: %w", name, err)
	}
	in := Input{File: name, Format: "chrome-trace", SHA256: hex.EncodeToString(hash.Sum(nil))}
	g := &Graph{Inputs: []Input{in}}
	for _, e := range kernels {
		l := &LaunchSite{ID: in.SHA256 + ":" + strconv.Itoa(e.index), Language: "profile", Kind: "observed", KernelName: e.name, Stream: e.stream}
		calls := runtime[e.correlation]
		if len(calls) == 1 {
			call := calls[0]
			l.Process = call.PID.value
			l.Caller, l.Attribution = call.Name, "CUDA correlation ID"
			var best *traceEvent
			for _, op := range operators[call.Args.External] {
				if op.PID != call.PID || op.TID != call.TID || op.TS > call.TS || op.TS+op.Dur < call.TS+call.Dur {
					continue
				}
				if best == nil || op.Dur < best.Dur {
					best = &op
				}
			}
			if best != nil {
				l.Caller, l.Attribution = best.Name, "CUDA correlation ID and host external ID"
				lang := ""
				if best.category == "python_function" {
					lang = "python"
				}
				l.HostFrames = []HostFrame{{Name: best.Name, Symbol: best.Name, Language: lang}}
			}
		} else {
			reason := "no matching CUDA API correlation ID"
			if len(calls) > 1 {
				reason = "ambiguous CUDA API correlation ID"
			}
			g.Unknowns = append(g.Unknowns, Unknown{Pos: Position{File: name}, Subject: l.ID, Reason: reason})
		}
		g.Launches = append(g.Launches, l)
	}
	if len(g.Launches) == 0 {
		return nil, fmt.Errorf("%s: no kernel events", filepath.Base(name))
	}
	return g, nil
}

// Walk one event at a time so neither decoded input bytes nor irrelevant
// profiler metadata survive the walk.
func walkChromeTrace(dec *json.Decoder, visit func(int, string, traceEvent)) error {
	if err := traceDelim(dec, '{'); err != nil {
		return err
	}
	found := false
	var raw json.RawMessage
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return err
		}
		if key != "traceEvents" {
			if err := dec.Decode(&raw); err != nil {
				return err
			}
			continue
		}
		if found {
			return errors.New("duplicate traceEvents")
		}
		found = true
		if err := traceDelim(dec, '['); err != nil {
			return err
		}
		for i := 0; dec.More(); i++ {
			if err := dec.Decode(&raw); err != nil {
				return err
			}
			var kind struct{ Ph, Cat string }
			if err := json.Unmarshal(raw, &kind); err != nil {
				return fmt.Errorf("event %d: %w", i, err)
			}
			if kind.Ph != "X" {
				continue
			}
			switch kind.Cat {
			case "kernel", "cuda_runtime", "cuda_driver", "cpu_op", "python_function", "user_annotation":
			default:
				continue
			}
			var e traceEvent
			if err := json.Unmarshal(raw, &e); err != nil {
				return fmt.Errorf("event %d: %w", i, err)
			}
			e.category = kind.Cat
			visit(i, kind.Cat, e)
		}
		if err := traceDelim(dec, ']'); err != nil {
			return err
		}
	}
	if err := traceDelim(dec, '}'); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		if err == nil {
			return errors.New("trailing JSON after trace object")
		}
		return err
	}
	if !found {
		return errors.New("missing traceEvents")
	}
	return nil
}

func traceDelim(dec *json.Decoder, want json.Delim) error {
	got, err := dec.Token()
	if err != nil {
		return err
	}
	if got != want {
		return fmt.Errorf("expected %q, got %v", want, got)
	}
	return nil
}
