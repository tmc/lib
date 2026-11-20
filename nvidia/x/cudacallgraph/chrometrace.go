package cudacallgraph

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"path/filepath"
	"strconv"
	"strings"
)

type traceEvent struct {
	Name string
	Cat  string
	Ph   string
	PID  json.Number
	TID  json.Number
	TS   float64
	Dur  float64
	Args map[string]json.RawMessage
}

func (e traceEvent) arg(key string) string {
	raw := e.Args[key]
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}
	var n json.Number
	if json.Unmarshal(raw, &n) == nil {
		return n.String()
	}
	return ""
}

// ReadChromeTrace reads a PyTorch/Kineto Chrome trace, optionally gzip
// compressed. CUDA runtime or driver events are joined to kernels using
// recorded correlation IDs. Ambiguous IDs leave the host unresolved.
func ReadChromeTrace(name string, r io.Reader) (*Graph, error) {
	const limit = 256 << 20
	var err error
	if strings.HasSuffix(name, ".gz") {
		z, e := gzip.NewReader(r)
		if e != nil {
			return nil, e
		}
		defer z.Close()
		r = z
	}
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if len(data) > limit {
		return nil, fmt.Errorf("Chrome trace exceeds %d bytes", limit)
	}
	var input struct {
		Events []traceEvent `json:"traceEvents"`
	}
	if err := json.NewDecoder(bytes.NewReader(data)).Decode(&input); err != nil {
		return nil, err
	}
	in := Input{File: name, Format: "chrome-trace", SHA256: digest(data)}
	g := &Graph{Inputs: []Input{in}}
	runtime := make(map[string][]traceEvent)
	operators := make(map[string][]traceEvent)
	for _, e := range input.Events {
		if e.Ph != "X" {
			continue
		}
		switch e.Cat {
		case "cuda_runtime", "cuda_driver":
			if id := e.arg("correlation"); id != "" && id != "0" {
				runtime[id] = append(runtime[id], e)
			}
		case "cpu_op", "python_function", "user_annotation":
			if id := e.arg("External id"); id != "" && id != "0" {
				operators[id] = append(operators[id], e)
			}
		}
	}
	for i, e := range input.Events {
		if e.Ph != "X" || e.Cat != "kernel" {
			continue
		}
		l := &LaunchSite{ID: in.SHA256 + ":" + strconv.Itoa(i), Language: "profile", Kind: "observed", KernelName: e.Name, Stream: e.arg("stream")}
		calls := runtime[e.arg("correlation")]
		if len(calls) == 1 {
			call := calls[0]
			l.Process = call.PID.String()
			l.Caller, l.Attribution = call.Name, "CUDA correlation ID"
			var best *traceEvent
			for _, op := range operators[call.arg("External id")] {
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
				if best.Cat == "python_function" {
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
