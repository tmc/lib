package agenttrace

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"sync"
	"time"
)

// A LifecycleWriter appends client lifecycle events in the reference
// client's schema (opx.lifecycle-event.v1), one JSON object per line. It
// is safe for concurrent use.
type LifecycleWriter struct {
	mu          sync.Mutex
	w           io.Writer
	RunID       string
	CellID      string
	Arm         string
	Concurrency int
	err         error
}

// NewLifecycleWriter returns a writer appending to w.
func NewLifecycleWriter(w io.Writer, runID string, concurrency int) *LifecycleWriter {
	return &LifecycleWriter{w: w, RunID: runID, CellID: runID, Arm: "off", Concurrency: concurrency}
}

// A lifecycleRequest is the identity of one request in the log.
type lifecycleRequest struct {
	ExperimentRequestID string  `json:"experiment_request_id"`
	TraceID             *string `json:"trace_id"`
	TraceIDHash         string  `json:"trace_id_hash"`
	CycleID             uint64  `json:"cycle_id"`
	EventIndex          int     `json:"event_index"`
	RID                 string  `json:"rid"`
	BootstrapRoom       *string `json:"bootstrap_room"`
	RoutingKeyHash      *string `json:"routing_key_hash"`
}

func sha256hex(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// pyJSONList renders a list of strings as Python's json.dumps does with
// its default separators.
func pyJSONList(items ...string) string {
	s := "["
	for i, it := range items {
		if i > 0 {
			s += ", "
		}
		b, _ := json.Marshal(it)
		s += string(b)
	}
	return s + "]"
}

// requestIdentity is the reference client's request identity: a digest of
// the trace id, the replay cycle and the generate's position.
func requestIdentity(traceID string, cycle uint64, index int, routingKey string) *lifecycleRequest {
	th := sha256hex(traceID)
	id := "opx_" + sha256hex(fmt.Sprintf("%s:%d:%d", th, cycle, index))
	r := &lifecycleRequest{ExperimentRequestID: id, TraceIDHash: th, CycleID: cycle, EventIndex: index, RID: id}
	if routingKey != "" {
		h := sha256hex(routingKey)
		r.RoutingKeyHash = &h
	}
	return r
}

type lifecycleSource struct {
	Component   string `json:"component"`
	WorkerID    string `json:"worker_id"`
	DPRank      *int   `json:"dp_rank"`
	EngineEpoch *int   `json:"engine_epoch"`
}

type lifecycleRow struct {
	SchemaVersion string            `json:"schema_version"`
	TsNs          int64             `json:"ts_ns"`
	MonoNs        int64             `json:"mono_ns"`
	RunID         string            `json:"run_id"`
	CellID        string            `json:"cell_id"`
	Arm           string            `json:"arm"`
	Concurrency   int               `json:"concurrency"`
	Source        lifecycleSource   `json:"source"`
	Request       *lifecycleRequest `json:"request"`
	Event         string            `json:"event"`
	Attrs         map[string]any    `json:"attrs"`
}

var monoStart = time.Now()

// emit writes one event stamped with the current time.
func (w *LifecycleWriter) emit(event string, req *lifecycleRequest, attrs map[string]any) {
	if w == nil {
		return
	}
	if attrs == nil {
		attrs = map[string]any{}
	}
	// The time is taken under the lock so the file is in time order:
	// a scorer takes the window start from its first line.
	w.mu.Lock()
	defer w.mu.Unlock()
	t := time.Now()
	row := lifecycleRow{
		SchemaVersion: "opx.lifecycle-event.v1",
		TsNs:          t.UnixNano(),
		MonoNs:        int64(t.Sub(monoStart)),
		RunID:         w.RunID,
		CellID:        w.CellID,
		Arm:           w.Arm,
		Concurrency:   w.Concurrency,
		Source:        lifecycleSource{Component: "client", WorkerID: "agenttrace"},
		Request:       req,
		Event:         event,
		Attrs:         attrs,
	}
	b, err := json.Marshal(row)
	if err == nil {
		_, err = w.w.Write(append(b, '\n'))
	}
	if err != nil && w.err == nil {
		w.err = err
	}
}

// Err returns the first write error.
func (w *LifecycleWriter) Err() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.err
}
