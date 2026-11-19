//go:build !tpu

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// serveStepPromptPart describes the slice of one prompt processed in a step.
// QueuedWaitUs and PrefixMatchedTokens are set on a prompt's first chunk
// only; a nil one is unrecorded, distinct from a recorded zero.
type serveStepPromptPart struct {
	ReqID string `json:"req_id"`
	// Slot is the serving slot whose KV rows the request uses.
	Slot       *int `json:"slot,omitempty"`
	PromptLen  int  `json:"prompt_len"`
	StartPos   int  `json:"start_pos"`
	Rows       int  `json:"rows"`
	FirstChunk bool `json:"first_chunk,omitempty"`
	Finished   bool `json:"finished,omitempty"`
	// QueuedWaitUs is the time from the request's submission to the
	// start of the step, in microseconds.
	QueuedWaitUs *float64 `json:"queued_wait_us,omitempty"`
	// PrefixMatchedTokens is the number of leading prompt tokens whose KV
	// the prefix cache supplied, so prefill starts at that position.
	PrefixMatchedTokens *int `json:"prefix_matched_tokens,omitempty"`
}

// newServeStepPromptPart returns the record of rows prompt rows of a
// prompt of promptLen tokens, starting at startPos, run in a step that
// started at stepStart. On the prompt's first chunk it records the wait
// since queuedAt, if both times are known, and startPos as the tokens
// the prefix cache matched.
func newServeStepPromptPart(reqID string, promptLen, startPos, rows int, first, finished bool, queuedAt, stepStart time.Time) serveStepPromptPart {
	pt := serveStepPromptPart{ReqID: reqID, PromptLen: promptLen, StartPos: startPos, Rows: rows, FirstChunk: first, Finished: finished}
	if !first {
		return pt
	}
	if !queuedAt.IsZero() && !stepStart.IsZero() {
		us := float64(max(0, stepStart.Sub(queuedAt)).Nanoseconds()) / 1e3
		pt.QueuedWaitUs = &us
	}
	pt.PrefixMatchedTokens = &startPos
	return pt
}

// serveStepEmittedToken identifies one token emitted by a step.
type serveStepEmittedToken struct {
	ReqID           string `json:"req_id"`
	TokenIdx        int    `json:"token_idx"`
	TokenID         int32  `json:"token_id"`
	AdmissionStepID uint64 `json:"admission_step_id,omitempty"`
}

// serveStepHostPhases holds the host-side phase breakdown of one step in microseconds.
type serveStepHostPhases struct {
	SchedulerUs    float64 `json:"scheduler_us"`
	PackUs         float64 `json:"pack_us"`
	GraphCaptureUs float64 `json:"graph_capture_us,omitempty"`
	H2DUs          float64 `json:"h2d_us"`
	LaunchUs       float64 `json:"launch_us"`
	SyncWaitUs     float64 `json:"sync_wait_us"`
	D2HUs          float64 `json:"d2h_us"`
	DetokUs        float64 `json:"detok_us"`
}

// serveStepRecord is one JSONL line written when step logging is enabled.
// WallStartUnixNs, WallEndUnixNs, and WallMs bracket the step execution in
// serveStep.run across both prefill-only drain steps and decode/mixed steps;
// post-step synchronous detokenization (if enabled) is recorded in
// HostPhases.DetokUs.
type serveStepRecord struct {
	Speculation               *serveSpecStats         `json:"speculation,omitempty"`
	SettingsGeneration        uint64                  `json:"settings_generation"`
	ActivationGeneration      uint64                  `json:"activation_generation"`
	WarmDurationMS            float64                 `json:"warm_duration_ms"`
	AdmissionReason           string                  `json:"admission_reason"`
	PromptLimit               int                     `json:"prompt_limit"`
	WarmGraphCount            int                     `json:"warm_graph_count"`
	WarmGraphDurationMS       float64                 `json:"warm_graph_duration_ms"`
	WarmGraphDeviceBytesDelta *int64                  `json:"warm_graph_device_bytes_delta,omitempty"`
	StepID                    uint64                  `json:"step_id"`
	WallStartUnixNs           int64                   `json:"wall_start_unix_ns"`
	WallEndUnixNs             int64                   `json:"wall_end_unix_ns"`
	WallMs                    float64                 `json:"wall_ms"`
	GPUMs                     float64                 `json:"gpu_ms"`
	DecodeRows                int                     `json:"decode_rows"`
	PromptRows                int                     `json:"prompt_rows"`
	PaddedRows                int                     `json:"padded_rows"`
	OutputRows                int                     `json:"output_rows"`
	SingleRows                int                     `json:"single_rows"`
	HasTiles                  bool                    `json:"has_tiles"`
	PendingPrompts            int                     `json:"pending_prompts"`
	PendingRowsAfter          int                     `json:"pending_rows_after"`
	DecodeReqIDs              []string                `json:"decode_req_ids,omitempty"`
	PromptIDs                 []string                `json:"prompt_ids,omitempty"`
	PromptParts               []serveStepPromptPart   `json:"prompt_parts,omitempty"`
	GraphOrEager              string                  `json:"graph_or_eager"`
	LaunchCount               int                     `json:"launch_count"`
	HostPhases                serveStepHostPhases     `json:"host_phases"`
	EmittedTokens             []serveStepEmittedToken `json:"emitted_tokens,omitempty"`
}

// serveStepLogger writes buffered per-step JSONL telemetry records.
// finishStep appends serialized JSON lines into activeBuf under mu; flush
// swaps activeBuf with flushBuf under mu and writes flushBuf to disk under
// writeMu outside mu so disk I/O never stalls the step loop.
type serveStepLogger struct {
	mu          sync.Mutex
	writeMu     sync.Mutex
	file        *os.File
	activeBuf   *bytes.Buffer
	flushBuf    *bytes.Buffer
	stepCounter atomic.Uint64

	stopCh chan struct{}
	closed bool
	wg     sync.WaitGroup
}

func newServeStepLogger(logPath string) (*serveStepLogger, error) {
	logPath = strings.TrimSpace(logPath)
	if logPath == "" {
		return nil, nil
	}
	f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return nil, fmt.Errorf("open step log %s: %w", logPath, err)
	}
	l := &serveStepLogger{
		file:      f,
		activeBuf: bytes.NewBuffer(make([]byte, 0, 64<<10)),
		flushBuf:  bytes.NewBuffer(make([]byte, 0, 64<<10)),
		stopCh:    make(chan struct{}),
	}
	l.wg.Add(1)
	go l.flushLoop()
	return l, nil
}

func (l *serveStepLogger) flushLoop() {
	defer l.wg.Done()
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-l.stopCh:
			return
		case <-ticker.C:
			_ = l.flush()
		}
	}
}

func (l *serveStepLogger) nextStepID() uint64 {
	if l == nil {
		return 0
	}
	return l.stepCounter.Add(1)
}

func (l *serveStepLogger) finishStep(rec *serveStepRecord) {
	if l == nil || rec == nil {
		return
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return
	}
	l.mu.Lock()
	if l.activeBuf != nil {
		_, _ = l.activeBuf.Write(b)
		_ = l.activeBuf.WriteByte('\n')
	}
	l.mu.Unlock()
}

func (l *serveStepLogger) flush() error {
	if l == nil {
		return nil
	}
	l.writeMu.Lock()
	defer l.writeMu.Unlock()

	l.mu.Lock()
	if l.activeBuf == nil || l.activeBuf.Len() == 0 || l.file == nil {
		l.mu.Unlock()
		return nil
	}
	l.activeBuf, l.flushBuf = l.flushBuf, l.activeBuf
	f := l.file
	l.mu.Unlock()

	_, err := f.Write(l.flushBuf.Bytes())
	l.flushBuf.Reset()
	return err
}

func (l *serveStepLogger) close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	if l.closed {
		l.mu.Unlock()
		return nil
	}
	l.closed = true
	stopCh := l.stopCh
	l.mu.Unlock()

	if stopCh != nil {
		close(stopCh)
		l.wg.Wait()
	}

	err := l.flush()

	l.writeMu.Lock()
	defer l.writeMu.Unlock()
	l.mu.Lock()
	defer l.mu.Unlock()
	l.activeBuf = nil
	l.flushBuf = nil
	if l.file != nil {
		if cerr := l.file.Close(); err == nil {
			err = cerr
		}
		l.file = nil
	}
	return err
}
