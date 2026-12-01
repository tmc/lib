package main

import (
	"fmt"
	"io"
	"os"
	"sync"
	"time"
)

// A startupLog records the wall clock at each startup phase boundary as
// one JSON line:
//
//	{"phase":"h2d","unix_ns":1764500000000000000}
//
// A phase's duration is its time minus the previous line's. A driver that
// records its own clock before exec measures process start and Go init as
// the gap to the first line, "main".
type startupLog struct {
	mu sync.Mutex
	w  io.Writer
}

func (l *startupLog) mark(phase string) {
	if l == nil || l.w == nil {
		return
	}
	now := time.Now().UnixNano()
	l.mu.Lock()
	defer l.mu.Unlock()
	fmt.Fprintf(l.w, "{\"phase\":%q,\"unix_ns\":%d}\n", phase, now)
}

// processStartupLog appends to the file LLAMA_INFER_STARTUP_LOG names, or
// records nothing when it is empty.
var processStartupLog = sync.OnceValue(func() *startupLog {
	path := os.Getenv("LLAMA_INFER_STARTUP_LOG")
	if path == "" {
		return nil
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_APPEND, 0o644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "startup log: %v\n", err)
		return nil
	}
	return &startupLog{w: f}
})

func startupMark(phase string) { processStartupLog().mark(phase) }
