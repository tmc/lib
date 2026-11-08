package capturefiles

import (
	"bytes"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func isIKETDAGFile(name string) bool {
	lower := strings.ToLower(name)
	return lower == "iket.dag.json" ||
		lower == "iket_dag.json" ||
		strings.HasSuffix(lower, ".iket_dag.json") ||
		strings.HasSuffix(lower, ".iket.dag.json")
}

func isIKETTraceFile(name string) bool {
	if isIKETDAGFile(name) {
		return false
	}
	lower := strings.ToLower(name)
	return lower == "iket.trace.json" ||
		lower == "iket_trace.json" ||
		strings.HasSuffix(lower, ".iket.json") ||
		strings.HasSuffix(lower, ".trace.json")
}

// IKET returns the IKET trace a capture carries and the name of the file it was
// read from, or (nil, "", nil) when the capture carries none. If two or more
// candidate IKET trace files exist in cap.Files, IKET fails closed with an
// error naming all candidates in sorted order.
func IKET(cap *cudacapture.Capture) (*iket.Trace, string, error) {
	if cap == nil || len(cap.Files) == 0 {
		return nil, "", nil
	}
	var candidates []string
	for name := range cap.Files {
		if isIKETTraceFile(name) {
			candidates = append(candidates, name)
		}
	}
	sort.Strings(candidates)
	switch len(candidates) {
	case 0:
		return nil, "", nil
	case 1:
		name := candidates[0]
		tr, err := iket.ParseTrace(bytes.NewReader(cap.Files[name]))
		if err != nil {
			return nil, name, fmt.Errorf("parse %s: %w", name, err)
		}
		return tr, name, nil
	default:
		return nil, "", fmt.Errorf("multiple IKET trace files in capture: %s", strings.Join(candidates, ", "))
	}
}

// IKETDAG returns the compile-time IKET dependency DAG a capture carries and
// the name of the file it was read from, or (nil, "", nil) when the capture
// carries none. If two or more candidate DAG files exist in cap.Files, IKETDAG
// fails closed with an error naming all candidates in sorted order.
func IKETDAG(cap *cudacapture.Capture) (*iket.DAG, string, error) {
	if cap == nil || len(cap.Files) == 0 {
		return nil, "", nil
	}
	var candidates []string
	for name := range cap.Files {
		if isIKETDAGFile(name) {
			candidates = append(candidates, name)
		}
	}
	sort.Strings(candidates)
	switch len(candidates) {
	case 0:
		return nil, "", nil
	case 1:
		name := candidates[0]
		dag, err := iket.ParseDAG(bytes.NewReader(cap.Files[name]))
		if err != nil {
			return nil, name, fmt.Errorf("parse %s: %w", name, err)
		}
		return dag, name, nil
	default:
		return nil, "", fmt.Errorf("multiple IKET DAG files in capture: %s", strings.Join(candidates, ", "))
	}
}
