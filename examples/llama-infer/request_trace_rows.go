//go:build !tpu

package main

import (
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"strconv"
)

// traceRowBinding is frozen before the step launches. Row indexes address the
// actual input rows, not graph padding or the gathered output/single-row arrays.
type traceRowBinding struct {
	Row, Slot, Pos                         int
	RequestID, TraceID, SpanID, TraceState string
}

func requestRowLinks(rows []traceRowBinding) []cudaotlp.SpanLink {
	links := make([]cudaotlp.SpanLink, 0, len(rows))
	for _, r := range rows {
		links = append(links, cudaotlp.SpanLink{TraceID: r.TraceID, SpanID: r.SpanID, TraceState: r.TraceState, Attrs: map[string]any{"batch.row": r.Row, "request.id": r.RequestID, "slot_id": r.Slot, "seq.pos": r.Pos}})
	}
	return links
}

func traceCoordinate(attrs map[string]any, key string) (int, bool) {
	switch v := attrs[key].(type) {
	case int:
		return v, true
	case int32:
		return int(v), true
	case int64:
		if int64(int(v)) == v {
			return int(v), true
		}
	case json.Number:
		i, e := strconv.ParseInt(string(v), 10, 64)
		if e == nil && int64(int(i)) == i {
			return int(i), true
		}
	}
	return 0, false
}
