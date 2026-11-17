package otlp

import (
	"fmt"
	"strconv"
	"strings"
)

// ParseTraceparent parses a W3C Trace Context header. It rejects zero IDs,
// uppercase hexadecimal, version ff, and version-00 extensions. Unknown
// versions retain the known prefix; unknown flag bits do not affect sampled.
func ParseTraceparent(hdr string) (traceID, spanID string, sampled bool, err error) {
	h := strings.Trim(hdr, " \t")
	bad := func() (string, string, bool, error) {
		return "", "", false, fmt.Errorf("cudaotlp: invalid traceparent")
	}
	if len(h) < 55 || h[2] != '-' || h[35] != '-' || h[52] != '-' || !lowerHex(h[:2]) || h[:2] == "ff" {
		return bad()
	}
	if h[:2] == "00" && len(h) != 55 {
		return bad()
	}
	if len(h) > 55 && h[55] != '-' {
		return bad()
	}
	tid, sid := h[3:35], h[36:52]
	if !lowerHex(tid) || !lowerHex(sid) || !lowerHex(h[53:55]) {
		return bad()
	}
	if _, e := decodeWireID(tid, 16); e != nil {
		return bad()
	}
	if _, e := decodeWireID(sid, 8); e != nil {
		return bad()
	}
	flags, _ := strconv.ParseUint(h[53:55], 16, 8)
	return tid, sid, flags&1 != 0, nil
}

// FormatTraceparent formats a version-00 header with canonical lowercase IDs.
// It returns an empty string if either ID is malformed or all zero.
func FormatTraceparent(traceID, spanID string, sampled bool) string {
	if _, err := decodeWireID(traceID, 16); err != nil {
		return ""
	}
	if _, err := decodeWireID(spanID, 8); err != nil {
		return ""
	}
	flags := "00"
	if sampled {
		flags = "01"
	}
	return "00-" + strings.ToLower(traceID) + "-" + strings.ToLower(spanID) + "-" + flags
}
func lowerHex(s string) bool {
	for i := range s {
		if !(s[i] >= '0' && s[i] <= '9' || s[i] >= 'a' && s[i] <= 'f') {
			return false
		}
	}
	return true
}

// TraceStateValue validates a W3C tracestate list and returns the value for
// key, or an empty string when absent. Empty list members are accepted. Values
// may contain semicolons and colons, but cannot contain commas or equals signs.
func TraceStateValue(state, key string) (string, error) {
	seen := make(map[string]bool)
	found := ""
	for _, member := range strings.Split(state, ",") {
		member = strings.Trim(member, " \t")
		if member == "" {
			continue
		}
		k, v, ok := strings.Cut(member, "=")
		if !ok || !traceStateKey(k) || seen[k] || len(seen) == 32 || len(v) == 0 || len(v) > 256 || v[len(v)-1] == ' ' {
			return "", fmt.Errorf("cudaotlp: invalid tracestate member")
		}
		for i := range v {
			if v[i] < 0x20 || v[i] > 0x7e || v[i] == '=' {
				return "", fmt.Errorf("cudaotlp: invalid tracestate value")
			}
		}
		seen[k] = true
		if k == key {
			found = v
		}
	}
	return found, nil
}
func traceStateKey(s string) bool {
	if len(s) == 0 || len(s) > 256 {
		return false
	}
	tenant, system, multi := strings.Cut(s, "@")
	if multi {
		if len(tenant) > 241 || len(system) == 0 || len(system) > 14 || system[0] < 'a' || system[0] > 'z' {
			return false
		}
	} else {
		if s[0] < 'a' || s[0] > 'z' {
			return false
		}
	}
	valid := func(part string) bool {
		if len(part) == 0 {
			return false
		}
		for i := range part {
			c := part[i]
			if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || i > 0 && strings.ContainsRune("_-*/", rune(c))) {
				return false
			}
		}
		return true
	}
	return valid(tenant) && (!multi || valid(system))
}

// SpanLink links an operation to another trace's active span, for example one
// request participating in a multi-request batch. IDs must be nonzero hex.
type SpanLink struct {
	TraceID    string         `json:"trace_id"`
	SpanID     string         `json:"span_id"`
	TraceState string         `json:"trace_state,omitempty"`
	Attrs      map[string]any `json:"attrs,omitempty"`
}

func (l SpanLink) validate() error {
	if _, err := decodeWireID(l.TraceID, 16); err != nil {
		return fmt.Errorf("link trace_id: %w", err)
	}
	if _, err := decodeWireID(l.SpanID, 8); err != nil {
		return fmt.Errorf("link span_id: %w", err)
	}
	if _, err := TraceStateValue(l.TraceState, ""); err != nil {
		return err
	}
	return checkWireAttrs(l.Attrs)
}
func validateLinks(links []SpanLink) error {
	for i, l := range links {
		if err := l.validate(); err != nil {
			return fmt.Errorf("cudaotlp: link %d: %w", i, err)
		}
	}
	return nil
}
