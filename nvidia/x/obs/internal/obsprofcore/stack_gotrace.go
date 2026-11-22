package obsprofcore

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// MinGoGoroutineStallNs is the minimum duration of a goroutine Waiting or
// Syscall transition retained in GoTrace.GoroutineStalls (1 ms).
const MinGoGoroutineStallNs uint64 = 1_000_000

// GoTrace retains timestamped CPU samples, runtime spans, and clock calibration
// evidence. ClockStatus requires producer platform evidence and native clock
// validation. The caller must separately verify native process identity and
// unified clocks.
type GoTrace struct {
	InputSHA256        string          `json:"input_sha256"`
	Backend            string          `json:"backend"`
	SnapshotReadSkewNs uint64          `json:"snapshot_read_skew_ns,omitempty"`
	ClockUncertaintyNs uint64          `json:"clock_uncertainty_ns,omitempty"`
	ClockStatus        string          `json:"clock_status"`
	ClockSnapshots     []ClockSnapshot `json:"clock_snapshots"`
	Samples            []StackSample   `json:"samples"`
	Regions            []GoTraceSpan   `json:"regions,omitempty"`
	Tasks              []GoTraceSpan   `json:"tasks,omitempty"`
	GCPauses           []GoTraceSpan   `json:"gc_pauses,omitempty"`
	GoroutineStalls    []GoTraceSpan   `json:"goroutine_stalls,omitempty"`
	// Decoder is the receipt of the admitted decoder that produced the
	// parsed text, or nil when the text's provenance is unknown.
	Decoder *GoTraceDecode `json:"decoder,omitempty"`
}

// GoTraceSpan is a bounded interval extracted from a Go execution trace:
// a user region, task, GC/STW range, or goroutine blocking stall (>= 1 ms).
// Start and End are trace timestamps in nanoseconds on the clock domain
// reported by GoTrace.ClockStatus.
type GoTraceSpan struct {
	Kind      string `json:"kind"`                // "region", "task", "gc", "stall"
	Name      string `json:"name"`                // region/task/range name or stall label
	Start     uint64 `json:"start"`               // trace timestamp in ns
	End       uint64 `json:"end"`                 // trace timestamp in ns
	Goroutine uint64 `json:"goroutine,omitempty"` // goroutine ID, if scoped to a G
	TaskID    uint64 `json:"task_id,omitempty"`   // task ID for tasks and task-scoped regions
	ParentID  uint64 `json:"parent_id,omitempty"` // parent task ID for tasks (0 if none)
	Scope     string `json:"scope,omitempty"`     // range scope, e.g. "Goroutine(1)" or "None"
	State     string `json:"state,omitempty"`     // blocked state for stalls: "Waiting" or "Syscall"
	Reason    string `json:"reason,omitempty"`    // transition reason for stalls
}

// ClockSnapshot maps a Go trace timestamp to host monotonic nanoseconds.
type ClockSnapshot struct {
	Trace     uint64 `json:"trace"`
	Monotonic uint64 `json:"monotonic"`
}

var (
	goEventHeader   = regexp.MustCompile(`^M=(-?[0-9]+) P=(-?[0-9]+) G=(-?[0-9]+) ([A-Za-z]+) Time=([0-9]+)(.*)$`)
	goClockSnapshot = regexp.MustCompile(` Trace=([0-9]+) Mono=([0-9]+) `)
	go127VersionRe  = regexp.MustCompile(`^go1\.27(\.[0-9]+)?$`)
)

// isSupportedGo127Version reports whether version is an exact Go 1.27
// release string ("go1.27" or "go1.27.N").
func isSupportedGo127Version(version string) bool {
	return go127VersionRe.MatchString(version)
}

// ReadGoTraceDebug reads the text printed by cmd/trace -d=parsed. The input is
// unidentified text: its provenance comes only from GoTrace.Decoder, which
// ReadGoTraceDebug never sets (see GoTraceDecoder.Analyze). Frames are
// retained leaf first; samples are CPU samples, not wall snapshots or
// submission stacks.
//
// Alongside Sync clock snapshots and StackSample events, ReadGoTraceDebug
// extracts paired RangeBegin/RangeEnd (GC/STW and user ranges),
// RegionBegin/RegionEnd (runtime/trace user regions), TaskBegin/TaskEnd, and
// goroutine StateTransition blocking stalls (Waiting/Syscall >= 1 ms).
func ReadGoTraceDebug(rd io.Reader, identity StackRecord, limits StackLimits) (*GoTrace, error) {
	l := limits.defaults()
	s := bufio.NewScanner(io.LimitReader(rd, l.Bytes+1))
	s.Buffer(make([]byte, 4096), 1<<20)
	out := &GoTrace{Backend: "go trace -d=parsed text", ClockStatus: "unavailable"}
	var size int64
	var sample *StackSample
	var inStack bool
	var pending string

	type rangeKey struct {
		name  string
		scope string
	}
	type openRange struct {
		start uint64
		gid   uint64
	}
	type regionKey struct {
		gid    uint64
		taskID uint64
		name   string
	}
	type openTask struct {
		name   string
		parent uint64
		start  uint64
		gid    uint64
	}
	type openStall struct {
		state  string
		reason string
		start  uint64
	}

	openRanges := make(map[rangeKey][]openRange)
	openRegions := make(map[regionKey][]uint64)
	openTasks := make(map[uint64]openTask)
	openStalls := make(map[uint64]openStall)
	var spanCount int
	appendSpan := func(dst *[]GoTraceSpan, span GoTraceSpan) {
		if spanCount >= l.Records {
			return
		}
		*dst = append(*dst, span)
		spanCount++
	}

	finish := func() error {
		if sample == nil {
			return nil
		}
		if pending != "" {
			return fmt.Errorf("incomplete Go CPU sample frame")
		}
		if len(sample.Frames) == 0 {
			return fmt.Errorf("go CPU sample missing stack")
		}
		out.Samples = append(out.Samples, *sample)
		if len(out.Samples) > l.Records {
			return fmt.Errorf("go CPU sample limit exceeded")
		}
		sample = nil
		inStack = false
		return nil
	}
	for s.Scan() {
		line := s.Text()
		size += int64(len(line) + 1)
		if size > l.Bytes {
			return nil, fmt.Errorf("go trace debug byte limit exceeded")
		}
		if strings.Contains(line, " StackSample ") && !goEventHeader.MatchString(line) {
			return nil, fmt.Errorf("invalid Go sample event")
		}
		if m := goEventHeader.FindStringSubmatch(line); m != nil {
			if err := finish(); err != nil {
				return nil, err
			}
			kind := m[4]
			rest := m[6]
			if kind == "Sync" {
				if c := goClockSnapshot.FindStringSubmatch(rest); c != nil {
					a, _ := strconv.ParseUint(c[1], 10, 64)
					b, _ := strconv.ParseUint(c[2], 10, 64)
					out.ClockSnapshots = append(out.ClockSnapshots, ClockSnapshot{a, b})
				}
				continue
			}
			if kind == "StackSample" {
				if identity.PID <= 0 || identity.Process == "" {
					return nil, fmt.Errorf("missing Go trace process identity")
				}
				ts, err := strconv.ParseUint(m[5], 10, 64)
				if err != nil {
					return nil, err
				}
				tid, _ := strconv.ParseUint(m[1], 10, 64)
				gid, _ := strconv.ParseUint(m[3], 10, 64)
				sample = &StackSample{Version: 1, Type: "sample", Process: identity.Process, PID: identity.PID, Session: identity.Session, Generation: identity.Generation, Language: "go", TID: tid, Goroutine: gid, Time: ts, TraceTime: ts, Clock: "go_trace", Status: "clock_unavailable", Provenance: "cpu_sample"}
				continue
			}
			ts, err := strconv.ParseUint(m[5], 10, 64)
			if err != nil {
				continue
			}
			var gid uint64
			if !strings.HasPrefix(m[3], "-") {
				gid, _ = strconv.ParseUint(m[3], 10, 64)
			}
			switch kind {
			case "RangeBegin", "RangeActive":
				name, ok := parseGoTraceField(rest, "Name")
				if !ok || name == "" {
					continue
				}
				scope, _ := parseGoTraceField(rest, "Scope")
				if gid == 0 {
					gid = parseGoTraceScopeGoroutine(scope)
				}
				key := rangeKey{name: name, scope: scope}
				if kind == "RangeActive" && len(openRanges[key]) > 0 {
					continue
				}
				openRanges[key] = append(openRanges[key], openRange{start: ts, gid: gid})
			case "RangeEnd":
				name, ok := parseGoTraceField(rest, "Name")
				if !ok || name == "" {
					continue
				}
				scope, _ := parseGoTraceField(rest, "Scope")
				key := rangeKey{name: name, scope: scope}
				stack := openRanges[key]
				if len(stack) == 0 {
					continue
				}
				open := stack[len(stack)-1]
				if len(stack) == 1 {
					delete(openRanges, key)
				} else {
					openRanges[key] = stack[:len(stack)-1]
				}
				if ts < open.start {
					continue
				}
				spanGid := open.gid
				if spanGid == 0 {
					spanGid = gid
				}
				if isGCRangeName(name) {
					appendSpan(&out.GCPauses, GoTraceSpan{
						Kind:      "gc",
						Name:      name,
						Start:     open.start,
						End:       ts,
						Goroutine: spanGid,
						Scope:     scope,
					})
				} else {
					appendSpan(&out.Regions, GoTraceSpan{
						Kind:      "region",
						Name:      name,
						Start:     open.start,
						End:       ts,
						Goroutine: spanGid,
						Scope:     scope,
					})
				}
			case "RegionBegin":
				name, ok := parseGoTraceField(rest, "Type")
				if !ok || name == "" {
					continue
				}
				var taskID uint64
				if rawTask, ok := parseGoTraceField(rest, "Task"); ok {
					taskID, _ = strconv.ParseUint(rawTask, 10, 64)
				}
				key := regionKey{gid: gid, taskID: taskID, name: name}
				openRegions[key] = append(openRegions[key], ts)
			case "RegionEnd":
				name, ok := parseGoTraceField(rest, "Type")
				if !ok || name == "" {
					continue
				}
				var taskID uint64
				if rawTask, ok := parseGoTraceField(rest, "Task"); ok {
					taskID, _ = strconv.ParseUint(rawTask, 10, 64)
				}
				key := regionKey{gid: gid, taskID: taskID, name: name}
				stack := openRegions[key]
				if len(stack) == 0 {
					continue
				}
				start := stack[len(stack)-1]
				if len(stack) == 1 {
					delete(openRegions, key)
				} else {
					openRegions[key] = stack[:len(stack)-1]
				}
				if ts < start {
					continue
				}
				appendSpan(&out.Regions, GoTraceSpan{
					Kind:      "region",
					Name:      name,
					Start:     start,
					End:       ts,
					Goroutine: gid,
					TaskID:    taskID,
				})
			case "TaskBegin":
				rawID, ok := parseGoTraceField(rest, "ID")
				if !ok {
					continue
				}
				id, err := strconv.ParseUint(rawID, 10, 64)
				if err != nil {
					continue
				}
				name, _ := parseGoTraceField(rest, "Type")
				var parent uint64
				if rawParent, ok := parseGoTraceField(rest, "Parent"); ok {
					p, err := strconv.ParseUint(rawParent, 10, 64)
					if err == nil && p != math.MaxUint64 {
						parent = p
					}
				}
				openTasks[id] = openTask{name: name, parent: parent, start: ts, gid: gid}
			case "TaskEnd":
				rawID, ok := parseGoTraceField(rest, "ID")
				if !ok {
					continue
				}
				id, err := strconv.ParseUint(rawID, 10, 64)
				if err != nil {
					continue
				}
				open, ok := openTasks[id]
				if !ok {
					continue
				}
				delete(openTasks, id)
				if ts < open.start {
					continue
				}
				name := open.name
				if name == "" {
					name, _ = parseGoTraceField(rest, "Type")
				}
				appendSpan(&out.Tasks, GoTraceSpan{
					Kind:      "task",
					Name:      name,
					Start:     open.start,
					End:       ts,
					Goroutine: open.gid,
					TaskID:    id,
					ParentID:  open.parent,
				})
			case "StateTransition":
				rawGoID, ok := parseGoTraceField(rest, "GoID")
				if !ok {
					continue
				}
				goID, err := strconv.ParseUint(rawGoID, 10, 64)
				if err != nil {
					continue
				}
				_, to, ok := parseGoTraceTransition(rest)
				if !ok {
					continue
				}
				reason, _ := parseGoTraceField(rest, "Reason")
				if open, wasOpen := openStalls[goID]; wasOpen && to != open.state {
					delete(openStalls, goID)
					if ts >= open.start && ts-open.start >= MinGoGoroutineStallNs {
						name := open.reason
						if name == "" {
							name = open.state
						}
						appendSpan(&out.GoroutineStalls, GoTraceSpan{
							Kind:      "stall",
							Name:      name,
							Start:     open.start,
							End:       ts,
							Goroutine: goID,
							State:     open.state,
							Reason:    open.reason,
						})
					}
				}
				if to == "Waiting" || to == "Syscall" {
					openStalls[goID] = openStall{state: to, reason: reason, start: ts}
				}
			}
			continue
		}
		if sample == nil {
			continue
		}
		if line == "Stack=" {
			if inStack {
				return nil, fmt.Errorf("duplicate Go sample stack")
			}
			inStack = true
			continue
		}
		if !inStack {
			if line != "" {
				return nil, fmt.Errorf("unexpected Go sample data")
			}
			continue
		}
		if line == "" {
			continue
		}
		if pending == "" {
			if !strings.HasPrefix(line, "\t") || strings.HasPrefix(line, "\t\t") {
				return nil, fmt.Errorf("invalid Go stack function")
			}
			i := strings.LastIndex(line, " @ 0x")
			if i <= 1 {
				return nil, fmt.Errorf("invalid Go stack function")
			}
			pending = line[1:i]
			continue
		}
		if !strings.HasPrefix(line, "\t\t") {
			return nil, fmt.Errorf("invalid Go stack location")
		}
		loc := strings.TrimPrefix(line, "\t\t")
		i := strings.LastIndexByte(loc, ':')
		if i < 0 {
			return nil, fmt.Errorf("invalid Go stack location")
		}
		n, err := strconv.ParseUint(loc[i+1:], 10, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid Go stack line")
		}
		sample.Frames = append(sample.Frames, StackFrame{Function: pending, File: loc[:i], Line: uint32(n)})
		pending = ""
		if len(sample.Frames) > l.Frames {
			return nil, fmt.Errorf("go stack frame limit exceeded")
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	if err := finish(); err != nil {
		return nil, err
	}

	return out, nil
}

// parseGoTraceField extracts the value of key=... from the trailing fields of
// a cmd/trace -d=parsed event line, unquoting Go-quoted strings.
func parseGoTraceField(rest, key string) (string, bool) {
	prefix := key + "="
	for i := 0; i < len(rest); {
		for i < len(rest) && rest[i] == ' ' {
			i++
		}
		if i >= len(rest) {
			return "", false
		}
		if strings.HasPrefix(rest[i:], prefix) {
			val := rest[i+len(prefix):]
			if len(val) > 0 && val[0] == '"' {
				end := scanGoQuoted(val)
				if end < 0 {
					return "", false
				}
				u, err := strconv.Unquote(val[:end])
				if err != nil {
					return "", false
				}
				return u, true
			}
			end := strings.IndexByte(val, ' ')
			if end < 0 {
				return val, true
			}
			return val[:end], true
		}
		// Skip current token (respecting quoted values).
		for i < len(rest) && rest[i] != ' ' {
			if rest[i] == '"' {
				end := scanGoQuoted(rest[i:])
				if end < 0 {
					return "", false
				}
				i += end
				continue
			}
			i++
		}
	}
	return "", false
}

// scanGoQuoted returns the index immediately after the closing quote of a
// double-quoted Go string literal starting at s[0], or -1 if unterminated.
func scanGoQuoted(s string) int {
	if len(s) == 0 || s[0] != '"' {
		return -1
	}
	for i := 1; i < len(s); i++ {
		if s[i] == '\\' {
			i++
			continue
		}
		if s[i] == '"' {
			return i + 1
		}
	}
	return -1
}

// parseGoTraceTransition finds a "From->To" token outside quoted values.
func parseGoTraceTransition(rest string) (from, to string, ok bool) {
	for i := 0; i < len(rest); {
		for i < len(rest) && rest[i] == ' ' {
			i++
		}
		if i >= len(rest) {
			return "", "", false
		}
		start := i
		for i < len(rest) && rest[i] != ' ' {
			if rest[i] == '"' {
				end := scanGoQuoted(rest[i:])
				if end < 0 {
					return "", "", false
				}
				i += end
				continue
			}
			i++
		}
		tok := rest[start:i]
		if !strings.ContainsRune(tok, '=') {
			if f, t, found := strings.Cut(tok, "->"); found && f != "" && t != "" {
				return f, t, true
			}
		}
	}
	return "", "", false
}

func parseGoTraceScopeGoroutine(scope string) uint64 {
	if !strings.HasPrefix(scope, "Goroutine(") || !strings.HasSuffix(scope, ")") {
		return 0
	}
	id, err := strconv.ParseUint(scope[len("Goroutine("):len(scope)-1], 10, 64)
	if err != nil {
		return 0
	}
	return id
}

func isGCRangeName(name string) bool {
	if name == "GC" || strings.HasPrefix(name, "GC ") || strings.HasPrefix(name, "stop-the-world") || strings.HasPrefix(name, "mark assist") {
		return true
	}
	lower := strings.ToLower(name)
	return strings.Contains(lower, "stw") || strings.Contains(lower, "stop-the-world") || strings.Contains(lower, "gc ")
}

// QualifyGoMonotonic checks the producer's platform, Go 1.27.x version, and
// clock snapshots. Go 1.27.x on Linux records nanotime (CLOCK_MONOTONIC)
// divided by 64; parsed timestamps retain that quantization. Snapshot clocks
// are read separately, so their observed skew is retained without treating it
// as an offset.
// A caller must still verify the exact native process generation and its
// unified-clock capability before placing samples or spans on native timeline
// tracks.
func QualifyGoMonotonic(out *GoTrace, goos, version string) error {
	if out == nil {
		return fmt.Errorf("go trace is nil")
	}
	if goos != "linux" || !isSupportedGo127Version(version) {
		return fmt.Errorf("unsupported Go trace producer clock")
	}
	if len(out.ClockSnapshots) == 0 {
		return fmt.Errorf("go trace clock snapshot unavailable")
	}
	for _, c := range out.ClockSnapshots {
		if c.Trace == 0 || c.Monotonic == 0 {
			return fmt.Errorf("invalid Go trace clock snapshot")
		}
		var skew uint64
		if c.Trace > c.Monotonic {
			skew = c.Trace - c.Monotonic
		} else {
			skew = c.Monotonic - c.Trace
		}
		if skew > out.SnapshotReadSkewNs {
			out.SnapshotReadSkewNs = skew
		}
	}

	for i := range out.Samples {
		r := &out.Samples[i]
		r.Time = r.TraceTime
		r.Clock = "monotonic"
		r.Status = "native_clock_verification_required"
	}
	out.ClockStatus = "linux_monotonic"
	out.ClockUncertaintyNs = 64
	return nil
}
