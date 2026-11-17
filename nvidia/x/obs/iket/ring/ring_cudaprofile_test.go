package ring

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os/exec"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// record appends e to b the way cudaprofile_end does: reserve a slot in
// ring e.SM % rings, then write the slot if the ring has room.
func record(b []byte, e Event) {
	le := binary.LittleEndian
	rings, capacity := int(le.Uint32(b[8:])), int(le.Uint32(b[12:]))
	r := int(e.SM) % rings
	off := headerSize + counterSize*r
	slot := le.Uint64(b[off:])
	le.PutUint64(b[off:], slot+1)
	if slot >= uint64(capacity) {
		return
	}
	s := b[headerSize+counterSize*rings+(r*capacity+int(slot))*EventSize:]
	le.PutUint64(s[0:], e.Start)
	le.PutUint64(s[8:], e.End)
	le.PutUint32(s[16:], e.SM)
	le.PutUint32(s[20:], e.Block)
	le.PutUint16(s[24:], e.ID)
	le.PutUint16(s[26:], e.Warp)
	le.PutUint32(s[28:], seal)
}

// sample is a capture of two phases on three SMs, two of which share
// ring 0 of three.
var sample = []Event{
	{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1},
	{Start: 1500, End: 2200, SM: 0, Block: 0, Warp: 0, ID: 2},
	{Start: 1100, End: 1600, SM: 4, Block: 1, Warp: 1, ID: 1},
	{Start: 1600, End: 1600, SM: 4, Block: 1, Warp: 1, ID: 2},
	{Start: 1050, End: 3000, SM: 3, Block: 2, Warp: 0, ID: 1},
}

func sampleBuffer(t *testing.T) []byte {
	t.Helper()
	b, err := NewBuffer(Config{Rings: 3, Capacity: 4})
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range sample {
		record(b, e)
	}
	return b
}

func TestConfigSize(t *testing.T) {
	for _, tt := range []struct {
		name string
		c    Config
		want int // 0 means an error
	}{
		{"one", Config{1, 1}, 32 + 8 + 32},
		{"gb10", Config{48, 1024}, 32 + 48*8 + 48*1024*32},
		{"zero rings", Config{0, 4}, 0},
		{"zero capacity", Config{4, 0}, 0},
		{"negative", Config{-1, 4}, 0},
		{"rings over uint32", Config{1 << 32, 1}, 0},
		{"overflow", Config{1<<32 - 1, 1<<32 - 1}, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.c.Size()
			if tt.want == 0 {
				if err == nil {
					t.Fatalf("Size() = %d, want error", got)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("Size() = %d, %v; want %d", got, err, tt.want)
			}
			b, err := NewBuffer(tt.c)
			if err != nil || len(b) != got {
				t.Fatalf("NewBuffer: %d bytes, %v; want %d", len(b), err, got)
			}
		})
	}
}

func TestDecodeRoundTrip(t *testing.T) {
	tr, err := Decode(sampleBuffer(t))
	if err != nil {
		t.Fatal(err)
	}
	want := slices.Clone(sample)
	slices.SortFunc(want, compareEvents)
	if !reflect.DeepEqual(tr.Events, want) {
		t.Errorf("events:\n got %v\nwant %v", tr.Events, want)
	}
	if tr.Dropped != 0 || tr.Config != (Config{3, 4}) {
		t.Errorf("dropped %d, config %+v; want 0, {3 4}", tr.Dropped, tr.Config)
	}
}

// TestDecodeRejects mutates a valid capture and checks that each
// mutation is refused outright, not decoded as a capture with events.
func TestDecodeRejects(t *testing.T) {
	le := binary.LittleEndian
	const events = headerSize + 3*counterSize // first slot of ring 0
	for _, tt := range []struct {
		name   string
		mutate func([]byte) []byte
		want   string
	}{
		{"nil", func([]byte) []byte { return nil }, "shorter than its header"},
		{"short", func(b []byte) []byte { return b[:headerSize-1] }, "shorter than its header"},
		{"zeroed", func(b []byte) []byte { return make([]byte, len(b)) }, "bad magic"},
		{"magic", func(b []byte) []byte { b[0] ^= 1; return b }, "bad magic"},
		{"version", func(b []byte) []byte { le.PutUint32(b[4:], 2); return b }, "version"},
		{"event size", func(b []byte) []byte { le.PutUint32(b[16:], 16); return b }, "event size"},
		{"reserved", func(b []byte) []byte { b[24] = 1; return b }, "reserved"},
		{"zero rings", func(b []byte) []byte { le.PutUint32(b[8:], 0); return b }, "invalid config"},
		{"more rings", func(b []byte) []byte { le.PutUint32(b[8:], 4); return b }, "want"},
		{"truncated", func(b []byte) []byte { return b[:len(b)-1] }, "want"},
		{"extended", func(b []byte) []byte { return append(b, 0) }, "want"},
		{"seal", func(b []byte) []byte { b[events+28] ^= 0x80; return b }, "not sealed"},
		{"end before start", func(b []byte) []byte { le.PutUint64(b[events+8:], 999); return b }, "before start"},
		{"start zero", func(b []byte) []byte { le.PutUint64(b[events:], 0); return b }, "start is zero"},
		{"wrong ring", func(b []byte) []byte { le.PutUint32(b[events+16:], 1); return b }, "belongs to ring 1"},
		{"count raised", func(b []byte) []byte { le.PutUint64(b[headerSize:], 4); return b }, "not sealed"},
		{"count lowered", func(b []byte) []byte { le.PutUint64(b[headerSize:], 1); return b }, "not zero"},
		{"garbage past count", func(b []byte) []byte { b[len(b)-1] = 1; return b }, "not zero"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tr, err := Decode(tt.mutate(sampleBuffer(t)))
			if err == nil || tr != nil {
				t.Fatalf("Decode = %v, %v; want nil and an error", tr, err)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %q, want it to mention %q", err, tt.want)
			}
		})
	}
}

func TestDecodeEmpty(t *testing.T) {
	b, err := NewBuffer(Config{Rings: 2, Capacity: 2})
	if err != nil {
		t.Fatal(err)
	}
	tr, err := Decode(b)
	if !errors.Is(err, ErrNoEvents) {
		t.Fatalf("Decode(fresh buffer) error = %v, want ErrNoEvents", err)
	}
	if len(tr.Events) != 0 || tr.Dropped != 0 {
		t.Errorf("fresh buffer decoded to %d events, %d dropped", len(tr.Events), tr.Dropped)
	}
	if err := tr.WriteChromeTrace(new(bytes.Buffer), nil); !errors.Is(err, ErrNoEvents) {
		t.Errorf("WriteChromeTrace(empty) = %v, want ErrNoEvents", err)
	}
}

func TestDecodeDrops(t *testing.T) {
	b, err := NewBuffer(Config{Rings: 2, Capacity: 2})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 5 {
		record(b, Event{Start: uint64(100 + i), End: uint64(200 + i), SM: 2, ID: uint16(i)})
	}
	record(b, Event{Start: 100, End: 150, SM: 1})
	tr, err := Decode(b)
	var de *DropError
	if !errors.As(err, &de) || de.Dropped != 3 {
		t.Fatalf("Decode error = %v, want a DropError of 3", err)
	}
	if tr == nil || len(tr.Events) != 3 || tr.Dropped != 3 {
		t.Fatalf("trace %+v, want 3 events and 3 dropped", tr)
	}
	if ids := []uint16{tr.Events[1].ID, tr.Events[2].ID}; !reflect.DeepEqual(ids, []uint16{0, 1}) {
		t.Errorf("ring 0 kept ids %v, want the first two, [0 1]", ids)
	}
	var out bytes.Buffer
	if err := tr.WriteChromeTrace(&out, nil); err != nil {
		t.Fatal(err)
	}
	var doc ringChromeDoc
	if err := json.Unmarshal(out.Bytes(), &doc); err != nil {
		t.Fatal(err)
	}
	if doc.OtherData["dropped"] != float64(3) {
		t.Errorf("otherData.dropped = %v, want 3", doc.OtherData["dropped"])
	}
	if e := doc.TraceEvents[0]; e.Ph != "i" || !strings.Contains(e.Name, "3 events dropped") {
		t.Errorf("first event %+v, want the global drop instant", e)
	}
}

type ringChromeDoc struct {
	DisplayTimeUnit string            `json:"displayTimeUnit"`
	OtherData       map[string]any    `json:"otherData"`
	TraceEvents     []ringChromeEvent `json:"traceEvents"`
}

type ringChromeEvent struct {
	Ph   string         `json:"ph"`
	S    string         `json:"s,omitempty"`
	Name string         `json:"name"`
	Pid  *int64         `json:"pid"`
	Tid  *int64         `json:"tid"`
	Ts   *float64       `json:"ts"`
	Dur  *float64       `json:"dur"`
	Args map[string]any `json:"args"`
}

func TestWriteChromeTrace(t *testing.T) {
	tr, err := Decode(sampleBuffer(t))
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := tr.WriteChromeTrace(&out, map[uint16]string{1: "load", 2: `mma "k"`}); err != nil {
		t.Fatal(err)
	}
	var doc ringChromeDoc
	dec := json.NewDecoder(&out)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&doc); err != nil {
		t.Fatalf("output is not trace JSON: %v\n%s", err, out.String())
	}
	if doc.DisplayTimeUnit != "ns" || doc.OtherData["origin_ns"] != "1000" || doc.OtherData["events"] != float64(5) || doc.OtherData["dropped"] != float64(0) {
		t.Errorf("header %q %v", doc.DisplayTimeUnit, doc.OtherData)
	}
	processes := map[int64]string{}
	threads := map[[2]int64]string{}
	type span struct {
		pid, tid int64
		ph       string
		name     string
		ts, dur  float64
	}
	var spans []span
	for _, e := range doc.TraceEvents {
		switch {
		case e.Ph == "M" && e.Name == "process_name":
			processes[*e.Pid] = e.Args["name"].(string)
		case e.Ph == "M" && e.Name == "thread_name":
			threads[[2]int64{*e.Pid, *e.Tid}] = e.Args["name"].(string)
		case e.Ph == "M" && e.Name == "process_sort_index":
		case e.Ph == "X":
			spans = append(spans, span{*e.Pid, *e.Tid, "X", e.Name, *e.Ts, *e.Dur})
		case e.Ph == "i" && e.S == "t":
			if e.Dur != nil {
				t.Errorf("instant marker has unexpected dur %v", *e.Dur)
			}
			spans = append(spans, span{*e.Pid, *e.Tid, "i", e.Name, *e.Ts, 0})
		default:
			t.Errorf("unexpected event %+v", e)
		}
	}
	if want := map[int64]string{0: "SM 0", 3: "SM 3", 4: "SM 4"}; !reflect.DeepEqual(processes, want) {
		t.Errorf("processes %v, want %v", processes, want)
	}
	if want := map[[2]int64]string{{0, 0}: "block 0 warp 0", {3, 64}: "block 2 warp 0", {4, 33}: "block 1 warp 1"}; !reflect.DeepEqual(threads, want) {
		t.Errorf("threads %v, want %v", threads, want)
	}
	want := []span{
		{0, 0, "X", "load", 0, 0.5},
		{0, 0, "X", `mma "k"`, 0.5, 0.7},
		{3, 64, "X", "load", 0.05, 1.95},
		{4, 33, "X", "load", 0.1, 0.5},
		{4, 33, "i", `mma "k"`, 0.6, 0},
	}
	if !reflect.DeepEqual(spans, want) {
		t.Errorf("spans:\n got %v\nwant %v", spans, want)
	}
}

func TestWriteChromeTraceUnnamed(t *testing.T) {
	tr := &Trace{Config: Config{1, 1}, Events: []Event{{Start: 5, End: 1005, ID: 7}}}
	var out bytes.Buffer
	if err := tr.WriteChromeTrace(&out, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"name":"id 7","pid":0,"tid":0,"ts":0.000,"dur":1.000`) {
		t.Errorf("unnamed span not written as id 7:\n%s", out.String())
	}
}

func TestNoIKETDependency(t *testing.T) {
	out, err := exec.Command("go", "list", "-f", `{{join .Deps "\n"}}`, ".").CombinedOutput()
	if err != nil {
		t.Fatalf("go list: %v\n%s", err, out)
	}
	for _, dep := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if dep == "github.com/tmc/lib/nvidia/x/obs/iket" || dep == "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace" {
			t.Fatalf("ring must not depend on %s", dep)
		}
	}
}
