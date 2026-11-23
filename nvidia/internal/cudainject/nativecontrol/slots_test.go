package nativecontrol_test

import (
	"bufio"
	"encoding/json"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// launchSlots is the producer's launch-slot accounting, in the finalized
// record and in every window.
type launchSlots struct {
	Capacity    uint64 `json:"capacity"`
	Launches    uint64 `json:"launches"`
	Hits        uint64 `json:"hits"`
	Overwritten uint64 `json:"overwritten"`
	Unfilled    uint64 `json:"unfilled"`
	ExitMisses  uint64 `json:"exit_misses"`
}

// windowRecord is one window as the producer wrote it.
type windowRecord struct {
	Window          uint64      `json:"window"`
	Final           bool        `json:"final"`
	Idle            bool        `json:"idle"`
	Start           uint64      `json:"start"`
	End             uint64      `json:"end"`
	ActivityOffered uint64      `json:"activity_offered"`
	ActivityDropped uint64      `json:"activity_dropped"`
	APIOffered      uint64      `json:"api_offered"`
	APIDropped      uint64      `json:"api_dropped"`
	ExternalOffered uint64      `json:"external_offered"`
	ExternalDropped uint64      `json:"external_dropped"`
	NativeDropped   uint64      `json:"native_dropped"`
	LaunchSlots     launchSlots `json:"launch_slots"`

	APIUnreferenced  map[string]uint64 `json:"api_unreferenced"`
	BuffersExhausted uint64            `json:"buffers_exhausted"`
	BuffersHighWater uint64            `json:"buffers_high_water"`
}

// TestLaunchSlotOverwrites has T threads launch into one slot table and
// then decodes every kernel record after every launch, the largest lag a run
// can have. With N launches and S slots, the records of the first N-S launches
// find a later launch in their slot, so overwritten is exactly max(0, N-S)
// whatever order the threads ran in, and the rest are hits.
//
// The counters are taken as each record is decoded, before it is queued for
// the journal. The queue may drop a record when the drain falls behind, as it
// does on a loaded host, so the journal is checked record by record rather
// than by count: launch c hits exactly when c > N-S, and a hit carries the
// module of its own launch, so a slot torn between two launches, or one left
// holding an older launch, shows on the record it misjoins. Every launch's
// record is either in the journal or counted as dropped.
func TestLaunchSlotOverwrites(t *testing.T) {
	// Seven threads, so the launches that share a slot come from different
	// threads; each launches newest first, so a slot's older launch is
	// stored after its newer one.
	const threads, per = 7, 2341 // 16387 launches
	n := uint64(threads * per)
	for _, tt := range []struct {
		name    string
		slots   uint64
		defines []string
	}{
		{name: "small", slots: 8192, defines: []string{"-DLAUNCH_SLOTS=8192"}},
		{name: "default", slots: 1 << 17},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bin := controlBinary(t, tt.defines...)
			slots := tt.slots
			result, status, captures := runBuilt(t, bin, []string{"CUDAPROF_MODULES=1"}, "launch-slots", strconv.Itoa(threads), strconv.Itoa(per))
			if status.ExitStatus() != 0 || uint64(result.Offered) != n {
				t.Fatalf("harness exited %v having offered %d kernels, want 0 and %d", status, result.Offered, n)
			}
			c := only(t, captures)
			if c.finalized == nil {
				t.Fatal("no finalized record")
			}
			got := c.finalized.LaunchSlots
			wantOver := uint64(0)
			if n > slots {
				wantOver = n - slots
			}
			want := launchSlots{Capacity: slots, Launches: n, Hits: n - wantOver, Overwritten: wantOver}
			if got != want {
				t.Errorf("launch_slots = %+v, want %+v", got, want)
			}
			t.Logf("slots=%d launches=%d overwritten=%d", slots, n, got.Overwritten)
			seen := make(map[uint32]bool)
			wrong := 0
			for _, k := range c.moduleKernels {
				cr := k.Correlation
				if cr == 0 || uint64(cr) > n || seen[cr] {
					t.Errorf("kernel record for correlation %d: not one launch of 1..%d", cr, n)
					continue
				}
				seen[cr] = true
				var want uint32
				if uint64(cr) > wantOver {
					want = 21 + cr%4
				}
				if k.ModuleID != want {
					if wrong++; wrong <= 5 {
						t.Errorf("correlation %d: module %d, want %d", cr, k.ModuleID, want)
					}
				}
			}
			if wrong > 5 {
				t.Errorf("%d kernel records in all carry the wrong module", wrong)
			}
			dropped := c.finalized.ByKind["activity"].Dropped
			if got := uint64(len(c.moduleKernels)) + dropped; got != n {
				t.Errorf("journal holds %d kernel records and %d were dropped, want %d in all", len(c.moduleKernels), dropped, n)
			}
			if dropped > 0 {
				t.Logf("%d kernel records dropped before the journal", dropped)
			}
		})
	}
}

// TestWindowsStreamDuringTheRun reads the journal of a producer that is
// blocked on its standard input, so the window it finds there was written while
// the run was still going, and checks it counts the kernels offered before the
// block. It then lets the run idle for several windows, finish, and finalize:
// windows are numbered without gaps, cumulative counts never fall, the idle
// stretch is reported as idle windows rather than missing ones, and the final
// window's totals are the finalized record's.
func TestWindowsStreamDuringTheRun(t *testing.T) {
	const a, b = 300, 200
	transport := t.TempDir()
	cmd := exec.Command(controlBinary(t), "windows", strconv.Itoa(a), strconv.Itoa(b), "200")
	cmd.Env = append(os.Environ(), "CUDAPROF_TRANSPORT="+transport, "CUDAPROF_SESSION="+sessionHex, "CUDAPROF_WINDOW_MS=20")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer cmd.Process.Kill()
	lines := bufio.NewScanner(stdout)
	if !lines.Scan() {
		t.Fatalf("harness printed nothing: %v", lines.Err())
	}

	var live *windowRecord
	// The wait ends with the test deadline: how soon a 20 ms window reaches
	// the journal depends on how often a loaded host runs the producer.
	ctx := testdeadline.Context(t)
	for live == nil && ctx.Err() == nil {
		for _, w := range partialWindows(t, transport) {
			if w.ActivityOffered >= a {
				live = &w
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	if live == nil {
		t.Fatalf("no window counting %d kernels appeared while the run was blocked", a)
	}
	if live.Final {
		t.Errorf("window %d read mid-run is marked final", live.Window)
	}

	if _, err := stdin.Write([]byte{1}); err != nil {
		t.Fatal(err)
	}
	stdin.Close()
	for lines.Scan() {
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("harness: %v", err)
	}

	c := only(t, decodeAll(t, transport, binRevision(controlBinary(t))))
	if c.finalized == nil {
		t.Fatal("no finalized record")
	}
	ws := c.windows
	if len(ws) < 3 || uint64(len(ws)) != c.finalized.Windows {
		t.Fatalf("journal holds %d windows, finalized record says %d", len(ws), c.finalized.Windows)
	}
	idle := 0
	for i, w := range ws {
		if w.Window != uint64(i+1) {
			t.Errorf("window %d numbered %d", i+1, w.Window)
		}
		if i > 0 && (w.ActivityOffered < ws[i-1].ActivityOffered || w.Start != ws[i-1].End) {
			t.Errorf("window %d does not continue window %d: %+v after %+v", w.Window, ws[i-1].Window, w, ws[i-1])
		}
		if w.Final != (i == len(ws)-1) {
			t.Errorf("window %d final=%v", w.Window, w.Final)
		}
		if w.Idle && w.ActivityOffered >= a && w.ActivityOffered < a+b {
			idle++
		}
	}
	if idle < 2 {
		t.Errorf("%d idle windows during a 200 ms pause at a 20 ms period, want several", idle)
	}
	last, fin := ws[len(ws)-1], c.finalized
	act, api, ext := fin.ByKind["activity"], fin.ByKind["api"], fin.ByKind["external"]
	if last.ActivityOffered != act.Offered || last.ActivityDropped != act.Dropped ||
		last.APIOffered != api.Offered || last.APIDropped != api.Dropped ||
		last.ExternalOffered != ext.Offered || last.ExternalDropped != ext.Dropped ||
		last.NativeDropped != fin.NativeDropped || last.LaunchSlots != fin.LaunchSlots {
		t.Errorf("final window %+v disagrees with the finalized record %+v", last, fin)
	}
	if act.Offered != a+b {
		t.Errorf("activity offered = %d, want %d", act.Offered, a+b)
	}
	if w := fin.ByKind["window"]; w.Offered != uint64(len(ws)) || w.Retained != w.Offered {
		t.Errorf("by_kind.window = %+v, want %d offered and retained", w, len(ws))
	}
}

// partialWindows decodes the window records of a journal that may still be
// growing. A frame torn at the end is the writer's next record, not damage.
func partialWindows(t *testing.T, transport string) []windowRecord {
	t.Helper()
	paths, _ := filepath.Glob(filepath.Join(transport, "process-*", "capture.journal"))
	if len(paths) != 1 {
		return nil
	}
	f, err := os.Open(paths[0])
	if err != nil {
		return nil
	}
	defer f.Close()
	d := wire.NewDecoder(f, wire.Limits{MaxPayload: 4096, MaxRecords: 1 << 22})
	var out []windowRecord
	for {
		r, err := d.Next()
		if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return out
		}
		if err != nil {
			t.Fatalf("decode live journal: %v", err)
		}
		if r.Kind == kindWindow {
			var w windowRecord
			if err := json.Unmarshal(r.Payload, &w); err != nil {
				t.Fatalf("window payload %q: %v", r.Payload, err)
			}
			out = append(out, w)
		}
	}
}

// TestKernelGeometry checks that a kernel record carries the launch geometry
// CUPTI gave beyond grid and block: cluster dims, static shared memory, local
// memory and launch type. The stub derives each from the correlation id, so
// every record is checked against a value the producer could not have copied
// from a neighbour. local_memory_total is set above 2^32 so that reading the
// deprecated 32-bit field instead of localMemoryTotal_v2 fails.
func TestKernelGeometry(t *testing.T) {
	const n = 30
	result, status, captures := runEnv(t, []string{"CUDAPROF_MODULES=1"}, "launch-slots", "1", strconv.Itoa(n))
	if status.ExitStatus() != 0 || result.Offered != n {
		t.Fatalf("harness exited %v having offered %d kernels, want 0 and %d", status, result.Offered, n)
	}
	c := only(t, captures)
	if len(c.moduleKernels) != n {
		t.Fatalf("decoded %d kernel records, want %d", len(c.moduleKernels), n)
	}
	for _, k := range c.moduleKernels {
		cr := k.Correlation
		want := [3]uint32{}
		if cr%3 == 0 {
			want = [3]uint32{2, 1, 1}
		}
		if k.Cluster == nil || *k.Cluster != want {
			t.Errorf("correlation %d: cluster = %v, want %v", cr, k.Cluster, want)
		}
		if k.StaticSharedMemory != cr%7*256 || k.LocalMemoryPerThread != cr%5 || k.LocalMemoryTotal != uint64(cr)<<33 ||
			k.LaunchType != cr%4 || k.SharedMemoryExecuted != 49152 {
			t.Errorf("correlation %d: geometry %+v", cr, k)
		}
	}
}
