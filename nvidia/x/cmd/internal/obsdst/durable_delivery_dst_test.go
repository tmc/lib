package obsdst_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// spoolSim drives a DurableDelivery through enqueues, endpoint faults,
// graceful restarts and crashes, and checks what reached the endpoint
// against the batches Enqueue acknowledged.
//
// A crash copies the spool directory as it stands, lease included, and
// abandons the running instance: its transport fails every later request,
// so nothing it does after the crash reaches the endpoint. Recovery and a
// new instance then run on the copy. A crash can also happen inside a
// request, after the endpoint accepted the batch and before the instance
// removed its spool file, which is the window that makes delivery
// at-least-once rather than exactly-once.
//
// The filesystem is real, so the crash states are those a process death
// can leave, not those a power loss can: un-synced writes are not lost.
type spoolSim struct {
	base string // directory holding every generation of spool directory
	gen  int
	dir  string
	d    *telemetry.DurableDelivery
	tr   *spoolTransport

	mu       sync.Mutex
	mode     endpointMode
	release  chan struct{}
	arrivals []int        // batch ids the endpoint accepted, in order
	rejected map[int]bool // batch ids the endpoint refused for good
	snapshot string       // spool copy taken by an in-request crash
	crashed  bool         // the in-request crash has fired

	next      int   // next batch id
	committed []int // batch ids whose Enqueue returned nil, in order

	abandoned []*telemetry.DurableDelivery // crashed instances, still closing
}

type endpointMode int

const (
	endpointOK     endpointMode = iota
	endpointOutage              // 503, retried
	endpointReject              // 400, dropped and counted as failed
	endpointHold                // blocks until released
	endpointCrash               // accepts, then the process dies before it records that
)

var endpointModes = []endpointMode{endpointOK, endpointOutage, endpointReject, endpointHold, endpointCrash}

func (m endpointMode) String() string {
	return [...]string{"ok", "outage", "reject", "hold", "crash"}[m]
}

const spoolOwner = "obsdst"

// Pairwise incommensurate timeouts; see the nvtelemetry agent machine.
const (
	spoolRequest = 300*time.Millisecond + 7*time.Microsecond
	spoolBatch   = time.Second + 11*time.Microsecond
	spoolClose   = 2*time.Second + 13*time.Microsecond
)

func newSpoolSim(t *fuzztape.T) *spoolSim {
	s := &spoolSim{
		base:     t.TempDir(),
		release:  make(chan struct{}),
		rejected: make(map[int]bool),
	}
	s.dir = s.nextDir()
	if err := s.open(t); err != nil {
		t.Fatalf("open: %v", err)
	}
	t.Cleanup(func() { s.finish(t) })
	return s
}

func (s *spoolSim) nextDir() string {
	s.gen++
	return filepath.Join(s.base, "spool"+strconv.Itoa(s.gen))
}

func (s *spoolSim) open(t *fuzztape.T) error {
	tr := &spoolTransport{s: s}
	d, err := telemetry.NewDurableDelivery(telemetry.DurableDeliveryConfig{
		Delivery: telemetry.DeliveryConfig{
			Endpoint:           "http://dst.invalid/v1/metrics",
			Client:             &http.Client{Transport: tr},
			MaxBatchBytes:      1 << 12,
			MaxBatchDataPoints: 16,
			MaxResponseBytes:   1 << 10,
			MaxAttempts:        2,
			InitialBackoff:     1, // no retry jitter; see the agent machine
			MaxBackoff:         1,
			BatchTimeout:       spoolBatch,
			RequestTimeout:     spoolRequest,
			ShutdownTimeout:    spoolClose,
		},
		SpoolDir:        s.dir,
		Owner:           spoolOwner,
		MaxSpoolBatches: 3,
		MaxSpoolBytes:   1 << 14,
	})
	if err != nil {
		return err
	}
	s.d, s.tr = d, tr
	return nil
}

func spoolPayload(id int) []byte {
	return fmt.Appendf(nil, `{"resourceMetrics":[{"scopeMetrics":[{"metrics":[{"name":"b%d","unit":"1","gauge":{"dataPoints":[{"asDouble":%d}]}}]}]}]}`, id, id)
}

var batchName = regexp.MustCompile(`"name":"b(\d+)"`)

func payloadID(b []byte) int {
	m := batchName.FindSubmatch(b)
	if m == nil {
		return -1
	}
	id, _ := strconv.Atoi(string(m[1]))
	return id
}

// spoolTransport is one instance's view of the endpoint. After its
// instance crashes it fails every request, as a dead process sends none.
type spoolTransport struct {
	s    *spoolSim
	mu   sync.Mutex
	dead bool
}

func (tr *spoolTransport) kill() {
	tr.mu.Lock()
	tr.dead = true
	tr.mu.Unlock()
}

func (tr *spoolTransport) isDead() bool {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	return tr.dead
}

var errDead = errors.New("dst: process crashed")

func (tr *spoolTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if tr.isDead() {
		return nil, errDead
	}
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	id := payloadID(body)
	s := tr.s
	s.mu.Lock()
	mode, release := s.mode, s.release
	s.mu.Unlock()
	if mode == endpointHold {
		select {
		case <-release:
		case <-req.Context().Done():
			return nil, req.Context().Err()
		}
		if tr.isDead() {
			return nil, errDead
		}
		mode = endpointOK
	}
	status := http.StatusOK
	switch mode {
	case endpointOutage:
		status = http.StatusServiceUnavailable
	case endpointReject:
		status = http.StatusBadRequest
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case status == http.StatusOK:
		s.arrivals = append(s.arrivals, id)
	case status == http.StatusBadRequest:
		s.rejected[id] = true
	}
	if mode == endpointCrash && !s.crashed {
		// The endpoint has the batch; the process dies before it
		// removes the spool file.
		s.crashed = true
		s.snapshot = filepath.Join(s.base, "snap"+strconv.Itoa(s.gen))
		if err := copyDir(s.dir, s.snapshot); err != nil {
			s.snapshot = "error: " + err.Error()
		}
		tr.kill()
		return nil, errDead
	}
	return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{}`)), Request: req}, nil
}

func (s *spoolSim) releaseAll() {
	s.mu.Lock()
	close(s.release)
	s.release = make(chan struct{})
	s.mu.Unlock()
}

func (s *spoolSim) enqueue(t *fuzztape.T) {
	id := s.next
	s.next++
	err := s.d.Enqueue(context.Background(), spoolPayload(id))
	switch {
	case err == nil:
		s.committed = append(s.committed, id)
	case errors.Is(err, telemetry.ErrDeliveryFull), errors.Is(err, telemetry.ErrDeliveryClosed):
	default:
		t.Fatalf("Enqueue(b%d): %v", id, err)
	}
	t.Logf("enqueue b%d: %v", id, err)
}

// restart closes the instance and opens a new one on the same directory,
// which needs no recovery once the old worker has exited.
func (s *spoolSim) restart(t *fuzztape.T) {
	ctx, cancel := context.WithTimeout(context.Background(), fuzztape.Duration(0, 2*spoolClose)(t.Tape))
	err := s.d.Close(ctx)
	cancel()
	t.Logf("close: %v", err)
	<-s.d.Done()
	synctest.Wait()
	if s.tr.isDead() {
		// The process crashed in a request the close was draining.
		s.crash(t)
		return
	}
	if err := s.open(t); err != nil {
		t.Fatalf("reopen after close: %v", err)
	}
}

// crash abandons the instance and recovers a copy of its spool directory,
// taken now or inside the request that crashed it.
func (s *spoolSim) crash(t *fuzztape.T) {
	s.mu.Lock()
	snap := s.snapshot
	s.snapshot = ""
	s.crashed = false
	s.mu.Unlock()
	if strings.HasPrefix(snap, "error: ") {
		t.Fatalf("snapshot: %s", snap)
	}
	if snap == "" {
		snap = filepath.Join(s.base, "snap"+strconv.Itoa(s.gen))
		if err := copyDir(s.dir, snap); err != nil {
			t.Fatalf("snapshot: %v", err)
		}
	}
	old, oldTr := s.d, s.tr
	oldTr.kill()
	s.releaseAll()
	go old.Close(context.Background())
	s.abandoned = append(s.abandoned, old)

	// A write the crash interrupted leaves a temporary file behind.
	residue := 0
	if t.Bool() {
		name := fmt.Sprintf("pending-%013d.tmp", 1_000_000+s.gen)
		if err := os.WriteFile(filepath.Join(snap, name), t.Bytes(64), 0600); err != nil {
			t.Fatalf("write residue: %v", err)
		}
		residue++
	}
	files := spoolFiles(t, snap)

	s.dir = s.nextDir()
	if err := os.Rename(snap, s.dir); err != nil {
		t.Fatalf("rename snapshot: %v", err)
	}
	if err := s.open(t); err == nil {
		t.Fatalf("opened a crashed spool without recovery")
	}
	m, err := telemetry.RecoverDurableDeliveryManifest(s.dir, spoolOwner)
	if err != nil {
		t.Fatalf("RecoverDurableDeliveryManifest: %v", err)
	}
	if m.PendingBatches != len(files) || m.RemovedTempFiles != residue || !m.RecoveredLease {
		t.Fatalf("recovery manifest %+v, want %d pending batches, %d removed temporary files, a recovered lease", m, len(files), residue)
	}
	if err := s.open(t); err != nil {
		t.Fatalf("open after recovery: %v", err)
	}
	if st := s.d.Stats(); st.RecoveredBatches != uint64(len(files)) {
		t.Fatalf("recovered %d batches, spool held %d", st.RecoveredBatches, len(files))
	}
	t.Logf("crash: recovered %v", files)
}

// spoolFiles returns the batch ids spooled in dir, in id order.
func spoolFiles(t *fuzztape.T, dir string) []int {
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read spool: %v", err)
	}
	var ids []int
	for _, e := range entries {
		if !strings.HasPrefix(e.Name(), "spool-") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			t.Fatalf("read spool file: %v", err)
		}
		ids = append(ids, payloadID(b))
	}
	slices.Sort(ids)
	return ids
}

func copyDir(src, dst string) error {
	return filepath.WalkDir(src, func(path string, e os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(src, path)
		if err != nil {
			return err
		}
		to := filepath.Join(dst, rel)
		if e.IsDir() {
			return os.Mkdir(to, 0700)
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(to, b, 0600)
	})
}

// check asserts, at quiescence, that the endpoint has seen only committed
// batches, each first arriving in commit order, and that the instance's
// pending count matches its spool directory.
func (s *spoolSim) check(t *fuzztape.T) {
	synctest.Wait()
	s.mu.Lock()
	arrivals := slices.Clone(s.arrivals)
	s.mu.Unlock()
	pos := make(map[int]int, len(s.committed))
	for i, id := range s.committed {
		pos[id] = i
	}
	seen := make(map[int]bool)
	last := -1
	for _, id := range arrivals {
		p, ok := pos[id]
		if !ok {
			t.Fatalf("endpoint accepted b%d, which Enqueue never acknowledged", id)
		}
		if seen[id] {
			continue
		}
		seen[id] = true
		if p < last {
			t.Fatalf("b%d first arrived after b%d, which was committed later", id, s.committed[last])
		}
		last = p
	}
	if s.tr.isDead() {
		return
	}
	st := s.d.Stats()
	if files := spoolFiles(t, s.dir); len(files) != st.PendingSpool {
		t.Fatalf("spool holds %v but Stats reports %d pending", files, st.PendingSpool)
	}
}

// finish clears every fault, drains the spool and closes the instance, then
// requires every committed batch to have reached the endpoint or been
// refused by it.
func (s *spoolSim) finish(t *fuzztape.T) {
	s.mu.Lock()
	s.mode = endpointOK
	crashed := s.snapshot != ""
	s.mu.Unlock()
	s.releaseAll()
	if crashed || s.tr.isDead() {
		s.crash(t)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	if err := s.d.Recover(ctx); err != nil && !errors.Is(err, telemetry.ErrDeliveryIncomplete) {
		t.Errorf("Recover: %v", err)
	}
	err := s.d.Close(ctx)
	<-s.d.Done()
	synctest.Wait()
	if st := s.d.Stats(); st.PendingSpool != 0 {
		t.Errorf("Close: %v with %d batches still spooled", err, st.PendingSpool)
	}
	for _, d := range s.abandoned {
		<-d.Done()
	}
	synctest.Wait()
	if left := spoolFiles(t, s.dir); len(left) != 0 {
		t.Errorf("spool still holds %v after a drained close", left)
	}
	if _, err := os.Stat(filepath.Join(s.dir, "lease")); !os.IsNotExist(err) {
		t.Errorf("lease survives close: %v", err)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	arrived := make(map[int]bool)
	for _, id := range s.arrivals {
		arrived[id] = true
	}
	for _, id := range s.committed {
		if !arrived[id] && !s.rejected[id] {
			t.Errorf("committed b%d never reached the endpoint and was not refused", id)
		}
	}
}

func spoolMachine() fuzztape.Machine[*spoolSim] {
	return fuzztape.Machine[*spoolSim]{
		Name:   "FuzzDurableDeliveryMachine",
		Bubble: true,
		Stall:  10 * time.Second,
		Init:   newSpoolSim,
		Ops: []fuzztape.Op[*spoolSim]{
			{Name: "enqueue", Weight: 4, When: func(s *spoolSim) bool { return !s.tr.isDead() },
				Apply: func(t *fuzztape.T, s *spoolSim) { s.enqueue(t) }},
			{Name: "tick", Weight: 3, Apply: func(t *fuzztape.T, s *spoolSim) {
				time.Sleep(fuzztape.Duration(0, spoolBatch)(t.Tape))
			}},
			{Name: "endpoint", Weight: 2, Apply: func(t *fuzztape.T, s *spoolSim) {
				mode := fuzztape.Pick(t.Tape, endpointModes)
				t.Logf("endpoint %v", mode)
				s.mu.Lock()
				s.mode = mode
				s.mu.Unlock()
			}},
			{Name: "release", Apply: func(t *fuzztape.T, s *spoolSim) { s.releaseAll() }},
			{Name: "restart", When: func(s *spoolSim) bool { return !s.tr.isDead() },
				Apply: func(t *fuzztape.T, s *spoolSim) { s.restart(t) }},
			{Name: "crash", Apply: func(t *fuzztape.T, s *spoolSim) { s.crash(t) }},
		},
		Check: func(t *fuzztape.T, s *spoolSim) { s.check(t) },
	}
}

func FuzzDurableDeliveryMachine(f *testing.F) { spoolMachine().Fuzz(f) }

// Every enqueue and removal is fsynced on a real filesystem, which costs
// milliseconds per op, so the ordinary test runs fewer cases than the others.
func TestDurableDeliveryMachine(t *testing.T) { spoolMachine().Run(t, 12) }
