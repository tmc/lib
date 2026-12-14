package weightxfer_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
	"github.com/tmc/lib/nvidia/x/fabric/weightxfer"
)

type pollStep struct {
	done bool
	err  error
}

type fakeHandle struct {
	id         int
	engine     *fakeEngine
	steps      []pollStep
	releaseErr error

	mu       sync.Mutex
	stepIdx  int
	released int
}

func (h *fakeHandle) Poll() (bool, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.stepIdx >= len(h.steps) {
		h.engine.recordEvent(fmt.Sprintf("poll-done:%d", h.id))
		return true, nil
	}
	s := h.steps[h.stepIdx]
	h.stepIdx++
	if s.err != nil {
		h.engine.recordEvent(fmt.Sprintf("poll-err:%d", h.id))
		return false, s.err
	}
	if s.done {
		h.engine.recordEvent(fmt.Sprintf("poll-done:%d", h.id))
	}
	return s.done, nil
}

func (h *fakeHandle) Release() error {
	h.mu.Lock()
	h.released++
	count := h.released
	h.mu.Unlock()

	h.engine.mu.Lock()
	if count == 1 {
		h.engine.activeHandles--
	} else {
		h.engine.doubleReleases++
	}
	h.engine.releaseCalls++
	h.engine.events = append(h.engine.events, fmt.Sprintf("release:%d", h.id))
	h.engine.mu.Unlock()
	return h.releaseErr
}

type fakeReg struct {
	id     int
	engine *fakeEngine
	err    error
}

func (r *fakeReg) Unregister() error {
	r.engine.mu.Lock()
	r.engine.activeRegs--
	r.engine.events = append(r.engine.events, fmt.Sprintf("unregister:%d", r.id))
	r.engine.mu.Unlock()
	return r.err
}

type regCall struct {
	regions []vmmarena.Range
	memType weightipc.MemType
	device  int
}

type fakeEngine struct {
	mu             sync.Mutex
	nextHandleID   int
	nextRegID      int
	activeHandles  int
	doubleReleases int
	releaseCalls   int
	activeRegs     int
	syncCalls      int
	events         []string
	regCalls       []regCall

	registerFn     func(call int, regions []vmmarena.Range, memType weightipc.MemType, device int) error
	postReadFn     func(call int, peer string, ranges []weightipc.TransferRange) ([]pollStep, error)
	unregisterErrs map[int]error
	releaseErrs    map[int]error
	syncErr        error
	disconnectFn   func() error
	postCalls      int
	regCallCount   int
}

func (e *fakeEngine) recordEvent(ev string) {
	e.mu.Lock()
	e.events = append(e.events, ev)
	e.mu.Unlock()
}

func (e *fakeEngine) Register(regions []vmmarena.Range, memType weightipc.MemType, device int) (weightxfer.Registration, error) {
	e.mu.Lock()
	e.regCallCount++
	call := e.regCallCount
	cp := slices.Clone(regions)
	e.regCalls = append(e.regCalls, regCall{regions: cp, memType: memType, device: device})
	fn := e.registerFn
	e.mu.Unlock()

	if fn != nil {
		if err := fn(call, cp, memType, device); err != nil {
			e.recordEvent(fmt.Sprintf("register-err:%d", call))
			return nil, err
		}
	}

	e.mu.Lock()
	e.nextRegID++
	id := e.nextRegID
	e.activeRegs++
	e.events = append(e.events, fmt.Sprintf("register:%d", id))
	e.mu.Unlock()
	return &fakeReg{id: id, engine: e, err: e.unregisterErrs[call]}, nil
}

func (e *fakeEngine) PostRead(_ context.Context, remotePeer string, ranges []weightipc.TransferRange) (weightxfer.ReadHandle, error) {
	e.mu.Lock()
	e.postCalls++
	call := e.postCalls
	fn := e.postReadFn
	e.mu.Unlock()

	var steps []pollStep
	if fn != nil {
		var err error
		steps, err = fn(call, remotePeer, ranges)
		if err != nil {
			e.recordEvent(fmt.Sprintf("post-err:%d", call))
			return nil, err
		}
	} else {
		steps = []pollStep{{done: true}}
	}

	e.mu.Lock()
	e.nextHandleID++
	id := e.nextHandleID
	e.activeHandles++
	e.events = append(e.events, fmt.Sprintf("post:%d", id))
	e.mu.Unlock()
	return &fakeHandle{id: id, engine: e, steps: steps, releaseErr: e.releaseErrs[call]}, nil
}

func (e *fakeEngine) SyncDevice(device int) error {
	e.mu.Lock()
	e.syncCalls++
	e.events = append(e.events, fmt.Sprintf("sync:%d", device))
	err := e.syncErr
	e.mu.Unlock()
	return err
}

func (e *fakeEngine) DisconnectPeers() error {
	e.recordEvent("disconnect")
	if e.disconnectFn != nil {
		return e.disconnectFn()
	}
	return nil
}

// noSyncEngine implements only weightxfer.Engine (not DeviceSyncer).
type noSyncEngine struct {
	base *fakeEngine
}

func (e noSyncEngine) Register(regions []vmmarena.Range, memType weightipc.MemType, device int) (weightxfer.Registration, error) {
	return e.base.Register(regions, memType, device)
}

func (e noSyncEngine) PostRead(ctx context.Context, remotePeer string, ranges []weightipc.TransferRange) (weightxfer.ReadHandle, error) {
	return e.base.PostRead(ctx, remotePeer, ranges)
}

func makeTwoGroupPlan() *weightipc.TransferPlan {
	return &weightipc.TransferPlan{
		MatchedTensors: 3,
		TotalBytes:     4096 + 4096 + 1024,
		Groups: map[[2]weightipc.MemType][]weightipc.TransferRange{
			{weightipc.MemTypeVRAM, weightipc.MemTypeVRAM}: {
				{Name: "w0", RemoteAddr: 0x10000, LocalAddr: 0x20000, NBytes: 4096, RemoteMemType: weightipc.MemTypeVRAM, LocalMemType: weightipc.MemTypeVRAM, LocalDev: 0},
				{Name: "w1", RemoteAddr: 0x11000, LocalAddr: 0x21000, NBytes: 4096, RemoteMemType: weightipc.MemTypeVRAM, LocalMemType: weightipc.MemTypeVRAM, LocalDev: 0},
			},
			{weightipc.MemTypeDRAM, weightipc.MemTypeDRAM}: {
				{Name: "meta", RemoteAddr: 0x30000, LocalAddr: 0x40000, NBytes: 1024, RemoteMemType: weightipc.MemTypeDRAM, LocalMemType: weightipc.MemTypeDRAM, LocalDev: 0},
			},
		},
	}
}

func TestNewRunnerValidation(t *testing.T) {
	if _, err := weightxfer.NewRunner(nil, 0); err == nil {
		t.Fatal("NewRunner(nil, 0) succeeded, want error")
	}
	if _, err := weightxfer.NewRunner(&fakeEngine{}, -1); err == nil {
		t.Fatal("NewRunner(eng, -1) succeeded, want error")
	}
	var zero weightxfer.Runner
	if zero.Healthy() {
		t.Fatal("zero Runner.Healthy() = true, want false")
	}
	if _, err := zero.Post(context.Background(), "p", nil); err == nil {
		t.Fatal("zero Runner.Post succeeded, want error")
	}
}

func TestRunnerTransferSuccess(t *testing.T) {
	eng := &fakeEngine{
		postReadFn: func(call int, _ string, _ []weightipc.TransferRange) ([]pollStep, error) {
			return []pollStep{{done: false}, {done: true}}, nil
		},
	}
	runner, err := weightxfer.NewRunner(eng, 0, weightxfer.WithPollInterval(time.Microsecond))
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	defer func() {
		if err := runner.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	}()

	res, err := runner.Transfer(context.Background(), "donor-0", makeTwoGroupPlan(), weightxfer.TransferOptions{})
	if err != nil {
		t.Fatalf("Transfer: %v", err)
	}
	if res.TotalBytes != 9216 || res.NumRanges != 3 || res.NumBatches != 2 {
		t.Fatalf("TransferResult = %+v, want TotalBytes=9216 NumRanges=3 NumBatches=2", res)
	}
	if eng.activeHandles != 0 || eng.doubleReleases != 0 {
		t.Fatalf("handle accounting: active=%d doubleReleases=%d, want 0/0", eng.activeHandles, eng.doubleReleases)
	}
	if eng.activeRegs != 0 {
		t.Fatalf("activeRegs = %d, want 0 after Transfer", eng.activeRegs)
	}
	if eng.syncCalls != 1 {
		t.Fatalf("syncCalls = %d, want 1", eng.syncCalls)
	}
	if !runner.Healthy() || runner.LastError() != nil {
		t.Fatalf("Healthy=%v LastError=%v, want true/nil", runner.Healthy(), runner.LastError())
	}
}

func TestRunnerOptionalDeviceSync(t *testing.T) {
	base := &fakeEngine{}
	runner, err := weightxfer.NewRunner(noSyncEngine{base: base}, 0)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	p, err := runner.Post(context.Background(), "peer-a", []weightipc.TransferRange{
		{Name: "w", RemoteAddr: 0x1000, LocalAddr: 0x2000, NBytes: 512},
	})
	if err != nil {
		t.Fatalf("Post: %v", err)
	}
	nbytes, nranges, _, err := runner.Await(context.Background(), []*weightxfer.PostedRead{p})
	if err != nil {
		t.Fatalf("Await: %v", err)
	}
	if nbytes != 512 || nranges != 1 {
		t.Fatalf("Await = (%d, %d), want (512, 1)", nbytes, nranges)
	}
	if base.syncCalls != 0 {
		t.Fatalf("syncCalls = %d, want 0 for engine without DeviceSyncer", base.syncCalls)
	}
	if base.activeHandles != 0 {
		t.Fatalf("activeHandles = %d, want 0", base.activeHandles)
	}
}

func TestRunnerHandleReleaseOnError(t *testing.T) {
	pollBoom := errors.New("rdma qp error")
	eng := &fakeEngine{
		postReadFn: func(call int, _ string, _ []weightipc.TransferRange) ([]pollStep, error) {
			if call == 2 {
				return []pollStep{{err: pollBoom}}, nil
			}
			return []pollStep{{done: false}, {done: true}}, nil
		},
	}
	runner, err := weightxfer.NewRunner(eng, 0, weightxfer.WithPollInterval(time.Microsecond))
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}

	_, err = runner.Transfer(context.Background(), "donor-0", makeTwoGroupPlan(), weightxfer.TransferOptions{})
	if !errors.Is(err, pollBoom) {
		t.Fatalf("Transfer err = %v, want %v", err, pollBoom)
	}
	if eng.activeHandles != 0 {
		t.Fatalf("handle leak on poll error: activeHandles = %d, want 0", eng.activeHandles)
	}
	if eng.activeRegs != 0 {
		t.Fatalf("registration leak on poll error: activeRegs = %d, want 0", eng.activeRegs)
	}
	if eng.syncCalls != 0 {
		t.Fatalf("syncCalls = %d on failed transfer, want 0", eng.syncCalls)
	}
	if runner.Healthy() {
		t.Fatal("Healthy() = true after poll error, want false")
	}
}

func TestRunnerHandleReleaseOnCancel(t *testing.T) {
	eng := &fakeEngine{
		postReadFn: func(_ int, _ string, _ []weightipc.TransferRange) ([]pollStep, error) {
			// Never completes on its own.
			steps := make([]pollStep, 1000)
			return steps, nil
		},
	}
	runner, err := weightxfer.NewRunner(eng, 0, weightxfer.WithPollInterval(time.Millisecond))
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Millisecond)
	defer cancel()

	_, err = runner.Transfer(ctx, "donor-0", makeTwoGroupPlan(), weightxfer.TransferOptions{})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Transfer err = %v, want DeadlineExceeded", err)
	}
	if eng.activeHandles != 0 {
		t.Fatalf("handle leak on cancel: activeHandles = %d, want 0", eng.activeHandles)
	}
	if eng.activeRegs != 0 {
		t.Fatalf("registration leak on cancel: activeRegs = %d, want 0", eng.activeRegs)
	}
	if eng.syncCalls != 0 {
		t.Fatalf("syncCalls = %d on canceled transfer, want 0", eng.syncCalls)
	}
	if runner.Healthy() {
		t.Fatal("Healthy() = true after timeout, want false")
	}
}

func TestRunnerHandleReleaseOnPartialPost(t *testing.T) {
	postBoom := errors.New("post batch 2 failed")
	eng := &fakeEngine{
		postReadFn: func(call int, _ string, _ []weightipc.TransferRange) ([]pollStep, error) {
			if call == 2 {
				return nil, postBoom
			}
			return []pollStep{{done: true}}, nil
		},
	}
	runner, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}

	_, err = runner.Transfer(context.Background(), "donor-0", makeTwoGroupPlan(), weightxfer.TransferOptions{})
	if !errors.Is(err, postBoom) {
		t.Fatalf("Transfer err = %v, want %v", err, postBoom)
	}
	if eng.activeHandles != 0 {
		t.Fatalf("handle leak on partial post failure: activeHandles = %d, want 0", eng.activeHandles)
	}
	if eng.activeRegs != 0 {
		t.Fatalf("registration leak on partial post failure: activeRegs = %d, want 0", eng.activeRegs)
	}
}

func TestRunnerNonLatchingHealth(t *testing.T) {
	transientErr := errors.New("transient qp timeout")
	failNext := true
	eng := &fakeEngine{
		postReadFn: func(_ int, _ string, _ []weightipc.TransferRange) ([]pollStep, error) {
			if failNext {
				return []pollStep{{err: transientErr}}, nil
			}
			return []pollStep{{done: true}}, nil
		},
	}
	runner, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}

	if !runner.Healthy() {
		t.Fatal("initial Healthy() = false, want true")
	}

	// 1. Transient failure marks unhealthy.
	p1, err := runner.Post(context.Background(), "peer-0", []weightipc.TransferRange{
		{Name: "w0", RemoteAddr: 0x1000, LocalAddr: 0x2000, NBytes: 64},
	})
	if err != nil {
		t.Fatalf("Post 1: %v", err)
	}
	if _, _, _, err := runner.Await(context.Background(), []*weightxfer.PostedRead{p1}); !errors.Is(err, transientErr) {
		t.Fatalf("Await 1 err = %v, want %v", err, transientErr)
	}
	if runner.Healthy() {
		t.Fatal("Healthy() = true after failure, want false")
	}
	if !errors.Is(runner.LastError(), transientErr) {
		t.Fatalf("LastError() = %v, want %v", runner.LastError(), transientErr)
	}

	// 2. Negative control: empty Await must NOT clear lastErr.
	if _, _, _, err := runner.Await(context.Background(), []*weightxfer.PostedRead{nil}); err != nil {
		t.Fatalf("empty Await: %v", err)
	}
	if runner.Healthy() {
		t.Fatal("empty Await cleared data-plane error; Healthy() must remain false")
	}

	// 3. Subsequent non-empty completed + synced batch restores health.
	failNext = false
	p2, err := runner.Post(context.Background(), "peer-0", []weightipc.TransferRange{
		{Name: "w0", RemoteAddr: 0x1000, LocalAddr: 0x2000, NBytes: 64},
	})
	if err != nil {
		t.Fatalf("Post 2: %v", err)
	}
	if _, _, _, err := runner.Await(context.Background(), []*weightxfer.PostedRead{p2}); err != nil {
		t.Fatalf("Await 2: %v", err)
	}
	if !runner.Healthy() || runner.LastError() != nil {
		t.Fatalf("health latched after recovery: Healthy=%v LastError=%v", runner.Healthy(), runner.LastError())
	}
}

func TestRunnerSyncBeforeChecksum(t *testing.T) {
	eng := &fakeEngine{}
	runner, err := weightxfer.NewRunner(eng, 2)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}

	w0Bytes := []byte("layer-0-weights-payload-0123456789")
	w1Bytes := []byte("layer-1-weights-payload-abcdefghij")
	want0, err := weightipc.PositionChecksum(bytes.NewReader(w0Bytes))
	if err != nil {
		t.Fatalf("PositionChecksum w0: %v", err)
	}
	want1, err := weightipc.PositionChecksum(bytes.NewReader(w1Bytes))
	if err != nil {
		t.Fatalf("PositionChecksum w1: %v", err)
	}

	plan := &weightipc.TransferPlan{
		MatchedTensors: 2,
		TotalBytes:     int64(len(w0Bytes) + len(w1Bytes)),
		Groups: map[[2]weightipc.MemType][]weightipc.TransferRange{
			{weightipc.MemTypeVRAM, weightipc.MemTypeVRAM}: {
				{Name: "w0", RemoteAddr: 0x1000, LocalAddr: 0x2000, NBytes: int64(len(w0Bytes)), LocalMemType: weightipc.MemTypeVRAM, LocalDev: 2},
				{Name: "w1", RemoteAddr: 0x3000, LocalAddr: 0x4000, NBytes: int64(len(w1Bytes)), LocalMemType: weightipc.MemTypeVRAM, LocalDev: 2},
			},
		},
	}

	data := map[string][]byte{"w0": w0Bytes, "w1": w1Bytes}
	res, err := runner.Transfer(context.Background(), "donor-0", plan, weightxfer.TransferOptions{
		ExpectedChecksums: map[string]uint32{"w0": want0, "w1": want1},
		Reader: func(r weightipc.TransferRange) (io.ReadCloser, error) {
			eng.recordEvent("read:" + r.Name)
			return io.NopCloser(bytes.NewReader(data[r.Name])), nil
		},
	})
	if err != nil {
		t.Fatalf("Transfer: %v", err)
	}
	if res.VerifiedTensors != 2 {
		t.Fatalf("VerifiedTensors = %d, want 2", res.VerifiedTensors)
	}

	syncIdx := slices.Index(eng.events, "sync:2")
	read0Idx := slices.Index(eng.events, "read:w0")
	if syncIdx < 0 {
		t.Fatalf("sync:2 event missing from %v", eng.events)
	}
	if read0Idx < 0 || syncIdx > read0Idx {
		t.Fatalf("SyncDevice must run before checksum verification; events=%v", eng.events)
	}
}

func TestRunnerSyncFailure(t *testing.T) {
	syncBoom := errors.New("cuda sync failed")
	eng := &fakeEngine{syncErr: syncBoom}
	runner, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	_, err = runner.Transfer(context.Background(), "donor-0", makeTwoGroupPlan(), weightxfer.TransferOptions{})
	if !errors.Is(err, syncBoom) {
		t.Fatalf("Transfer err = %v, want %v", err, syncBoom)
	}
	if eng.activeHandles != 0 {
		t.Fatalf("activeHandles = %d after sync failure, want 0", eng.activeHandles)
	}
	if runner.Healthy() {
		t.Fatal("Healthy() = true after sync failure, want false")
	}
}

func TestRunnerChecksumVerification(t *testing.T) {
	eng := &fakeEngine{}
	runner, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}

	good := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	corrupted := []byte{1, 3, 2, 4, 5, 6, 7, 8} // adjacent byte swap
	want, err := weightipc.PositionChecksum(bytes.NewReader(good))
	if err != nil {
		t.Fatalf("PositionChecksum: %v", err)
	}

	plan := &weightipc.TransferPlan{
		MatchedTensors: 1,
		TotalBytes:     int64(len(good)),
		Groups: map[[2]weightipc.MemType][]weightipc.TransferRange{
			{weightipc.MemTypeVRAM, weightipc.MemTypeVRAM}: {
				{Name: "w0", RemoteAddr: 0x1000, LocalAddr: 0x2000, NBytes: int64(len(good)), LocalMemType: weightipc.MemTypeVRAM},
			},
		},
	}

	_, err = runner.Transfer(context.Background(), "donor-0", plan, weightxfer.TransferOptions{
		ExpectedChecksums: map[string]uint32{"w0": want},
		Reader: func(weightipc.TransferRange) (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(corrupted)), nil
		},
	})
	var cmErr *weightxfer.ChecksumMismatchError
	if !errors.As(err, &cmErr) {
		t.Fatalf("Transfer err = %v, want *ChecksumMismatchError", err)
	}
	if cmErr.TensorName != "w0" || cmErr.Expected != want || cmErr.Got == want {
		t.Fatalf("ChecksumMismatchError = %+v, want TensorName=w0 Expected=0x%x Got!=Expected", cmErr, want)
	}
	if runner.Healthy() {
		t.Fatal("Healthy() = true after checksum mismatch, want false")
	}
}

func TestRunnerTransferCoalesceAndRetry(t *testing.T) {
	blocks := []vmmarena.SegmentBlock{
		{SegmentBase: driver.DevicePtr(0x20000), Base: driver.DevicePtr(0x20000), Size: 4096},
		{SegmentBase: driver.DevicePtr(0x20000), Base: driver.DevicePtr(0x21000), Size: 4096},
	}
	plan := &weightipc.TransferPlan{
		MatchedTensors: 2,
		TotalBytes:     8192,
		Groups: map[[2]weightipc.MemType][]weightipc.TransferRange{
			{weightipc.MemTypeVRAM, weightipc.MemTypeVRAM}: {
				{Name: "w0", RemoteAddr: 0x10000, LocalAddr: 0x20000, NBytes: 4096, LocalMemType: weightipc.MemTypeVRAM, LocalDev: 0},
				{Name: "w1", RemoteAddr: 0x11000, LocalAddr: 0x21000, NBytes: 4096, LocalMemType: weightipc.MemTypeVRAM, LocalDev: 0},
			},
		},
	}

	t.Run("coalesced_succeeds", func(t *testing.T) {
		eng := &fakeEngine{}
		runner, err := weightxfer.NewRunner(eng, 0)
		if err != nil {
			t.Fatalf("NewRunner: %v", err)
		}
		res, err := runner.Transfer(context.Background(), "donor-0", plan, weightxfer.TransferOptions{
			Blocks: blocks,
		})
		if err != nil {
			t.Fatalf("Transfer: %v", err)
		}
		if !res.Coalesced || res.RetriedUncoalesced {
			t.Fatalf("Coalesced=%v RetriedUncoalesced=%v, want true/false", res.Coalesced, res.RetriedUncoalesced)
		}
		if len(eng.regCalls) != 1 || len(eng.regCalls[0].regions) != 1 || eng.regCalls[0].regions[0].Size != 8192 {
			t.Fatalf("regCalls = %+v, want single 8192-byte coalesced region", eng.regCalls)
		}
	})

	t.Run("coalesced_fails_retries_uncoalesced", func(t *testing.T) {
		eng := &fakeEngine{
			registerFn: func(call int, regions []vmmarena.Range, _ weightipc.MemType, _ int) error {
				if call == 1 && len(regions) == 1 && regions[0].Size == 8192 {
					return errors.New("rdma mr rejected coalesced span")
				}
				return nil
			},
		}
		runner, err := weightxfer.NewRunner(eng, 0)
		if err != nil {
			t.Fatalf("NewRunner: %v", err)
		}
		res, err := runner.Transfer(context.Background(), "donor-0", plan, weightxfer.TransferOptions{
			Blocks: blocks,
		})
		if err != nil {
			t.Fatalf("Transfer retry failed: %v", err)
		}
		if res.Coalesced || !res.RetriedUncoalesced {
			t.Fatalf("Coalesced=%v RetriedUncoalesced=%v, want false/true", res.Coalesced, res.RetriedUncoalesced)
		}
		if len(eng.regCalls) != 2 || len(eng.regCalls[1].regions) != 2 {
			t.Fatalf("regCalls = %+v, want 2nd call with 2 uncoalesced regions", eng.regCalls)
		}
		if eng.activeRegs != 0 {
			t.Fatalf("activeRegs = %d, want 0", eng.activeRegs)
		}
	})
}

func TestRunnerCloseOrdering(t *testing.T) {
	eng := &fakeEngine{}
	runner, err := weightxfer.NewRunner(eng, 0)
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	if _, _, err := runner.RegisterRegions([]vmmarena.Range{{Base: 0x1000, Size: 4096}}, weightipc.MemTypeVRAM, 0, nil); err != nil {
		t.Fatalf("RegisterRegions 1: %v", err)
	}
	if _, _, err := runner.RegisterRegions([]vmmarena.Range{{Base: 0x2000, Size: 4096}}, weightipc.MemTypeVRAM, 0, nil); err != nil {
		t.Fatalf("RegisterRegions 2: %v", err)
	}
	if err := runner.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	wantSuffix := []string{"disconnect", "unregister:2", "unregister:1"}
	if len(eng.events) < len(wantSuffix) {
		t.Fatalf("events = %v, want suffix %v", eng.events, wantSuffix)
	}
	gotSuffix := eng.events[len(eng.events)-len(wantSuffix):]
	if !slices.Equal(gotSuffix, wantSuffix) {
		t.Fatalf("Close event order = %v, want %v", gotSuffix, wantSuffix)
	}
}

func TestDefaultEngineCapabilityAnswers(t *testing.T) {
	for _, known := range []string{"nvlshm", "ncclx-gin", "nvshmem"} {
		_, err := weightxfer.DefaultEngine(known)
		if !errors.Is(err, cuda.ErrHardwarePending) {
			t.Errorf("DefaultEngine(%q) err = %v, want cuda.ErrHardwarePending", known, err)
		}
	}
	for _, unknown := range []string{"", "nixl", "ucx", "unknown"} {
		_, err := weightxfer.DefaultEngine(unknown)
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("DefaultEngine(%q) err = %v, want cuda.ErrUnsupported", unknown, err)
		}
	}
}
