package weightxfer

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
)

const defaultPollInterval = time.Millisecond

// PostedRead tracks one in-flight batched one-sided READ between
// [Runner.Post] and [Runner.Await].
type PostedRead struct {
	RemotePeer string
	TotalBytes int64
	NumRanges  int
	PostedAt   time.Time

	mu       sync.Mutex
	handle   ReadHandle
	released bool
}

// Release releases the underlying [ReadHandle] if it has not already been
// released. Calling Release more than once is a no-op returning nil.
func (p *PostedRead) Release() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	if p.released || p.handle == nil {
		p.mu.Unlock()
		return nil
	}
	h := p.handle
	p.released = true
	p.handle = nil
	p.mu.Unlock()
	return h.Release()
}

func (p *PostedRead) poll() (bool, error) {
	p.mu.Lock()
	h := p.handle
	released := p.released
	p.mu.Unlock()
	if released || h == nil {
		return false, errors.New("weightxfer: posted read handle already released")
	}
	return h.Poll()
}

// TransferOptions configures [Runner.Transfer].
type TransferOptions struct {
	// Blocks optionally supplies active caching-allocator segment blocks so
	// local VRAM regions are coalesced with [vmmarena.CoalesceRegions] before
	// registration. If registering coalesced regions fails, Runner retries once
	// with the original uncoalesced ranges.
	Blocks []vmmarena.SegmentBlock

	// ExpectedChecksums optionally maps tensor names to expected
	// [weightipc.PositionChecksum] values. Each key must be non-empty and
	// name exactly one positive-size range. A subset is allowed.
	// Verification runs after all batches complete and device sync succeeds.
	ExpectedChecksums map[string]uint32

	// Reader opens local destination bytes for [weightipc.PositionChecksum]
	// verification when ExpectedChecksums is non-empty.
	Reader RangeReader
}

// TransferResult summarizes a completed [Runner.Transfer].
type TransferResult struct {
	TotalBytes         int64
	NumRanges          int
	NumBatches         int
	Coalesced          bool
	RetriedUncoalesced bool
	VerifiedTensors    int // Number of checksums requested and verified.
	Duration           time.Duration
}

// RunnerOption configures [NewRunner].
type RunnerOption func(*Runner)

// WithPollInterval sets the sleep duration between polling sweeps when no
// handle made progress. Non-positive durations are ignored.
func WithPollInterval(d time.Duration) RunnerOption {
	return func(r *Runner) {
		if d > 0 {
			r.pollInterval = d
		}
	}
}

// Runner coordinates batched one-sided weight READs with strict handle-release
// discipline, post-RDMA device synchronization, and non-latching health.
// The zero value is not usable; construct with [NewRunner].
type Runner struct {
	engine       Engine
	device       int
	pollInterval time.Duration

	mu      sync.Mutex
	lastErr error
	regs    []Registration
}

// NewRunner constructs a [Runner] bound to engine and destination GPU ordinal
// device.
func NewRunner(engine Engine, device int, opts ...RunnerOption) (*Runner, error) {
	if engine == nil {
		return nil, errors.New("weightxfer: engine must not be nil")
	}
	if device < 0 {
		return nil, fmt.Errorf("weightxfer: device ordinal must be non-negative, got %d", device)
	}
	r := &Runner{
		engine:       engine,
		device:       device,
		pollInterval: defaultPollInterval,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(r)
		}
	}
	return r, nil
}

// Healthy reports whether the runner is initialized and has no unrecovered
// data-plane error. A successful non-empty Await or Transfer clears any
// earlier failure after verification and cleanup are complete.
func (r *Runner) Healthy() bool {
	if r == nil || r.engine == nil {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lastErr == nil
}

// LastError returns the most recent unrecovered data-plane error, or nil when
// healthy.
func (r *Runner) LastError() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lastErr
}

func (r *Runner) setLastError(err error) {
	r.mu.Lock()
	r.lastErr = err
	r.mu.Unlock()
}

// RegisterRegions registers local memory regions with the underlying [Engine]
// and tracks the registration for LIFO teardown in [Runner.Close].
//
// When blocks is non-empty and memType is [weightipc.MemTypeVRAM], regions are
// first coalesced with [vmmarena.CoalesceRegions]. If registering the coalesced
// regions fails, RegisterRegions retries once with the original deduplicated
// ranges and returns retried=true on success.
func (r *Runner) RegisterRegions(regions []vmmarena.Range, memType weightipc.MemType, device int, blocks []vmmarena.SegmentBlock) (coalesced bool, retried bool, err error) {
	if r == nil || r.engine == nil {
		return false, false, errors.New("weightxfer: runner is not initialized")
	}
	orig := dedupeRanges(regions)
	if len(orig) == 0 {
		return false, false, nil
	}
	reg, coalesced, retried, err := r.registerOne(orig, memType, device, blocks)
	if err != nil {
		return false, false, err
	}
	if reg != nil {
		r.mu.Lock()
		r.regs = append(r.regs, reg)
		r.mu.Unlock()
	}
	return coalesced, retried, nil
}

func (r *Runner) registerOne(orig []vmmarena.Range, memType weightipc.MemType, device int, blocks []vmmarena.SegmentBlock) (reg Registration, coalesced bool, retried bool, err error) {
	regions := orig
	if len(blocks) > 0 && memType == weightipc.MemTypeVRAM {
		regions, coalesced = vmmarena.CoalesceRegions(orig, blocks)
	}
	reg, err = r.engine.Register(regions, memType, device)
	if err == nil {
		return reg, coalesced, false, nil
	}
	err = fmt.Errorf("weightxfer: register regions: %w", err)
	// Release a partial registration before attempting the same regions again.
	if cleanupErr := unregisterReverse([]Registration{reg}); cleanupErr != nil {
		return nil, false, false, errors.Join(err, cleanupErr)
	}
	if !coalesced {
		return nil, false, false, err
	}
	reg, retryErr := r.engine.Register(orig, memType, device)
	if retryErr != nil {
		retryErr = fmt.Errorf("weightxfer: uncoalesced retry failed: %w", retryErr)
		return nil, false, false, errors.Join(err, retryErr, unregisterReverse([]Registration{reg}))
	}
	return reg, false, true, nil
}

// Post initiates one batched one-sided READ from remotePeer without waiting
// for completion. Non-positive byte ranges are ignored; if no positive ranges
// remain, Post returns (nil, nil).
//
// Every non-nil [PostedRead] returned by Post must be passed to [Runner.Await]
// or released with [PostedRead.Release].
func (r *Runner) Post(ctx context.Context, remotePeer string, ranges []weightipc.TransferRange) (*PostedRead, error) {
	if r == nil || r.engine == nil {
		return nil, errors.New("weightxfer: runner is not initialized")
	}
	if remotePeer == "" {
		return nil, errors.New("weightxfer: remote peer must not be empty")
	}
	p, err := r.post(ctx, remotePeer, ranges)
	if err != nil {
		r.setLastError(err)
	}
	return p, err
}

// Transfer uses post and await directly so it can publish health once,
// after unregistering its local regions.
func (r *Runner) post(ctx context.Context, remotePeer string, ranges []weightipc.TransferRange) (*PostedRead, error) {
	active := make([]weightipc.TransferRange, 0, len(ranges))
	var totalBytes int64
	for _, tr := range ranges {
		if tr.NBytes <= 0 {
			continue
		}
		active = append(active, tr)
		totalBytes += tr.NBytes
	}
	if len(active) == 0 {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("weightxfer: post read to %q: %w", remotePeer, err)
	}

	postedAt := time.Now()
	handle, err := r.engine.PostRead(ctx, remotePeer, active)
	if err != nil {
		err = fmt.Errorf("weightxfer: post read to %q: %w", remotePeer, err)
		if handle != nil {
			if releaseErr := handle.Release(); releaseErr != nil {
				err = errors.Join(err, fmt.Errorf("weightxfer: release read from %q: %w", remotePeer, releaseErr))
			}
		}
		return nil, err
	}
	if handle == nil {
		return nil, fmt.Errorf("weightxfer: engine returned nil handle for peer %q", remotePeer)
	}
	return &PostedRead{
		RemotePeer: remotePeer,
		TotalBytes: totalBytes,
		NumRanges:  len(active),
		PostedAt:   postedAt,
		handle:     handle,
	}, nil
}

// Await polls every non-nil [PostedRead] in posted until all complete, one
// fails, or ctx is canceled. Every handle is released before Await returns,
// regardless of outcome.
//
// When all batches complete and the engine implements [DeviceSyncer],
// Await synchronizes the runner's device once before clearing any prior
// data-plane error and returning. Passing no non-nil batches is a no-op that
// does not clear a prior data-plane error.
func (r *Runner) Await(ctx context.Context, posted []*PostedRead) (totalBytes int64, numRanges int, dur time.Duration, err error) {
	if r == nil || r.engine == nil {
		return 0, 0, 0, errors.New("weightxfer: runner is not initialized")
	}
	batches := make([]*PostedRead, 0, len(posted))
	for _, p := range posted {
		if p != nil {
			batches = append(batches, p)
		}
	}
	if len(batches) == 0 {
		return 0, 0, 0, nil
	}
	totalBytes, numRanges, dur, err = r.await(ctx, batches)
	r.setLastError(err)
	return totalBytes, numRanges, dur, err
}

func (r *Runner) await(ctx context.Context, batches []*PostedRead) (totalBytes int64, numRanges int, dur time.Duration, err error) {
	complete, err := r.poll(ctx, batches)
	// Completed reads require synchronization even if a release failed.
	if syncer, ok := r.engine.(DeviceSyncer); ok && complete {
		if syncErr := syncer.SyncDevice(r.device); syncErr != nil {
			err = errors.Join(err, fmt.Errorf("weightxfer: sync device %d: %w", r.device, syncErr))
		}
	}
	if err != nil {
		return 0, 0, 0, err
	}

	earliest := batches[0].PostedAt
	for _, b := range batches {
		totalBytes += b.TotalBytes
		numRanges += b.NumRanges
		if b.PostedAt.Before(earliest) {
			earliest = b.PostedAt
		}
	}
	dur = max(time.Since(earliest), 0)
	return totalBytes, numRanges, dur, nil
}

func (r *Runner) poll(ctx context.Context, batches []*PostedRead) (complete bool, err error) {
	defer func() {
		if releaseErr := releaseAll(batches); releaseErr != nil {
			err = errors.Join(err, releaseErr)
		}
	}()

	pending := slices.Clone(batches)
	for len(pending) > 0 {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return false, fmt.Errorf("weightxfer: await read batches: %w", ctxErr)
		}
		stillPending := pending[:0]
		for _, b := range pending {
			done, pollErr := b.poll()
			if pollErr != nil {
				return false, fmt.Errorf("weightxfer: poll read from %q: %w", b.RemotePeer, pollErr)
			}
			if !done {
				stillPending = append(stillPending, b)
			}
		}
		if len(stillPending) == len(pending) {
			timer := time.NewTimer(r.pollInterval)
			select {
			case <-ctx.Done():
				timer.Stop()
				return false, fmt.Errorf("weightxfer: await read batches: %w", ctx.Err())
			case <-timer.C:
			}
		}
		pending = stillPending
	}

	return true, nil
}

// Transfer executes all positive-size groups in plan from remotePeer.
//
// Local destination regions are grouped by (LocalMemType, LocalDev), optionally
// coalesced via [vmmarena.CoalesceRegions] (with single rollback-to-original
// retry on registration error), registered for the duration of the transfer,
// and unregistered in reverse order before Transfer returns. If posting a
// later group fails, all previously posted handles are released before
// returning. Transfer validates checksum names before registration and
// verifies the requested tensors after the post-RDMA device sync.
// Cleanup errors are joined with any transfer error.
func (r *Runner) Transfer(ctx context.Context, remotePeer string, plan *weightipc.TransferPlan, opts TransferOptions) (result *TransferResult, err error) {
	if r == nil || r.engine == nil {
		return nil, errors.New("weightxfer: runner is not initialized")
	}
	if remotePeer == "" {
		return nil, errors.New("weightxfer: remote peer must not be empty")
	}
	if plan == nil {
		return nil, errors.New("weightxfer: transfer plan must not be nil")
	}
	if len(opts.ExpectedChecksums) > 0 && opts.Reader == nil {
		return nil, errors.New("weightxfer: checksum verification requires a non-nil Reader")
	}

	groupKeys := make([][2]weightipc.MemType, 0, len(plan.Groups))
	for k := range plan.Groups {
		groupKeys = append(groupKeys, k)
	}
	slices.SortFunc(groupKeys, func(a, b [2]weightipc.MemType) int {
		if c := cmp.Compare(a[0], b[0]); c != 0 {
			return c
		}
		return cmp.Compare(a[1], b[1])
	})

	type localRegKey struct {
		memType weightipc.MemType
		dev     int
	}
	var batches [][]weightipc.TransferRange
	localByKey := make(map[localRegKey][]vmmarena.Range)
	var localKeys []localRegKey

	for _, gk := range groupKeys {
		var active []weightipc.TransferRange
		for _, tr := range plan.Groups[gk] {
			if tr.NBytes <= 0 {
				continue
			}
			active = append(active, tr)
			lk := localRegKey{memType: tr.LocalMemType, dev: tr.LocalDev}
			if lk.memType == "" {
				lk.memType = gk[1]
			}
			if lk.memType == "" {
				lk.memType = weightipc.MemTypeVRAM
			}
			if _, exists := localByKey[lk]; !exists {
				localKeys = append(localKeys, lk)
			}
			localByKey[lk] = append(localByKey[lk], vmmarena.Range{
				Name: tr.Name,
				Base: driver.DevicePtr(tr.LocalAddr),
				Size: uint64(tr.NBytes),
			})
		}
		if len(active) > 0 {
			batches = append(batches, active)
		}
	}

	checks, err := checksumRanges(batches, opts.ExpectedChecksums)
	if err != nil {
		return nil, err
	}
	if len(batches) == 0 {
		return &TransferResult{}, nil
	}

	slices.SortFunc(localKeys, func(a, b localRegKey) int {
		if c := cmp.Compare(a.memType, b.memType); c != 0 {
			return c
		}
		return cmp.Compare(a.dev, b.dev)
	})

	regs := make([]Registration, 0, len(localKeys))
	defer func() {
		if cleanupErr := unregisterReverse(regs); cleanupErr != nil {
			result = nil
			err = errors.Join(err, cleanupErr)
		}
		r.setLastError(err)
	}()

	var anyCoalesced bool
	var anyRetried bool
	for _, lk := range localKeys {
		orig := dedupeRanges(localByKey[lk])
		reg, coalesced, retried, err := r.registerOne(orig, lk.memType, lk.dev, opts.Blocks)
		if err != nil {
			return nil, err
		}
		if reg != nil {
			regs = append(regs, reg)
		}
		if coalesced {
			anyCoalesced = true
		}
		if retried {
			anyRetried = true
		}
	}

	posted := make([]*PostedRead, 0, len(batches))
	for _, batch := range batches {
		p, err := r.post(ctx, remotePeer, batch)
		if err != nil {
			return nil, errors.Join(err, releaseAll(posted))
		}
		if p != nil {
			posted = append(posted, p)
		}
	}

	totalBytes, numRanges, dur, err := r.await(ctx, posted)
	if err != nil {
		return nil, err
	}

	for _, tr := range checks {
		if err := verifyChecksum(tr, opts.ExpectedChecksums[tr.Name], opts.Reader); err != nil {
			return nil, err
		}
	}

	return &TransferResult{
		TotalBytes:         totalBytes,
		NumRanges:          numRanges,
		NumBatches:         len(posted),
		Coalesced:          anyCoalesced,
		RetriedUncoalesced: anyRetried,
		VerifiedTensors:    len(checks),
		Duration:           dur,
	}, nil
}

func checksumRanges(batches [][]weightipc.TransferRange, expected map[string]uint32) ([]weightipc.TransferRange, error) {
	if len(expected) == 0 {
		return nil, nil
	}
	if _, ok := expected[""]; ok {
		return nil, errors.New("weightxfer: checksum tensor name must not be empty")
	}
	seen := make(map[string]bool)
	var checks []weightipc.TransferRange
	for _, batch := range batches {
		for _, tr := range batch {
			if _, ok := expected[tr.Name]; !ok {
				continue
			}
			if seen[tr.Name] {
				return nil, fmt.Errorf("weightxfer: multiple active ranges for checksum tensor %q", tr.Name)
			}
			seen[tr.Name] = true
			checks = append(checks, tr)
		}
	}
	if len(checks) != len(expected) {
		var missing []string
		for name := range expected {
			if !seen[name] {
				missing = append(missing, name)
			}
		}
		slices.Sort(missing)
		return nil, fmt.Errorf("weightxfer: no active range for checksum tensors %q", missing)
	}
	return checks, nil
}

func verifyChecksum(tr weightipc.TransferRange, expected uint32, reader RangeReader) (err error) {
	rc, err := reader(tr)
	if rc != nil {
		defer func() {
			if closeErr := rc.Close(); closeErr != nil {
				err = errors.Join(err, fmt.Errorf("weightxfer: close checksum reader for %q: %w", tr.Name, closeErr))
			}
		}()
	}
	if err != nil {
		return fmt.Errorf("weightxfer: open checksum reader for %q: %w", tr.Name, err)
	}
	if rc == nil {
		return fmt.Errorf("weightxfer: nil checksum reader for %q", tr.Name)
	}
	got, err := weightipc.PositionChecksum(rc)
	if err != nil {
		return fmt.Errorf("weightxfer: checksum %q: %w", tr.Name, err)
	}
	if got != expected {
		return &ChecksumMismatchError{TensorName: tr.Name, Expected: expected, Got: got}
	}
	return nil
}

// Close disconnects remote peers (when the engine implements
// [PeerDisconnector]) before unregistering any registrations tracked via
// [Runner.RegisterRegions] in reverse (LIFO) order.
func (r *Runner) Close() error {
	if r == nil || r.engine == nil {
		return nil
	}
	var errs []error
	if disc, ok := r.engine.(PeerDisconnector); ok {
		if err := disc.DisconnectPeers(); err != nil {
			errs = append(errs, fmt.Errorf("weightxfer: disconnect peers: %w", err))
		}
	}
	r.mu.Lock()
	regs := r.regs
	r.regs = nil
	r.mu.Unlock()

	if err := unregisterReverse(regs); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

func releaseAll(batches []*PostedRead) error {
	var errs []error
	for _, b := range batches {
		if err := b.Release(); err != nil {
			errs = append(errs, fmt.Errorf("weightxfer: release read from %q: %w", b.RemotePeer, err))
		}
	}
	return errors.Join(errs...)
}

func unregisterReverse(regs []Registration) error {
	var errs []error
	for i := len(regs) - 1; i >= 0; i-- {
		if regs[i] == nil {
			continue
		}
		if err := regs[i].Unregister(); err != nil {
			errs = append(errs, fmt.Errorf("weightxfer: unregister region: %w", err))
		}
	}
	return errors.Join(errs...)
}

func dedupeRanges(in []vmmarena.Range) []vmmarena.Range {
	out := make([]vmmarena.Range, 0, len(in))
	for _, r := range in {
		if r.Size == 0 {
			continue
		}
		out = append(out, r)
	}
	if len(out) == 0 {
		return nil
	}
	slices.SortFunc(out, func(a, b vmmarena.Range) int {
		if c := cmp.Compare(a.Base, b.Base); c != 0 {
			return c
		}
		return cmp.Compare(a.Size, b.Size)
	})
	deduped := out[:1]
	for _, r := range out[1:] {
		prev := deduped[len(deduped)-1]
		if r.Base == prev.Base && r.Size == prev.Size {
			continue
		}
		deduped = append(deduped, r)
	}
	return deduped
}
