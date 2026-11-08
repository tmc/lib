package cudaplan

import (
	"errors"
	"fmt"
	"strings"
	"sync"
)

// BucketGraphSpec identifies the batch bucket, compiled artifact digest, and static
// workspace dimensions required for a reusable per-bucket execution graph.
type BucketGraphSpec struct {
	Bucket         string
	ArtifactDigest string
	MaxTokens      int
	HiddenDim      int
	VocabSize      int
}

// Validate checks that s has a non-empty Bucket, ArtifactDigest, and positive dimensions.
func (s BucketGraphSpec) Validate() error {
	if strings.TrimSpace(s.Bucket) == "" {
		return errors.New("cudaplan: empty bucket name in graph spec")
	}
	if strings.TrimSpace(s.ArtifactDigest) == "" {
		return fmt.Errorf("cudaplan: empty artifact digest for bucket %q", s.Bucket)
	}
	if s.MaxTokens <= 0 {
		return fmt.Errorf("cudaplan: invalid MaxTokens %d for bucket %q", s.MaxTokens, s.Bucket)
	}
	if s.HiddenDim <= 0 {
		return fmt.Errorf("cudaplan: invalid HiddenDim %d for bucket %q", s.HiddenDim, s.Bucket)
	}
	if s.VocabSize <= 0 {
		return fmt.Errorf("cudaplan: invalid VocabSize %d for bucket %q", s.VocabSize, s.Bucket)
	}
	return nil
}

// BucketGraphStats reports capture, replay, and invalidation counts for a bucket or pool.
type BucketGraphStats struct {
	Captures      int
	Replays       int
	Invalidations int
}

type bucketGraphEntry struct {
	spec     BucketGraphSpec
	captured bool
	observed bool
	stats    BucketGraphStats
	closeFn  func() error
}

// BucketGraphPool manages per-bucket graph capture and replay lifecycles across
// serving batch buckets (e.g. decode_1, decode_2_4, decode_5_16, prefill_17_64, prefill_65_plus).
type BucketGraphPool struct {
	execMu        sync.Mutex
	mu            sync.Mutex
	allowed       map[string]bool
	allowedOrder  []string
	observedOrder []string
	entries       map[string]*bucketGraphEntry
	closed        bool
}

// NewBucketGraphPool creates a [BucketGraphPool] pre-configured for the allowed bucket names.
// If buckets is empty, any non-empty bucket name is accepted.
func NewBucketGraphPool(buckets []string) (*BucketGraphPool, error) {
	p := &BucketGraphPool{
		entries: make(map[string]*bucketGraphEntry),
	}
	if len(buckets) > 0 {
		p.allowed = make(map[string]bool, len(buckets))
		for _, b := range buckets {
			if strings.TrimSpace(b) == "" {
				return nil, errors.New("cudaplan: empty bucket name in bucket graph pool")
			}
			if !p.allowed[b] {
				p.allowed[b] = true
				p.allowedOrder = append(p.allowedOrder, b)
			}
		}
	}
	return p, nil
}

func (p *BucketGraphPool) entryLocked(bucket string) *bucketGraphEntry {
	entry, ok := p.entries[bucket]
	if !ok {
		entry = &bucketGraphEntry{}
		p.entries[bucket] = entry
		p.observedOrder = append(p.observedOrder, bucket)
	}
	return entry
}

func (p *BucketGraphPool) deterministicBucketsLocked() []string {
	seen := make(map[string]bool, len(p.allowedOrder)+len(p.observedOrder))
	order := make([]string, 0, len(p.allowedOrder)+len(p.observedOrder))
	for _, b := range p.allowedOrder {
		if !seen[b] {
			seen[b] = true
			order = append(order, b)
		}
	}
	for _, b := range p.observedOrder {
		if !seen[b] {
			seen[b] = true
			order = append(order, b)
		}
	}
	return order
}

// ExecuteOrReplay runs the bucket graph for spec.
// On the first call for spec.Bucket (or if the cached spec's ArtifactDigest, MaxTokens,
// HiddenDim, or VocabSize changed), ExecuteOrReplay invokes captureAndRun, records a capture
// (and an invalidation if replacing a prior spec), and caches the active spec only if captureAndRun succeeds.
// On subsequent calls with an identical spec, ExecuteOrReplay invokes replay (or captureAndRun if replay is nil),
// increments Replays, and returns replayed=true.
// If replay returns an error, the bucket entry remains valid or is invalidated cleanly without panicking.
func (p *BucketGraphPool) ExecuteOrReplay(
	spec BucketGraphSpec,
	captureAndRun func() error,
	replay func() error,
) (replayed bool, err error) {
	if p == nil {
		return false, errors.New("cudaplan: nil bucket graph pool")
	}
	p.execMu.Lock()
	defer p.execMu.Unlock()

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return false, ErrClosed
	}
	if err := spec.Validate(); err != nil {
		p.mu.Unlock()
		return false, err
	}
	if captureAndRun == nil {
		p.mu.Unlock()
		return false, errors.New("cudaplan: nil captureAndRun callback")
	}
	if p.allowed != nil && !p.allowed[spec.Bucket] {
		p.mu.Unlock()
		return false, fmt.Errorf("cudaplan: unknown bucket %q", spec.Bucket)
	}

	entry := p.entryLocked(spec.Bucket)
	if entry.captured && entry.spec == spec {
		fn := replay
		if fn == nil {
			fn = captureAndRun
		}
		p.mu.Unlock()
		if err := fn(); err != nil {
			return false, fmt.Errorf("cudaplan: replay bucket %q: %w", spec.Bucket, err)
		}
		p.mu.Lock()
		entry.stats.Replays++
		entry.observed = true
		p.mu.Unlock()
		return true, nil
	}

	if entry.captured {
		closeFn := entry.closeFn
		entry.closeFn = nil
		entry.captured = false
		entry.spec = BucketGraphSpec{}
		entry.stats.Invalidations++
		entry.observed = true
		if closeFn != nil {
			p.mu.Unlock()
			if err := closeFn(); err != nil {
				p.mu.Lock()
				entry.closeFn = closeFn
				p.mu.Unlock()
				return false, fmt.Errorf("cudaplan: invalidate bucket %q before re-capture: %w", spec.Bucket, err)
			}
			p.mu.Lock()
		}
	}

	p.mu.Unlock()
	captureErr := captureAndRun()
	p.mu.Lock()
	entry.observed = true
	if captureErr != nil {
		var cleanupErr error
		if entry.closeFn != nil {
			cleanupFn := entry.closeFn
			entry.closeFn = nil
			p.mu.Unlock()
			cleanupErr = cleanupFn()
		} else {
			p.mu.Unlock()
		}
		return false, fmt.Errorf("cudaplan: capture bucket %q: %w", spec.Bucket, errors.Join(captureErr, cleanupErr))
	}

	entry.spec = spec
	entry.captured = true
	entry.stats.Captures++
	p.mu.Unlock()
	return false, nil
}

// RegisterCleanup attaches a deterministic close callback (e.g. closing a captured CUgraphExec
// and CUgraph handle) to bucket's current graph entry. When the bucket is invalidated or the
// pool is closed, the cleanup callback is invoked once.
func (p *BucketGraphPool) RegisterCleanup(bucket string, closeFn func() error) error {
	if p == nil {
		return errors.New("cudaplan: nil bucket graph pool")
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.closed {
		return ErrClosed
	}
	if strings.TrimSpace(bucket) == "" {
		return errors.New("cudaplan: empty bucket name")
	}
	if p.allowed != nil && !p.allowed[bucket] {
		return fmt.Errorf("cudaplan: unknown bucket %q", bucket)
	}

	entry := p.entryLocked(bucket)
	entry.observed = true
	entry.closeFn = closeFn
	return nil
}

// Stats returns the [BucketGraphStats] for bucket and whether bucket has been observed.
func (p *BucketGraphPool) Stats(bucket string) (BucketGraphStats, bool) {
	if p == nil {
		return BucketGraphStats{}, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	entry, ok := p.entries[bucket]
	if !ok || entry == nil || !entry.observed {
		return BucketGraphStats{}, false
	}
	return entry.stats, true
}

// AllBucketStats returns a snapshot map of per-bucket [BucketGraphStats].
func (p *BucketGraphPool) AllBucketStats() map[string]BucketGraphStats {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	out := make(map[string]BucketGraphStats, len(p.entries))
	for bucket, entry := range p.entries {
		if entry != nil && entry.observed {
			out[bucket] = entry.stats
		}
	}
	return out
}

// TotalStats returns the summed [BucketGraphStats] across all buckets in p.
func (p *BucketGraphPool) TotalStats() BucketGraphStats {
	if p == nil {
		return BucketGraphStats{}
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	var total BucketGraphStats
	for _, entry := range p.entries {
		if entry == nil || !entry.observed {
			continue
		}
		total.Captures += entry.stats.Captures
		total.Replays += entry.stats.Replays
		total.Invalidations += entry.stats.Invalidations
	}
	return total
}

// Invalidate evicts any cached graph for bucket, running its registered cleanup callback if present,
// and increments Invalidations if a cached graph was present.
func (p *BucketGraphPool) Invalidate(bucket string) error {
	if p == nil {
		return errors.New("cudaplan: nil bucket graph pool")
	}
	p.execMu.Lock()
	defer p.execMu.Unlock()

	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return ErrClosed
	}
	if strings.TrimSpace(bucket) == "" {
		p.mu.Unlock()
		return errors.New("cudaplan: empty bucket name")
	}
	if p.allowed != nil && !p.allowed[bucket] {
		p.mu.Unlock()
		return fmt.Errorf("cudaplan: unknown bucket %q", bucket)
	}

	entry, ok := p.entries[bucket]
	if !ok || entry == nil || (!entry.captured && entry.closeFn == nil) {
		p.mu.Unlock()
		return nil
	}

	wasCaptured := entry.captured
	closeFn := entry.closeFn
	entry.closeFn = nil
	entry.captured = false
	entry.spec = BucketGraphSpec{}
	if wasCaptured {
		entry.stats.Invalidations++
		entry.observed = true
	}
	p.mu.Unlock()

	if closeFn != nil {
		if err := closeFn(); err != nil {
			p.mu.Lock()
			entry.closeFn = closeFn
			p.mu.Unlock()
			return fmt.Errorf("cudaplan: invalidate bucket %q: %w", bucket, err)
		}
	}
	return nil
}

// Close releases all cached bucket graphs in deterministic bucket order and marks p closed.
func (p *BucketGraphPool) Close() error {
	if p == nil {
		return nil
	}
	p.execMu.Lock()
	defer p.execMu.Unlock()

	p.mu.Lock()
	p.closed = true
	order := p.deterministicBucketsLocked()
	for _, bucket := range order {
		entry := p.entries[bucket]
		if entry == nil {
			continue
		}
		entry.captured = false
		entry.spec = BucketGraphSpec{}
		closeFn := entry.closeFn
		if closeFn == nil {
			continue
		}
		entry.closeFn = nil
		p.mu.Unlock()
		err := closeFn()
		p.mu.Lock()
		if err != nil {
			entry.closeFn = closeFn
			p.mu.Unlock()
			return fmt.Errorf("cudaplan: close bucket %q: %w", bucket, err)
		}
	}
	p.mu.Unlock()
	return nil
}
