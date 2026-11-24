package artifact

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"
)

var (
	// ErrPoolExhausted reports that all buffer slots in a ChunkLeasePool are currently leased.
	ErrPoolExhausted = errors.New("artifact: chunk lease pool exhausted")

	// ErrLeaseNotFound reports that a lease ID is unknown, already released, or expired.
	ErrLeaseNotFound = errors.New("artifact: chunk lease not found")
)

// Transport fetches a single artifact chunk into w.
// Implementations that require GPU or RDMA hardware should return an error
// wrapping cuda.ErrHardwarePending when unprobed or cuda.ErrUnsupported when
// probed and unavailable.
type Transport interface {
	FetchChunk(ctx context.Context, artifactID string, chunk ChunkEntry, w io.Writer) error
}

// ChunkLease represents a bounded-TTL slot reservation for one artifact chunk.
type ChunkLease struct {
	LeaseID    string
	ArtifactID string
	Chunk      ChunkEntry
	Slot       int
	ExpiresAt  time.Time
}

// ChunkLeasePool bounds concurrent in-flight chunk leases with TTL expiration.
type ChunkLeasePool struct {
	maxSlots int
	ttl      time.Duration
	now      func() time.Time

	mu        sync.Mutex
	nextSeq   uint64
	freeSlots []int
	leases    map[string]ChunkLease
}

// NewChunkLeasePool constructs a ChunkLeasePool with maxSlots slots and lease
// lifetime ttl. If now is nil, time.Now is used.
func NewChunkLeasePool(maxSlots int, ttl time.Duration, now func() time.Time) (*ChunkLeasePool, error) {
	if maxSlots <= 0 {
		return nil, fmt.Errorf("artifact: maxSlots must be positive, got %d", maxSlots)
	}
	if ttl <= 0 {
		return nil, fmt.Errorf("artifact: ttl must be positive, got %s", ttl)
	}
	if now == nil {
		now = time.Now
	}
	free := make([]int, maxSlots)
	for i := range maxSlots {
		free[i] = maxSlots - 1 - i
	}
	return &ChunkLeasePool{
		maxSlots:  maxSlots,
		ttl:       ttl,
		now:       now,
		freeSlots: free,
		leases:    make(map[string]ChunkLease, maxSlots),
	}, nil
}

// Acquire reserves a free slot for (artifactID, chunk), expiring any stale
// leases first. It returns ErrPoolExhausted if no slot is available.
func (p *ChunkLeasePool) Acquire(artifactID string, chunk ChunkEntry) (ChunkLease, error) {
	if p == nil {
		return ChunkLease{}, errors.New("artifact: nil chunk lease pool")
	}
	if artifactID == "" {
		return ChunkLease{}, errors.New("artifact: artifactID cannot be empty")
	}
	if chunk.Length <= 0 {
		return ChunkLease{}, fmt.Errorf("artifact: chunk length must be positive, got %d", chunk.Length)
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	now := p.now()
	p.expireLocked(now)

	if len(p.freeSlots) == 0 {
		return ChunkLease{}, ErrPoolExhausted
	}
	slot := p.freeSlots[len(p.freeSlots)-1]
	p.freeSlots = p.freeSlots[:len(p.freeSlots)-1]

	p.nextSeq++
	lease := ChunkLease{
		LeaseID:    fmt.Sprintf("lease-%d", p.nextSeq),
		ArtifactID: artifactID,
		Chunk:      chunk,
		Slot:       slot,
		ExpiresAt:  now.Add(p.ttl),
	}
	p.leases[lease.LeaseID] = lease
	return lease, nil
}

// Release releases leaseID and returns its slot to the pool.
// If leaseID is unknown, already released, or already expired, Release returns
// ErrLeaseNotFound.
func (p *ChunkLeasePool) Release(leaseID string) (ChunkLease, error) {
	if p == nil {
		return ChunkLease{}, errors.New("artifact: nil chunk lease pool")
	}
	if leaseID == "" {
		return ChunkLease{}, ErrLeaseNotFound
	}

	p.mu.Lock()
	defer p.mu.Unlock()

	now := p.now()
	p.expireLocked(now)

	lease, ok := p.leases[leaseID]
	if !ok {
		return ChunkLease{}, ErrLeaseNotFound
	}
	delete(p.leases, leaseID)
	p.freeSlots = append(p.freeSlots, lease.Slot)
	return lease, nil
}

// Active returns the number of unexpired leases currently held in p.
func (p *ChunkLeasePool) Active() int {
	if p == nil {
		return 0
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	p.expireLocked(p.now())
	return len(p.leases)
}

func (p *ChunkLeasePool) expireLocked(now time.Time) {
	for id, lease := range p.leases {
		if !now.Before(lease.ExpiresAt) {
			delete(p.leases, id)
			p.freeSlots = append(p.freeSlots, lease.Slot)
		}
	}
}
