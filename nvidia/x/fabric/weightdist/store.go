package weightdist

import (
	"context"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"
)

// TensorMemoryType identifies where a published tensor resides.
type TensorMemoryType int32

const (
	MemTypeVRAM TensorMemoryType = 0
	MemTypeDRAM TensorMemoryType = 1
)

// TensorDescriptor describes one published tensor buffer. Addr and Size are
// JSON-encoded as strings to avoid float64 precision loss in non-Go consumers.
type TensorDescriptor struct {
	Name     string           `json:"name"`
	Addr     uint64           `json:"addr,string"`
	Size     uint64           `json:"size,string"`
	DeviceID uint32           `json:"device_id"`
	DType    string           `json:"dtype"`
	MemType  TensorMemoryType `json:"mem_type"`
}

// WorkerMetadata holds the full per-worker registration payload.
type WorkerMetadata struct {
	WorkerRank       uint32             `json:"worker_rank"`
	Status           SourceStatus       `json:"status"`
	UpdatedAtMillis  int64              `json:"updated_at"`
	MetadataEndpoint string             `json:"metadata_endpoint,omitempty"`
	AgentName        string             `json:"agent_name,omitempty"`
	WorkerEndpoint   string             `json:"worker_endpoint,omitempty"`
	Accelerator      string             `json:"accelerator,omitempty"`
	SourceLoad       *float64           `json:"source_load,omitempty"`
	Topology         map[string]string  `json:"topology,omitempty"`
	TrainingStep     *uint64            `json:"training_step,omitempty"`
	LayoutSignature  string             `json:"layout_signature,omitempty"`
	Tensors          []TensorDescriptor `json:"tensors,omitempty"`
}

// SourceInstanceRef is the lightweight discovery summary returned by Store.List.
type SourceInstanceRef struct {
	SourceID        string            `json:"mx_source_id"`
	WorkerID        string            `json:"worker_id"`
	ModelName       string            `json:"model_name"`
	WorkerRank      uint32            `json:"worker_rank"`
	Status          SourceStatus      `json:"status"`
	Accelerator     string            `json:"accelerator,omitempty"`
	UpdatedAtMillis int64             `json:"updated_at"`
	TrainingStep    *uint64           `json:"training_step,omitempty"`
	LayoutSignature string            `json:"layout_signature,omitempty"`
	Topology        map[string]string `json:"topology,omitempty"`
	SourceLoad      *float64          `json:"source_load,omitempty"`
}

// WorkerRecord is the complete stored record returned by Store.Get.
type WorkerRecord struct {
	SourceID          string         `json:"mx_source_id"`
	WorkerID          string         `json:"worker_id"`
	Identity          SourceIdentity `json:"identity"`
	Metadata          WorkerMetadata `json:"metadata"`
	PublishedAtMillis int64          `json:"published_at"`
}

// ListFilter narrows results returned by Store.List.
type ListFilter struct {
	SourceID           string        `json:"source_id,omitempty"`
	Status             *SourceStatus `json:"status,omitempty"`
	ModelName          string        `json:"model_name,omitempty"`
	WorkerRank         *uint32       `json:"worker_rank,omitempty"`
	MinTrainingStep    *uint64       `json:"min_training_step,omitempty"`
	MinUpdatedAtMillis *int64        `json:"min_updated_at,omitempty"`
	// HeartbeatTimeout, when > 0, filters out StatusReady sources whose age
	// exceeds HeartbeatTimeout before the reaper has marked them stale.
	HeartbeatTimeout time.Duration `json:"heartbeat_timeout_ns,omitempty"`
	Limit            int           `json:"limit,omitempty"`
}

// LeaseAction selects the cold-start donor lease operation.
type LeaseAction int32

const (
	LeaseAcquire LeaseAction = 1
	LeaseRenew   LeaseAction = 2
	LeaseRelease LeaseAction = 3
)

const (
	minLeaseTTL = 1 * time.Second
	maxLeaseTTL = 600 * time.Second
)

// Store is the central metadata discovery and donor-lease coordination backend.
type Store interface {
	Publish(ctx context.Context, id SourceIdentity, workerID string, meta WorkerMetadata) (string, error)
	List(ctx context.Context, filter ListFilter) ([]SourceInstanceRef, error)
	Get(ctx context.Context, sourceID, workerID string) (*WorkerRecord, error)
	UpdateStatus(ctx context.Context, sourceID, workerID string, rank uint32, status SourceStatus, load *float64) error
	RemoveWorker(ctx context.Context, sourceID, workerID string) error
	DonorLease(ctx context.Context, sourceID, ownerToken string, action LeaseAction, ttl time.Duration) (bool, error)
}

type workerKey struct {
	sourceID string
	workerID string
}

type donorLeaseEntry struct {
	ownerToken string
	expiresAt  time.Time
}

// MemoryStore is an in-memory reference [Store] safe for concurrent use.
type MemoryStore struct {
	mu      sync.RWMutex
	clock   func() time.Time
	workers map[workerKey]*WorkerRecord
	leases  map[string]donorLeaseEntry
}

// NewMemoryStore constructs a [MemoryStore]. If clock is nil, time.Now is used.
func NewMemoryStore(clock func() time.Time) *MemoryStore {
	if clock == nil {
		clock = time.Now
	}
	return &MemoryStore{
		clock:   clock,
		workers: make(map[workerKey]*WorkerRecord),
		leases:  make(map[string]donorLeaseEntry),
	}
}

func sanitizeLoad(load *float64) *float64 {
	if load == nil {
		return nil
	}
	v := *load
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	clamped := clampUnit(v)
	return &clamped
}

func cloneStringMap(m map[string]string) map[string]string {
	if len(m) == 0 {
		return nil
	}
	out := make(map[string]string, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func cloneUint64Ptr(p *uint64) *uint64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneFloat64Ptr(p *float64) *float64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneWorkerMetadata(m WorkerMetadata) WorkerMetadata {
	out := m
	out.SourceLoad = cloneFloat64Ptr(m.SourceLoad)
	out.Topology = cloneStringMap(m.Topology)
	out.TrainingStep = cloneUint64Ptr(m.TrainingStep)
	if len(m.Tensors) > 0 {
		out.Tensors = make([]TensorDescriptor, len(m.Tensors))
		copy(out.Tensors, m.Tensors)
	}
	return out
}

func cloneIdentity(id SourceIdentity) SourceIdentity {
	out := id
	out.ExtraParameters = cloneStringMap(id.ExtraParameters)
	return out
}

func cloneWorkerRecord(r *WorkerRecord) *WorkerRecord {
	if r == nil {
		return nil
	}
	return &WorkerRecord{
		SourceID:          r.SourceID,
		WorkerID:          r.WorkerID,
		Identity:          cloneIdentity(r.Identity),
		Metadata:          cloneWorkerMetadata(r.Metadata),
		PublishedAtMillis: r.PublishedAtMillis,
	}
}

// Publish validates id and workerID, computes mx_source_id, server-stamps
// UpdatedAtMillis, and stores the worker record.
func (s *MemoryStore) Publish(ctx context.Context, id SourceIdentity, workerID string, meta WorkerMetadata) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err := ValidateIdentity(id); err != nil {
		return "", err
	}
	if err := ValidateWorkerID(workerID); err != nil {
		return "", err
	}
	sourceID, err := ComputeSourceID(id)
	if err != nil {
		return "", err
	}

	nowMs := s.clock().UnixMilli()
	m := cloneWorkerMetadata(meta)
	m.UpdatedAtMillis = nowMs
	m.SourceLoad = sanitizeLoad(m.SourceLoad)

	rec := &WorkerRecord{
		SourceID:          sourceID,
		WorkerID:          workerID,
		Identity:          cloneIdentity(id),
		Metadata:          m,
		PublishedAtMillis: nowMs,
	}

	s.mu.Lock()
	s.workers[workerKey{sourceID: sourceID, workerID: workerID}] = rec
	s.mu.Unlock()
	return sourceID, nil
}

// List returns matching lightweight source references sorted by (SourceID, WorkerID).
func (s *MemoryStore) List(ctx context.Context, filter ListFilter) ([]SourceInstanceRef, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	nowMs := s.clock().UnixMilli()
	hbMs := filter.HeartbeatTimeout.Milliseconds()

	s.mu.RLock()
	out := make([]SourceInstanceRef, 0, len(s.workers))
	for _, rec := range s.workers {
		if filter.SourceID != "" && rec.SourceID != filter.SourceID {
			continue
		}
		if filter.Status != nil && rec.Metadata.Status != *filter.Status {
			continue
		}
		if filter.ModelName != "" && rec.Identity.ModelName != filter.ModelName {
			continue
		}
		if filter.WorkerRank != nil && rec.Metadata.WorkerRank != *filter.WorkerRank {
			continue
		}
		if filter.MinTrainingStep != nil {
			if rec.Metadata.TrainingStep == nil || *rec.Metadata.TrainingStep < *filter.MinTrainingStep {
				continue
			}
		}
		if filter.MinUpdatedAtMillis != nil && rec.Metadata.UpdatedAtMillis < *filter.MinUpdatedAtMillis {
			continue
		}
		if filter.HeartbeatTimeout > 0 && rec.Metadata.Status == StatusReady {
			ageMs := nowMs - rec.Metadata.UpdatedAtMillis
			if ageMs > hbMs {
				continue
			}
		}

		out = append(out, SourceInstanceRef{
			SourceID:        rec.SourceID,
			WorkerID:        rec.WorkerID,
			ModelName:       rec.Identity.ModelName,
			WorkerRank:      rec.Metadata.WorkerRank,
			Status:          rec.Metadata.Status,
			Accelerator:     rec.Metadata.Accelerator,
			UpdatedAtMillis: rec.Metadata.UpdatedAtMillis,
			TrainingStep:    cloneUint64Ptr(rec.Metadata.TrainingStep),
			LayoutSignature: rec.Metadata.LayoutSignature,
			Topology:        cloneStringMap(rec.Metadata.Topology),
			SourceLoad:      cloneFloat64Ptr(rec.Metadata.SourceLoad),
		})
	}
	s.mu.RUnlock()

	sort.Slice(out, func(i, j int) bool {
		if out[i].SourceID != out[j].SourceID {
			return out[i].SourceID < out[j].SourceID
		}
		return out[i].WorkerID < out[j].WorkerID
	})

	if filter.Limit > 0 && len(out) > filter.Limit {
		out = out[:filter.Limit]
	}
	return out, nil
}

// Get returns a copy of the full WorkerRecord for (sourceID, workerID).
func (s *MemoryStore) Get(ctx context.Context, sourceID, workerID string) (*WorkerRecord, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.mu.RLock()
	rec, ok := s.workers[workerKey{sourceID: sourceID, workerID: workerID}]
	var cp *WorkerRecord
	if ok {
		cp = cloneWorkerRecord(rec)
	}
	s.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("worker (%s, %s): %w", sourceID, workerID, ErrNotFound)
	}
	return cp, nil
}

// UpdateStatus updates a worker's status, rank, server-stamped UpdatedAtMillis,
// and sanitized SourceLoad.
func (s *MemoryStore) UpdateStatus(ctx context.Context, sourceID, workerID string, rank uint32, status SourceStatus, load *float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	nowMs := s.clock().UnixMilli()
	sanitized := sanitizeLoad(load)

	s.mu.Lock()
	rec, ok := s.workers[workerKey{sourceID: sourceID, workerID: workerID}]
	if ok {
		rec.Metadata.WorkerRank = rank
		rec.Metadata.Status = status
		rec.Metadata.UpdatedAtMillis = nowMs
		rec.Metadata.SourceLoad = sanitized
	}
	s.mu.Unlock()
	if !ok {
		return fmt.Errorf("worker (%s, %s): %w", sourceID, workerID, ErrNotFound)
	}
	return nil
}

// RemoveWorker deletes the worker record for (sourceID, workerID).
func (s *MemoryStore) RemoveWorker(ctx context.Context, sourceID, workerID string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.mu.Lock()
	delete(s.workers, workerKey{sourceID: sourceID, workerID: workerID})
	s.mu.Unlock()
	return nil
}

// DonorLease performs a token-guarded cold-start donor lease operation scoped
// to sourceID. TTL must be in [1s, 600s] for Acquire and Renew.
func (s *MemoryStore) DonorLease(ctx context.Context, sourceID, ownerToken string, action LeaseAction, ttl time.Duration) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if sourceID == "" || ownerToken == "" {
		return false, fmt.Errorf("source_id and owner_token are required: %w", ErrInvalidArgument)
	}
	if action == LeaseAcquire || action == LeaseRenew {
		if ttl < minLeaseTTL || ttl > maxLeaseTTL {
			return false, fmt.Errorf("donor lease ttl %v must be within [%v, %v]: %w", ttl, minLeaseTTL, maxLeaseTTL, ErrInvalidArgument)
		}
	}

	now := s.clock()
	s.mu.Lock()
	defer s.mu.Unlock()

	cur, exists := s.leases[sourceID]
	if exists && !now.Before(cur.expiresAt) {
		delete(s.leases, sourceID)
		exists = false
	}

	switch action {
	case LeaseAcquire:
		if exists && cur.ownerToken != ownerToken {
			return false, nil
		}
		s.leases[sourceID] = donorLeaseEntry{
			ownerToken: ownerToken,
			expiresAt:  now.Add(ttl),
		}
		return true, nil
	case LeaseRenew:
		if !exists || cur.ownerToken != ownerToken {
			return false, nil
		}
		s.leases[sourceID] = donorLeaseEntry{
			ownerToken: ownerToken,
			expiresAt:  now.Add(ttl),
		}
		return true, nil
	case LeaseRelease:
		if !exists || cur.ownerToken != ownerToken {
			return false, nil
		}
		delete(s.leases, sourceID)
		return true, nil
	default:
		return false, fmt.Errorf("unknown lease action %d: %w", action, ErrInvalidArgument)
	}
}

// ReapOnce scans all workers in store at time now:
//  1. Any worker whose status is not [StatusStale] (including [StatusUnknown]
//     and [StatusInitializing]) with age > heartbeatTimeout is marked [StatusStale].
//  2. Any worker whose status is [StatusStale] with age > gcTimeout is removed.
func ReapOnce(ctx context.Context, store Store, now time.Time, heartbeatTimeout, gcTimeout time.Duration) (stale, removed int, err error) {
	workers, err := store.List(ctx, ListFilter{})
	if err != nil {
		return 0, 0, fmt.Errorf("reap list workers: %w", err)
	}
	nowMs := now.UnixMilli()
	hbMs := heartbeatTimeout.Milliseconds()
	gcMs := gcTimeout.Milliseconds()

	for _, w := range workers {
		ageMs := nowMs - w.UpdatedAtMillis
		if ageMs < 0 {
			ageMs = 0
		}
		if w.Status != StatusStale && ageMs > hbMs {
			if err := store.UpdateStatus(ctx, w.SourceID, w.WorkerID, w.WorkerRank, StatusStale, nil); err != nil {
				return stale, removed, fmt.Errorf("reap mark stale (%s, %s): %w", w.SourceID, w.WorkerID, err)
			}
			stale++
		} else if w.Status == StatusStale && ageMs > gcMs {
			if err := store.RemoveWorker(ctx, w.SourceID, w.WorkerID); err != nil {
				return stale, removed, fmt.Errorf("reap remove worker (%s, %s): %w", w.SourceID, w.WorkerID, err)
			}
			removed++
		}
	}
	return stale, removed, nil
}
