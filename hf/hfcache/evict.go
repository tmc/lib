package hfcache

import (
	"sort"
	"time"
)

// EvictReason identifies which rule selected a [CacheRecord] for eviction.
type EvictReason uint8

const (
	// EvictTimeThreshold indicates the record exceeded [EvictPolicy.UnusedThreshold].
	EvictTimeThreshold EvictReason = iota + 1
	// EvictCountLimit indicates the record was evicted to satisfy [EvictPolicy.MaxEntries].
	EvictCountLimit
	// EvictByteBudget indicates the record was evicted to satisfy [EvictPolicy.MaxBytes].
	EvictByteBudget
)

// String returns a short human-readable name for r.
func (r EvictReason) String() string {
	switch r {
	case EvictTimeThreshold:
		return "time_threshold"
	case EvictCountLimit:
		return "count_limit"
	case EvictByteBudget:
		return "byte_budget"
	default:
		return "unknown"
	}
}

// CacheRecord describes one cached entry evaluated by [PlanEviction].
type CacheRecord struct {
	Key        EntryKey
	SizeBytes  int64
	LastUsedAt time.Time
	Ready      bool // only Ready (downloaded) records are eligible for eviction
}

// EvictPolicy configures LRU eviction thresholds. Zero values disable their
// respective limits.
type EvictPolicy struct {
	UnusedThreshold time.Duration
	MaxEntries      int
	MaxBytes        int64
}

// EvictCandidate is one record selected for eviction together with whether its
// on-disk snapshot or entire repository directory may be deleted without
// breaking surviving sibling entries.
type EvictCandidate struct {
	Key            EntryKey
	Reason         EvictReason
	DeleteSnapshot bool
	DeleteWholeDir bool
}

// PlanEviction selects eligible (Ready) records to evict according to policy
// and computes survivor-aware deletion flags for each candidate.
//
// Records that are not Ready (for example, in-progress downloads) are never
// evicted and count as surviving siblings when deciding whether a snapshot or
// repository directory may be deleted.
func PlanEviction(records []CacheRecord, now time.Time, policy EvictPolicy) []EvictCandidate {
	type indexed struct {
		idx int
		rec CacheRecord
	}

	var ready []indexed
	for i, r := range records {
		if r.Ready {
			ready = append(ready, indexed{idx: i, rec: r})
		}
	}
	if len(ready) == 0 {
		return nil
	}

	// Sort ready records oldest-first, breaking ties deterministically by key.
	sort.Slice(ready, func(i, j int) bool {
		if !ready[i].rec.LastUsedAt.Equal(ready[j].rec.LastUsedAt) {
			return ready[i].rec.LastUsedAt.Before(ready[j].rec.LastUsedAt)
		}
		return ready[i].rec.Key.String() < ready[j].rec.Key.String()
	})

	selected := make(map[int]EvictReason)
	var order []int

	// 1. Time-based eviction.
	if policy.UnusedThreshold > 0 {
		cutoff := now.Add(-policy.UnusedThreshold)
		for _, item := range ready {
			if item.rec.LastUsedAt.Before(cutoff) {
				selected[item.idx] = EvictTimeThreshold
				order = append(order, item.idx)
			}
		}
	}

	// 2. Count-based eviction over remaining ready records.
	if policy.MaxEntries > 0 {
		remaining := len(ready) - len(selected)
		if remaining > policy.MaxEntries {
			toRemove := remaining - policy.MaxEntries
			for _, item := range ready {
				if toRemove == 0 {
					break
				}
				if _, ok := selected[item.idx]; ok {
					continue
				}
				selected[item.idx] = EvictCountLimit
				order = append(order, item.idx)
				toRemove--
			}
		}
	}

	// 3. Byte-budget eviction over remaining ready records.
	if policy.MaxBytes > 0 {
		var totalBytes int64
		for _, item := range ready {
			if _, ok := selected[item.idx]; ok {
				continue
			}
			if item.rec.SizeBytes > 0 {
				totalBytes += item.rec.SizeBytes
			}
		}
		for _, item := range ready {
			if totalBytes <= policy.MaxBytes {
				break
			}
			if _, ok := selected[item.idx]; ok {
				continue
			}
			selected[item.idx] = EvictByteBudget
			order = append(order, item.idx)
			if item.rec.SizeBytes > 0 {
				totalBytes -= item.rec.SizeBytes
			}
		}
	}

	if len(order) == 0 {
		return nil
	}

	// Compute survivor-aware deletion flags sequentially as each candidate is
	// evicted: a record is still alive until its own turn in order.
	evicted := make(map[int]bool, len(order))
	out := make([]EvictCandidate, 0, len(order))
	for _, idx := range order {
		evicted[idx] = true
		k := records[idx].Key

		var hasSibling bool
		var snapshotReferenced bool
		for j, other := range records {
			if j == idx || evicted[j] {
				continue
			}
			if other.Key.ModelName != k.ModelName {
				continue
			}
			hasSibling = true
			if other.Key.Revision == k.Revision || other.Key.Revision == "" || k.Revision == "" {
				snapshotReferenced = true
			}
		}

		cand := EvictCandidate{
			Key:    k,
			Reason: selected[idx],
		}
		if !hasSibling {
			cand.DeleteWholeDir = true
			cand.DeleteSnapshot = true
		} else if !snapshotReferenced {
			cand.DeleteSnapshot = true
		}
		out = append(out, cand)
	}
	return out
}
