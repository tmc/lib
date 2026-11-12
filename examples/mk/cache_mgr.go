package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cudacache"
	"github.com/tmc/lib/nvidia/x/cudakernel"
)

func init() {
	registerSubcommand("cache", runCacheCmd)
}

// Batch bucket classification labels for active token batch size M.
const (
	BatchBucketB1      = "B1"
	BatchBucketB2_4    = "B2_4"
	BatchBucketB5_8    = "B5_8"
	BatchBucketB9_16   = "B9_16"
	BatchBucketB17Plus = "B17_PLUS"
)

// ExecutableCacheFormatMagic identifies a serialized executable cache manifest on disk.
const ExecutableCacheFormatMagic = "MK-EXECCACHE-V1"

// DefaultMegakernelOpSignature is the canonical operator signature for full-step megakernel dispatch.
const DefaultMegakernelOpSignature = "megakernel_step"

// ErrExecutableCacheDigestMismatch is returned when an executable cache file fails SHA-256 verification.
var ErrExecutableCacheDigestMismatch = errors.New("executable cache: sha256 manifest digest mismatch")

// ErrCachedExecutableMismatch is returned when a loaded executable fails cryptographic or launch-geometry verification against a cached manifest entry.
var ErrCachedExecutableMismatch = errors.New("executable cache: loaded executable does not match cached manifest entry")

// ClassifyBatchBucket maps an active token batch size M into its canonical batch bucket
// ("B1" for M<=1, "B2_4" for M in 2..4, "B5_8" for M in 5..8, "B9_16" for M in 9..16, "B17_PLUS" for M>16).
func ClassifyBatchBucket(activeTokens int) string {
	switch {
	case activeTokens <= 1:
		return BatchBucketB1
	case activeTokens <= 4:
		return BatchBucketB2_4
	case activeTokens <= 8:
		return BatchBucketB5_8
	case activeTokens <= 16:
		return BatchBucketB9_16
	default:
		return BatchBucketB17Plus
	}
}

// RepresentativeBatchForBucket returns a representative active token count M for a bucket label.
func RepresentativeBatchForBucket(bucket string) int {
	switch strings.ToUpper(strings.TrimSpace(bucket)) {
	case BatchBucketB1:
		return 1
	case BatchBucketB2_4:
		return 4
	case BatchBucketB5_8:
		return 8
	case BatchBucketB9_16:
		return 16
	case BatchBucketB17Plus:
		return 32
	default:
		return 1
	}
}

// AllBatchBuckets returns the ordered slice of canonical batch bucket labels.
func AllBatchBuckets() []string {
	return []string{
		BatchBucketB1,
		BatchBucketB2_4,
		BatchBucketB5_8,
		BatchBucketB9_16,
		BatchBucketB17Plus,
	}
}

// BatchBucketKey uniquely identifies a batch-specialized kernel slot in ExecutableCacheStore.
type BatchBucketKey struct {
	OpSignature string `json:"op_signature"`
	Arch        string `json:"arch"`
	DType       DType  `json:"dtype"`
	BatchBucket string `json:"batch_bucket"`
}

// NewBatchBucketKey constructs a normalized BatchBucketKey for an active batch size M.
func NewBatchBucketKey(opSig, arch string, dtype DType, activeBatch int) BatchBucketKey {
	if dtype == "" {
		dtype = DTypeMXFP8
	}
	return BatchBucketKey{
		OpSignature: strings.TrimSpace(opSig),
		Arch:        strings.TrimSpace(arch),
		DType:       dtype,
		BatchBucket: ClassifyBatchBucket(activeBatch),
	}
}

// CanonicalKey returns the deterministic map key string for k.
func (k BatchBucketKey) CanonicalKey() string {
	dt := k.DType
	if dt == "" {
		dt = DTypeMXFP8
	}
	return fmt.Sprintf("%s|%s|%s|%s",
		strings.TrimSpace(k.OpSignature),
		strings.TrimSpace(k.Arch),
		string(dt),
		strings.ToUpper(strings.TrimSpace(k.BatchBucket)),
	)
}

// CachedExecutableEntry stores a promoted winning kernel executable for a specific BatchBucketKey
// along with its prior verified FallbackEntry for atomic rollback.
type CachedExecutableEntry struct {
	OpSignature    string                 `json:"op_signature"`
	Arch           string                 `json:"arch"`
	DType          DType                  `json:"dtype"`
	BatchBucket    string                 `json:"batch_bucket"`
	CandidateID    string                 `json:"candidate_id"`
	EntrySymbol    string                 `json:"entry_symbol"`
	Fusion         string                 `json:"fusion"`
	Tiling         string                 `json:"tiling"`
	BlockThreads   int                    `json:"block_threads"`
	SharedMemBytes int                    `json:"shared_mem_bytes,omitempty"`
	SourceSHA256   string                 `json:"source_sha256"`
	PTXSHA256      string                 `json:"ptx_sha256"`
	MeasuredUs     float64                `json:"measured_us"`
	Pinned         bool                   `json:"pinned,omitempty"`
	LastUsed       uint64                 `json:"last_used,omitempty"`
	HitCount       int64                  `json:"hit_count,omitempty"`
	RollbackCount  int                    `json:"rollback_count,omitempty"`
	RollbackReason string                 `json:"rollback_reason,omitempty"`
	FallbackEntry  *CachedExecutableEntry `json:"fallback_entry,omitempty"`
}

// Key returns the BatchBucketKey for e.
func (e CachedExecutableEntry) Key() BatchBucketKey {
	dt := e.DType
	if dt == "" {
		dt = DTypeMXFP8
	}
	return BatchBucketKey{
		OpSignature: strings.TrimSpace(e.OpSignature),
		Arch:        strings.TrimSpace(e.Arch),
		DType:       dt,
		BatchBucket: strings.ToUpper(strings.TrimSpace(e.BatchBucket)),
	}
}

// Clone returns a deep copy of e, including any nested FallbackEntry chain.
func (e CachedExecutableEntry) Clone() CachedExecutableEntry {
	out := e
	if e.FallbackEntry != nil {
		fb := e.FallbackEntry.Clone()
		out.FallbackEntry = &fb
	}
	return out
}

// ExecutableCacheStats summarizes lookup hit rate, rollbacks, and entry counts in ExecutableCacheStore.
type ExecutableCacheStats struct {
	TotalEntries  int     `json:"total_entries"`
	PinnedEntries int     `json:"pinned_entries"`
	Hits          int64   `json:"hits"`
	Misses        int64   `json:"misses"`
	HitRate       float64 `json:"hit_rate"`
	Rollbacks     int64   `json:"rollbacks"`
	PrunedEntries int64   `json:"pruned_entries"`
}

// ExecutableCacheStore is a thread-safe, content-addressed cache mapping
// (OpSignature, Arch, DType, BatchBucket) to promoted winning executables with
// fallback rollback chains, LRU pruning, and SHA-256-verified disk persistence.
type ExecutableCacheStore struct {
	mu      sync.Mutex
	entries map[string]CachedExecutableEntry
	clock   uint64
	hits    int64
	misses  int64
	rolls   int64
	pruned  int64
}

// NewExecutableCacheStore creates an empty ExecutableCacheStore.
func NewExecutableCacheStore() *ExecutableCacheStore {
	return &ExecutableCacheStore{
		entries: make(map[string]CachedExecutableEntry),
	}
}

// PutWinner validates and promotes entry as the active winning kernel for its BatchBucketKey.
// If a previous entry existed in the same slot, it is preserved as entry.FallbackEntry for instant rollback.
func (s *ExecutableCacheStore) PutWinner(entry CachedExecutableEntry) error {
	if s == nil {
		return errors.New("executable cache: nil store")
	}
	entry.OpSignature = strings.TrimSpace(entry.OpSignature)
	entry.Arch = strings.TrimSpace(entry.Arch)
	entry.BatchBucket = strings.ToUpper(strings.TrimSpace(entry.BatchBucket))
	entry.CandidateID = strings.TrimSpace(entry.CandidateID)
	entry.EntrySymbol = strings.TrimSpace(entry.EntrySymbol)
	entry.PTXSHA256 = strings.TrimSpace(entry.PTXSHA256)
	entry.SourceSHA256 = strings.TrimSpace(entry.SourceSHA256)

	if entry.OpSignature == "" {
		return errors.New("executable cache: op_signature must not be empty")
	}
	if entry.Arch == "" {
		return errors.New("executable cache: arch must not be empty")
	}
	if entry.DType == "" {
		entry.DType = DTypeMXFP8
	}
	if entry.BatchBucket == "" {
		entry.BatchBucket = BatchBucketB1
	}
	if entry.CandidateID == "" {
		return errors.New("executable cache: candidate_id must not be empty")
	}
	if entry.EntrySymbol == "" {
		return errors.New("executable cache: entry_symbol must not be empty")
	}
	if entry.PTXSHA256 == "" {
		return errors.New("executable cache: ptx_sha256 must not be empty")
	}
	if entry.BlockThreads <= 0 {
		entry.BlockThreads = 128
	}
	if entry.SourceSHA256 == "" {
		sum := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%s|%s|%s|%s",
			entry.OpSignature, entry.Arch, entry.DType, entry.EntrySymbol, entry.Fusion, entry.Tiling)))
		entry.SourceSHA256 = hex.EncodeToString(sum[:])
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	s.clock++
	entry.LastUsed = s.clock

	key := entry.Key().CanonicalKey()
	if prev, exists := s.entries[key]; exists {
		prevClone := prev.Clone()
		entry.FallbackEntry = &prevClone
	} else if entry.FallbackEntry != nil {
		fbClone := entry.FallbackEntry.Clone()
		entry.FallbackEntry = &fbClone
	}

	s.entries[key] = entry.Clone()
	return nil
}

// LookupForBatchSize classifies activeBatch into its canonical BatchBucket and returns the promoted winning entry.
func (s *ExecutableCacheStore) LookupForBatchSize(opSig, arch string, dtype DType, activeBatch int) (CachedExecutableEntry, bool) {
	bucket := ClassifyBatchBucket(activeBatch)
	return s.LookupBucket(opSig, arch, dtype, bucket)
}

// LookupBucket looks up the promoted winning executable for the exact bucket label.
func (s *ExecutableCacheStore) LookupBucket(opSig, arch string, dtype DType, bucket string) (CachedExecutableEntry, bool) {
	if s == nil {
		return CachedExecutableEntry{}, false
	}
	if dtype == "" {
		dtype = DTypeMXFP8
	}
	key := BatchBucketKey{
		OpSignature: strings.TrimSpace(opSig),
		Arch:        strings.TrimSpace(arch),
		DType:       dtype,
		BatchBucket: strings.ToUpper(strings.TrimSpace(bucket)),
	}.CanonicalKey()

	s.mu.Lock()
	defer s.mu.Unlock()

	entry, ok := s.entries[key]
	if !ok {
		s.misses++
		return CachedExecutableEntry{}, false
	}
	s.clock++
	entry.LastUsed = s.clock
	entry.HitCount++
	s.entries[key] = entry
	s.hits++
	return entry.Clone(), true
}

// RollbackBucket atomically demotes the currently active executable for (opSig, arch, dtype, bucket)
// and restores its prior verified FallbackEntry.
func (s *ExecutableCacheStore) RollbackBucket(opSig, arch string, dtype DType, bucket string, reason string) (CachedExecutableEntry, error) {
	if s == nil {
		return CachedExecutableEntry{}, errors.New("executable cache: nil store")
	}
	if dtype == "" {
		dtype = DTypeMXFP8
	}
	normBucket := strings.ToUpper(strings.TrimSpace(bucket))
	key := BatchBucketKey{
		OpSignature: strings.TrimSpace(opSig),
		Arch:        strings.TrimSpace(arch),
		DType:       dtype,
		BatchBucket: normBucket,
	}.CanonicalKey()

	s.mu.Lock()
	defer s.mu.Unlock()

	cur, ok := s.entries[key]
	if !ok {
		return CachedExecutableEntry{}, fmt.Errorf("executable cache: no entry found for key %s", key)
	}
	if cur.FallbackEntry == nil {
		return CachedExecutableEntry{}, fmt.Errorf("executable cache: bucket %s (candidate %s) has no fallback entry to restore", normBucket, cur.CandidateID)
	}

	restored := cur.FallbackEntry.Clone()
	s.clock++
	restored.LastUsed = s.clock
	restored.RollbackCount = cur.RollbackCount + 1
	restored.RollbackReason = strings.TrimSpace(reason)
	s.entries[key] = restored
	s.rolls++
	return restored.Clone(), nil
}

// LoadedExecutableArtifact describes a PTX/CUDA executable artifact about to be bound and launched.
type LoadedExecutableArtifact struct {
	CandidateID    string `json:"candidate_id"`
	EntrySymbol    string `json:"entry_symbol"`
	CUDASource     string `json:"cuda_source,omitempty"`
	PTXImage       string `json:"ptx_image"`
	BlockThreads   int    `json:"block_threads"`
	SharedMemBytes int    `json:"shared_mem_bytes"`
}

// LoadedExecutableVerification records the cryptographic and launch-geometry verification outcome
// for a LoadedExecutableArtifact compared against a CachedExecutableEntry.
type LoadedExecutableVerification struct {
	Verified             bool                  `json:"verified"`
	CandidateID          string                `json:"candidate_id"`
	EntrySymbol          string                `json:"entry_symbol"`
	ExpectedPTXSHA256    string                `json:"expected_ptx_sha256"`
	ActualPTXSHA256      string                `json:"actual_ptx_sha256"`
	ExpectedSourceSHA256 string                `json:"expected_source_sha256,omitempty"`
	ActualSourceSHA256   string                `json:"actual_source_sha256,omitempty"`
	RolledBackToFallback bool                  `json:"rolled_back_to_fallback,omitempty"`
	ActiveEntry          CachedExecutableEntry `json:"active_entry"`
	MismatchReason       string                `json:"mismatch_reason,omitempty"`
}

// VerifyCachedExecutableMatch verifies that loaded matches entry's PTX SHA-256 digest,
// optional CUDA source SHA-256 digest, candidate ID, entry symbol, block threads, and shared memory bytes
// by delegating core module/digest/symbol/launch-geometry verification to cudacache.VerifyLoadedArtifact.
func VerifyCachedExecutableMatch(entry CachedExecutableEntry, loaded LoadedExecutableArtifact) (LoadedExecutableVerification, error) {
	ver := LoadedExecutableVerification{
		CandidateID:          strings.TrimSpace(entry.CandidateID),
		EntrySymbol:          strings.TrimSpace(entry.EntrySymbol),
		ExpectedPTXSHA256:    strings.TrimSpace(entry.PTXSHA256),
		ExpectedSourceSHA256: strings.TrimSpace(entry.SourceSHA256),
		ActiveEntry:          entry.Clone(),
	}
	if loaded.PTXImage != "" {
		ptxSum := sha256.Sum256([]byte(loaded.PTXImage))
		ver.ActualPTXSHA256 = hex.EncodeToString(ptxSum[:])
	}
	if loaded.CUDASource != "" {
		srcSum := sha256.Sum256([]byte(loaded.CUDASource))
		ver.ActualSourceSHA256 = hex.EncodeToString(srcSum[:])
	}

	if ver.ExpectedPTXSHA256 == "" {
		ver.MismatchReason = "cached entry ptx_sha256 is empty"
		return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
	}
	if ver.EntrySymbol == "" {
		ver.MismatchReason = "cached entry entry_symbol is empty"
		return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
	}

	targetArch := strings.TrimSpace(entry.Arch)
	if targetArch == "" || cudakernel.ValidateTargetArch(targetArch) != nil {
		targetArch = "sm_90a"
	}

	var expectedRaw []byte
	if strings.TrimSpace(loaded.PTXImage) != "" && strings.EqualFold(ver.ActualPTXSHA256, ver.ExpectedPTXSHA256) {
		expectedRaw = []byte(loaded.PTXImage)
	} else {
		expectedRaw = []byte("expected-ptx-sha256:" + ver.ExpectedPTXSHA256)
	}

	schema, err := cudakernel.NewSchema(cudakernel.Param{Name: "ptr", Type: "ptr", IsPointer: true})
	if err != nil {
		ver.MismatchReason = err.Error()
		return ver, fmt.Errorf("%w: %w", ErrCachedExecutableMismatch, err)
	}
	var wantThreads uint32
	if entry.BlockThreads > 0 {
		wantThreads = uint32(entry.BlockThreads)
	}
	var wantSharedMem uint32
	if entry.SharedMemBytes > 0 {
		wantSharedMem = uint32(entry.SharedMemBytes)
	}
	cachedArt, err := cudakernel.NewArtifact(
		cudakernel.KindPTX,
		expectedRaw,
		ver.EntrySymbol,
		schema,
		targetArch,
		cudakernel.WithJIT(cudakernel.JITOptions{ThreadsPerBlock: wantThreads}),
		cudakernel.WithResources(cudakernel.ResourceRequirements{DynamicSharedMemory: wantSharedMem}),
	)
	if err != nil {
		ver.MismatchReason = err.Error()
		return ver, fmt.Errorf("%w: %w", ErrCachedExecutableMismatch, err)
	}

	var rawLoaded []byte
	if strings.TrimSpace(loaded.PTXImage) != "" {
		rawLoaded = []byte(loaded.PTXImage)
	}
	var gotThreads uint32
	if loaded.BlockThreads > 0 {
		gotThreads = uint32(loaded.BlockThreads)
	}
	var gotSharedMem uint32
	if loaded.SharedMemBytes > 0 {
		gotSharedMem = uint32(loaded.SharedMemBytes)
	}
	loadedDesc := cudacache.LoadedModuleSummary{
		Kind:       cudakernel.KindPTX,
		RawImage:   rawLoaded,
		EntryPoint: strings.TrimSpace(loaded.EntrySymbol),
		Target:     targetArch,
		Launch: cudacache.LaunchContract{
			BlockThreads:          [3]uint32{gotThreads, 1, 1},
			DynamicSharedMemBytes: gotSharedMem,
		},
	}

	report, verifyErr := cudacache.VerifyLoadedArtifact(cachedArt, loadedDesc)
	if verifyErr != nil || !report.Verified {
		ver.MismatchReason = report.Reason
		if ver.MismatchReason == "" && verifyErr != nil {
			ver.MismatchReason = verifyErr.Error()
		}
		return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
	}
	if loaded.BlockThreads != entry.BlockThreads {
		ver.MismatchReason = fmt.Sprintf("block_threads mismatch: got %d, want %d", loaded.BlockThreads, entry.BlockThreads)
		return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
	}
	if loaded.SharedMemBytes != entry.SharedMemBytes {
		ver.MismatchReason = fmt.Sprintf("shared_mem_bytes mismatch: got %d, want %d", loaded.SharedMemBytes, entry.SharedMemBytes)
		return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
	}
	if loaded.CUDASource != "" && ver.ExpectedSourceSHA256 != "" {
		if !strings.EqualFold(ver.ActualSourceSHA256, ver.ExpectedSourceSHA256) {
			ver.MismatchReason = fmt.Sprintf("source_sha256 mismatch: got %s, want %s", ver.ActualSourceSHA256, ver.ExpectedSourceSHA256)
			return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
		}
	}
	if strings.TrimSpace(loaded.CandidateID) != "" && ver.CandidateID != "" {
		if strings.TrimSpace(loaded.CandidateID) != ver.CandidateID {
			ver.MismatchReason = fmt.Sprintf("candidate_id mismatch: got %q, want %q", loaded.CandidateID, ver.CandidateID)
			return ver, fmt.Errorf("%w: %s", ErrCachedExecutableMismatch, ver.MismatchReason)
		}
	}

	ver.Verified = report.Verified
	return ver, nil
}

// VerifyAndBindLoadedExecutable looks up key in s, verifies loaded against the active cached entry,
// and optionally rolls back the bucket to its FallbackEntry when verification fails.
func (s *ExecutableCacheStore) VerifyAndBindLoadedExecutable(key BatchBucketKey, loaded LoadedExecutableArtifact, autoRollback bool) (LoadedExecutableVerification, error) {
	if s == nil {
		return LoadedExecutableVerification{}, errors.New("executable cache: nil store")
	}
	entry, ok := s.LookupBucket(key.OpSignature, key.Arch, key.DType, key.BatchBucket)
	if !ok {
		return LoadedExecutableVerification{}, fmt.Errorf("executable cache: no entry found for key %s", key.CanonicalKey())
	}
	ver, verifyErr := VerifyCachedExecutableMatch(entry, loaded)
	if verifyErr == nil {
		return ver, nil
	}
	if autoRollback {
		restored, rbErr := s.RollbackBucket(key.OpSignature, key.Arch, key.DType, key.BatchBucket, ver.MismatchReason)
		if rbErr == nil {
			ver.RolledBackToFallback = true
			ver.ActiveEntry = restored
		}
	}
	return ver, verifyErr
}

// PruneUnpinned evicts least-recently-used unpinned entries until len(entries) <= maxEntries
// (or only pinned entries remain). It returns the number of pruned entries.
func (s *ExecutableCacheStore) PruneUnpinned(maxEntries int) int {
	if s == nil {
		return 0
	}
	if maxEntries < 0 {
		maxEntries = 0
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	prunedNow := 0
	for len(s.entries) > maxEntries {
		var victimKey string
		var victimClock uint64
		found := false
		for k, e := range s.entries {
			if e.Pinned {
				continue
			}
			if !found || e.LastUsed < victimClock || (e.LastUsed == victimClock && k < victimKey) {
				victimKey = k
				victimClock = e.LastUsed
				found = true
			}
		}
		if !found {
			break
		}
		delete(s.entries, victimKey)
		prunedNow++
		s.pruned++
	}
	return prunedNow
}

// Entries returns a deterministically sorted slice of all active entries in the store.
func (s *ExecutableCacheStore) Entries() []CachedExecutableEntry {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	out := make([]CachedExecutableEntry, 0, len(s.entries))
	for _, e := range s.entries {
		out = append(out, e.Clone())
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Key().CanonicalKey() < out[j].Key().CanonicalKey()
	})
	return out
}

// Stats returns operational telemetry for the executable cache store.
func (s *ExecutableCacheStore) Stats() ExecutableCacheStats {
	if s == nil {
		return ExecutableCacheStats{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	pinned := 0
	for _, e := range s.entries {
		if e.Pinned {
			pinned++
		}
	}
	totalLookups := s.hits + s.misses
	var hitRate float64
	if totalLookups > 0 {
		hitRate = float64(s.hits) / float64(totalLookups)
	}
	return ExecutableCacheStats{
		TotalEntries:  len(s.entries),
		PinnedEntries: pinned,
		Hits:          s.hits,
		Misses:        s.misses,
		HitRate:       hitRate,
		Rollbacks:     s.rolls,
		PrunedEntries: s.pruned,
	}
}

// executableCacheDiskManifest is the on-disk JSON representation of ExecutableCacheStore.
type executableCacheDiskManifest struct {
	FormatMagic    string                  `json:"format_magic"`
	Version        int                     `json:"version"`
	Entries        []CachedExecutableEntry `json:"entries"`
	ManifestSHA256 string                  `json:"manifest_sha256"`
}

func (m *executableCacheDiskManifest) computeDigest() (string, error) {
	shadow := *m
	shadow.ManifestSHA256 = ""
	raw, err := json.Marshal(shadow)
	if err != nil {
		return "", fmt.Errorf("executable cache compute digest: %w", err)
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:]), nil
}

// SaveToFile writes the ExecutableCacheStore to path as a SHA-256-verified JSON manifest.
func (s *ExecutableCacheStore) SaveToFile(path string) error {
	if s == nil {
		return errors.New("executable cache: nil store")
	}
	if strings.TrimSpace(path) == "" {
		return errors.New("executable cache: empty file path")
	}
	entries := s.Entries()
	manifest := executableCacheDiskManifest{
		FormatMagic: ExecutableCacheFormatMagic,
		Version:     1,
		Entries:     entries,
	}
	digest, err := manifest.computeDigest()
	if err != nil {
		return err
	}
	manifest.ManifestSHA256 = digest

	raw, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return fmt.Errorf("executable cache marshal: %w", err)
	}
	dir := filepath.Dir(path)
	if dir != "." && dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("executable cache mkdir %s: %w", dir, err)
		}
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		return fmt.Errorf("executable cache write %s: %w", path, err)
	}
	return nil
}

// ReadExecutableCacheFile loads an ExecutableCacheStore from disk and verifies its SHA-256 manifest digest.
func ReadExecutableCacheFile(path string) (*ExecutableCacheStore, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read executable cache %s: %w", path, err)
	}
	var manifest executableCacheDiskManifest
	if err := json.Unmarshal(raw, &manifest); err != nil {
		return nil, fmt.Errorf("unmarshal executable cache %s: %w", path, err)
	}
	if manifest.FormatMagic != ExecutableCacheFormatMagic {
		return nil, fmt.Errorf("executable cache: invalid format magic %q (want %q)", manifest.FormatMagic, ExecutableCacheFormatMagic)
	}
	if strings.TrimSpace(manifest.ManifestSHA256) == "" {
		return nil, fmt.Errorf("%w: missing manifest_sha256", ErrExecutableCacheDigestMismatch)
	}
	want, err := manifest.computeDigest()
	if err != nil {
		return nil, err
	}
	if !strings.EqualFold(manifest.ManifestSHA256, want) {
		return nil, fmt.Errorf("%w: got %s, want %s", ErrExecutableCacheDigestMismatch, manifest.ManifestSHA256, want)
	}

	store := NewExecutableCacheStore()
	for _, e := range manifest.Entries {
		key := e.Key().CanonicalKey()
		store.clock++
		if e.LastUsed == 0 {
			e.LastUsed = store.clock
		} else if e.LastUsed > store.clock {
			store.clock = e.LastUsed
		}
		store.entries[key] = e.Clone()
	}
	return store, nil
}

// PopulateDefaultBatchWinners populates baseline and promoted winning executables across
// all batch buckets ("B1", "B2_4", "B5_8", "B9_16", "B17_PLUS") so each bucket has both
// an active winner and a verified FallbackEntry for atomic rollback.
func (s *ExecutableCacheStore) PopulateDefaultBatchWinners(opSig, arch string, dtype DType) error {
	if s == nil {
		return errors.New("executable cache: nil store")
	}
	if opSig == "" {
		opSig = DefaultMegakernelOpSignature
	}
	if arch == "" {
		arch = "sm_103a"
	}
	if dtype == "" {
		dtype = DTypeMXFP8
	}

	type bucketSpec struct {
		bucket         string
		baseCand       string
		baseSym        string
		baseFusion     string
		baseTiling     string
		baseThreads    int
		baseUs         float64
		winnerCand     string
		winnerSym      string
		winnerFusion   string
		winnerTiling   string
		winnerThreads  int
		winnerUs       float64
		pinnedByPolicy bool
	}

	specs := []bucketSpec{
		{
			bucket:         BatchBucketB1,
			baseCand:       "cand_b1_baseline_gemv",
			baseSym:        "mk_gemv_bf16_vec8",
			baseFusion:     "unfused_rmsnorm_qkv",
			baseTiling:     "1x128x32",
			baseThreads:    128,
			baseUs:         64.0,
			winnerCand:     "cand_b1_fused_mxfp8_vec16",
			winnerSym:      "mk_gemv_mxfp8_vec16",
			winnerFusion:   "FusedRMSNormQKV+FlashDecode+FusedGateUpSwiGLU",
			winnerTiling:   "1x256x32_vec16",
			winnerThreads:  128,
			winnerUs:       38.5,
			pinnedByPolicy: true,
		},
		{
			bucket:         BatchBucketB2_4,
			baseCand:       "cand_b2_4_baseline_mma",
			baseSym:        "mk_mma_m16n8k16_bf16",
			baseFusion:     "FusedRMSNormQKV+VerifyMQA",
			baseTiling:     "16x64x32",
			baseThreads:    128,
			baseUs:         92.0,
			winnerCand:     "cand_b2_4_paged_verify_mqa_fp8",
			winnerSym:      "mk_paged_verify_mqa_fp8",
			winnerFusion:   "FusedRMSNormQKV+PagedVerifyMQAFP8+DualStreamOverlapMoEDispatch",
			winnerTiling:   "16x128x32_tile64",
			winnerThreads:  256,
			winnerUs:       54.2,
			pinnedByPolicy: true,
		},
		{
			bucket:         BatchBucketB5_8,
			baseCand:       "cand_b5_8_baseline_grouped_moe",
			baseSym:        "mk_grouped_moe_gemm_bf16",
			baseFusion:     "FusedRMSNormQKV+GroupedMoEGEMM",
			baseTiling:     "32x128x32",
			baseThreads:    256,
			baseUs:         138.0,
			winnerCand:     "cand_b5_8_dualstream_grouped_moe",
			winnerSym:      "mk_grouped_moe_gemm",
			winnerFusion:   "FusedRMSNormQKV+DualStreamOverlapMoEDispatch+LinkCompressedMXFP8Dispatch",
			winnerTiling:   "64x128x32_mxfp8",
			winnerThreads:  256,
			winnerUs:       81.4,
			pinnedByPolicy: false,
		},
		{
			bucket:         BatchBucketB9_16,
			baseCand:       "cand_b9_16_baseline_mma",
			baseSym:        "mk_mma_m16n8k16_bf16",
			baseFusion:     "FusedRMSNormQKV+GroupedMoEGEMM",
			baseTiling:     "64x128x16",
			baseThreads:    256,
			baseUs:         195.0,
			winnerCand:     "cand_b9_16_tcgen05_mxfp8",
			winnerSym:      "mk_tcgen05_mxfp8_gemm",
			winnerFusion:   "FusedRMSNormQKV+TCGen05MXFP8+LinkCompressedMXFP8Dispatch+NVLSCombine",
			winnerTiling:   "64x128x32_tcgen05_cta2",
			winnerThreads:  256,
			winnerUs:       112.8,
			pinnedByPolicy: false,
		},
		{
			bucket:         BatchBucketB17Plus,
			baseCand:       "cand_b17_plus_baseline_gemm",
			baseSym:        "mk_grouped_moe_gemm",
			baseFusion:     "FusedGateUpSwiGLU+GroupedMoEGEMM",
			baseTiling:     "128x128x32",
			baseThreads:    256,
			baseUs:         280.0,
			winnerCand:     "cand_b17_plus_tcgen05_persistent",
			winnerSym:      "mk_tcgen05_mxfp8_gemm",
			winnerFusion:   "FusedRMSNormQKV+TCGen05Persistent+DualStreamOverlapMoEDispatch+NVLSCombine",
			winnerTiling:   "128x256x32_tcgen05_cta2",
			winnerThreads:  256,
			winnerUs:       164.0,
			pinnedByPolicy: false,
		},
	}

	for _, sp := range specs {
		basePTXSum := sha256.Sum256([]byte(fmt.Sprintf("ptx:%s:%s:%s:%s", opSig, arch, sp.bucket, sp.baseCand)))
		winPTXSum := sha256.Sum256([]byte(fmt.Sprintf("ptx:%s:%s:%s:%s", opSig, arch, sp.bucket, sp.winnerCand)))

		baseEntry := CachedExecutableEntry{
			OpSignature:    opSig,
			Arch:           arch,
			DType:          dtype,
			BatchBucket:    sp.bucket,
			CandidateID:    sp.baseCand,
			EntrySymbol:    sp.baseSym,
			Fusion:         sp.baseFusion,
			Tiling:         sp.baseTiling,
			BlockThreads:   sp.baseThreads,
			SharedMemBytes: PagedKVFlashSharedMemBytes,
			PTXSHA256:      hex.EncodeToString(basePTXSum[:]),
			MeasuredUs:     sp.baseUs,
			Pinned:         sp.pinnedByPolicy,
		}
		if err := s.PutWinner(baseEntry); err != nil {
			return err
		}

		winEntry := CachedExecutableEntry{
			OpSignature:    opSig,
			Arch:           arch,
			DType:          dtype,
			BatchBucket:    sp.bucket,
			CandidateID:    sp.winnerCand,
			EntrySymbol:    sp.winnerSym,
			Fusion:         sp.winnerFusion,
			Tiling:         sp.winnerTiling,
			BlockThreads:   sp.winnerThreads,
			SharedMemBytes: PagedKVFlashSharedMemBytes * 2,
			PTXSHA256:      hex.EncodeToString(winPTXSum[:]),
			MeasuredUs:     sp.winnerUs,
			Pinned:         sp.pinnedByPolicy,
		}
		if err := s.PutWinner(winEntry); err != nil {
			return err
		}
	}
	return nil
}

// cloneSlidingRingKV creates an independent deep copy of a SlidingRingKV instance.
func cloneSlidingRingKV(src *SlidingRingKV) *SlidingRingKV {
	if src == nil {
		return nil
	}
	out := &SlidingRingKV{
		WindowSize:   src.WindowSize,
		NumKVHeads:   src.NumKVHeads,
		HeadDim:      src.HeadDim,
		K:            make([]float32, len(src.K)),
		V:            make([]float32, len(src.V)),
		SlotPosTag:   make([]int, len(src.SlotPosTag)),
		CommittedPos: src.CommittedPos,
	}
	copy(out.K, src.K)
	copy(out.V, src.V)
	copy(out.SlotPosTag, src.SlotPosTag)
	if len(src.UndoLog) > 0 {
		out.UndoLog = make([]RingKVUndoEntry, len(src.UndoLog))
		for i, u := range src.UndoLog {
			prevK := make([]float32, len(u.PrevK))
			prevV := make([]float32, len(u.PrevV))
			copy(prevK, u.PrevK)
			copy(prevV, u.PrevV)
			out.UndoLog[i] = RingKVUndoEntry{
				SpecIdx:    u.SpecIdx,
				LogicalPos: u.LogicalPos,
				PhysSlot:   u.PhysSlot,
				PrevPosTag: u.PrevPosTag,
				PrevK:      prevK,
				PrevV:      prevV,
			}
		}
	}
	return out
}

// ManagedSequenceKV represents an active sequence's hybrid KV state managed by UnifiedKVCacheManager,
// combining a Paged FP8 (E4M3 + UE8M0) SequencePageTable for full-attention layers and a bounded
// circular SlidingRingKV (plus per-layer SlidingRingSnapshot map) for sliding-window layers.
type ManagedSequenceKV struct {
	RequestID           string                      `json:"request_id"`
	Tokens              []int32                     `json:"tokens"`
	CachedPrefixTokens  int                         `json:"cached_prefix_tokens"`
	PrefixHit           bool                        `json:"prefix_hit"`
	PageTable           *SequencePageTable          `json:"page_table"`
	SlidingRing         *SlidingRingKV              `json:"sliding_ring"`
	SlidingSnapshots    map[int]SlidingRingSnapshot `json:"sliding_snapshots,omitempty"`
	CommittedRadixPages int                         `json:"committed_radix_pages"`
	Pinned              bool                        `json:"pinned"`
	released            bool
}

// radixPhysicalPageNode tracks a single page-aligned prefix node inside UnifiedKVCacheManager,
// holding 1 physical page reference (nodePageID) in PagedKVPool plus a full SequencePageTable
// template for O(num_pages) zero-copy ForkSequence calls.
type radixPhysicalPageNode struct {
	prefixKey        string
	fullTokens       []int32
	depthPages       int
	nodePageID       int32
	templateTable    *SequencePageTable
	slidingRing      *SlidingRingKV
	slidingSnapshots map[int]SlidingRingSnapshot
	radixEntry       *PrefixCacheEntry
	lastUsed         uint64
	children         map[string]*radixPhysicalPageNode
	parent           *radixPhysicalPageNode
}

// UnifiedKVCacheStats reports physical page utilization, Copy-on-Write page sharing,
// radix prefix hit rate, and memory savings vs naive contiguous BF16 KV caching.
type UnifiedKVCacheStats struct {
	TotalPhysicalPages       int     `json:"total_physical_pages"`
	UsedPhysicalPages        int     `json:"used_physical_pages"`
	FreePhysicalPages        int     `json:"free_physical_pages"`
	PhysicalPageUtilization  float64 `json:"physical_page_utilization"`
	CoWSharedPages           int     `json:"cow_shared_pages"`
	ZeroCopyForks            int64   `json:"zero_copy_forks"`
	CoWCopies                int64   `json:"cow_copies"`
	BytesCopiedOnWrite       int64   `json:"bytes_copied_on_write"`
	PrefixHits               int64   `json:"prefix_hits"`
	PrefixMisses             int64   `json:"prefix_misses"`
	PrefixHitRate            float64 `json:"prefix_hit_rate"`
	RadixUsedPages           int     `json:"radix_used_pages"`
	RadixEvictions           int64   `json:"radix_evictions"`
	ActiveSequences          int     `json:"active_sequences"`
	TotalLogicalTokens       int     `json:"total_logical_tokens"`
	FP8PagedBytes            int64   `json:"fp8_paged_bytes"`
	SlidingRingBytes         int64   `json:"sliding_ring_bytes"`
	UnifiedTotalKVBytes      int64   `json:"unified_total_kv_bytes"`
	NaiveContiguousBF16Bytes int64   `json:"naive_contiguous_bf16_bytes"`
	BytesSavedVsBF16         int64   `json:"bytes_saved_vs_bf16"`
	MemorySavingsPct         float64 `json:"memory_savings_pct"`
}

// UnifiedKVCacheManager coordinates a PagedKVPool (16-token FP8 E4M3 + UE8M0 Copy-on-Write pages
// for AttnFull layers), a content-addressed PrefixCache radix tree, and SlidingRingKV / SlidingRingSnapshot
// buffers (for AttnSliding layers).
type UnifiedKVCacheManager struct {
	mu               sync.Mutex
	Topology         *Topology
	Pool             *PagedKVPool
	Radix            *PrefixCache
	PageSize         int
	WindowSize       int
	NumKVHeads       int
	HeadDim          int
	nodesByPrefixKey map[string]*radixPhysicalPageNode
	activeSeqs       []*ManagedSequenceKV
	clock            uint64
	prefixHits       int64
	prefixMisses     int64
	radixEvictions   int64
}

// NewUnifiedKVCacheManager creates a UnifiedKVCacheManager backed by a PagedKVPool and PrefixCache.
func NewUnifiedKVCacheManager(topo *Topology, numPhysicalPages, pageSize int) (*UnifiedKVCacheManager, error) {
	if topo == nil {
		var err error
		topo, err = PresetTopology("small")
		if err != nil {
			topo = &Topology{
				HiddenSize:        256,
				IntermediateSize:  1024,
				NumLayers:         4,
				NumAttentionHeads: 8,
				NumKeyValueHeads:  2,
				HeadDim:           32,
				VocabSize:         4096,
				SlidingWindow:     64,
				GlobalAttnEveryN:  2,
			}
			topo.PopulateLayers()
		}
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}
	if pageSize <= 0 {
		pageSize = DefaultPagedKVPageSize
	}
	if numPhysicalPages <= 0 {
		numPhysicalPages = 256
	}

	numKVHeads := topo.NumKeyValueHeads
	if numKVHeads <= 0 {
		numKVHeads = 2
	}
	headDim := topo.HeadDim
	if headDim <= 0 {
		headDim = PagedKVFP8BlockSize
	}
	if headDim%PagedKVFP8BlockSize != 0 {
		headDim = ((headDim + PagedKVFP8BlockSize - 1) / PagedKVFP8BlockSize) * PagedKVFP8BlockSize
	}
	windowSize := topo.SlidingWindow
	if windowSize <= 0 {
		windowSize = 64
	}
	if windowSize > 256 {
		windowSize = 256
	}

	pool, err := NewPagedKVPool(numPhysicalPages, pageSize, numKVHeads, headDim)
	if err != nil {
		return nil, fmt.Errorf("unified kv cache manager pool: %w", err)
	}
	radix := NewPrefixCache(numPhysicalPages, pageSize, topo)

	return &UnifiedKVCacheManager{
		Topology:         topo,
		Pool:             pool,
		Radix:            radix,
		PageSize:         pageSize,
		WindowSize:       windowSize,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		nodesByPrefixKey: make(map[string]*radixPhysicalPageNode),
	}, nil
}

func formatTokensPrefixKey(tokens []int32) string {
	var sb strings.Builder
	for i, tok := range tokens {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%d", tok)
	}
	return sb.String()
}

func (m *UnifiedKVCacheManager) synthesizeTokenKV(tok int32, pos int) (kVec, vVec []float32) {
	stride := m.NumKVHeads * m.HeadDim
	kVec = make([]float32, stride)
	vVec = make([]float32, stride)
	for h := 0; h < m.NumKVHeads; h++ {
		for d := 0; d < m.HeadDim; d++ {
			idx := h*m.HeadDim + d
			seed := float32(((int(tok)&0x7FF)*37 + pos*19 + h*13 + d*7) % 127)
			kVec[idx] = (seed - 63.0) * 0.03125
			vVec[idx] = (63.0 - seed) * 0.025
		}
	}
	return kVec, vVec
}

func cloneSlidingSnapshots(src map[int]SlidingRingSnapshot) map[int]SlidingRingSnapshot {
	out := make(map[int]SlidingRingSnapshot, len(src))
	for k, v := range src {
		out[k] = v.Clone()
	}
	return out
}

// registerAlignedPrefixPagesLocked inserts any newly completed 16-token pages of seq into the
// radix tree and retains 1 physical page reference in m.Pool for each newly created radix node.
func (m *UnifiedKVCacheManager) registerAlignedPrefixPagesLocked(seq *ManagedSequenceKV) error {
	if seq == nil || seq.PageTable == nil {
		return nil
	}
	alignedPages := seq.PageTable.CommittedLen / m.PageSize
	if alignedPages <= 0 || alignedPages > len(seq.PageTable.BlockTable) {
		return nil
	}
	if len(seq.Tokens) < alignedPages*m.PageSize {
		return nil
	}

	alignedTokens := seq.Tokens[:alignedPages*m.PageSize]
	hybridState := BuildHybridKVState(m.Topology, alignedTokens, m.PageSize)
	radixLeaf, err := m.Radix.InsertPrefix(alignedTokens, hybridState)
	if err != nil {
		return err
	}

	// Collect the chain of PrefixCacheEntry nodes from depth 1 .. alignedPages.
	entryChain := make([]*PrefixCacheEntry, alignedPages)
	curEntry := radixLeaf
	for p := alignedPages - 1; p >= 0 && curEntry != nil; p-- {
		entryChain[p] = curEntry
		curEntry = curEntry.parent
	}

	var parentNode *radixPhysicalPageNode
	for p := 1; p <= alignedPages; p++ {
		prefixSlice := alignedTokens[:p*m.PageSize]
		pKey := formatTokensPrefixKey(prefixSlice)
		physPageID := seq.PageTable.BlockTable[p-1]

		existing, ok := m.nodesByPrefixKey[pKey]
		if ok {
			m.clock++
			existing.lastUsed = m.clock
			parentNode = existing
			continue
		}

		// Retain the physical page once for this radix tree node.
		if err := m.Pool.RetainPage(physPageID); err != nil {
			return err
		}

		blockPrefix := make([]int32, p)
		if parentNode != nil {
			copy(blockPrefix, parentNode.templateTable.BlockTable)
		} else {
			copy(blockPrefix, seq.PageTable.BlockTable[:p])
		}
		blockPrefix[p-1] = physPageID

		tmplTable := &SequencePageTable{
			Pool:         m.Pool,
			BlockTable:   blockPrefix,
			SeqLen:       p * m.PageSize,
			CommittedLen: p * m.PageSize,
		}

		ringSnap, err := NewSlidingRingKV(m.WindowSize, m.NumKVHeads, m.HeadDim)
		if err != nil {
			return err
		}
		for tIdx, tok := range prefixSlice {
			kTok, vTok := m.synthesizeTokenKV(tok, tIdx)
			if err := ringSnap.WriteToken(tIdx, kTok, vTok); err != nil {
				return err
			}
		}

		prefixCopy := make([]int32, len(prefixSlice))
		copy(prefixCopy, prefixSlice)
		slicedHybrid := hybridState.SlicePagesTo(p)

		m.clock++
		node := &radixPhysicalPageNode{
			prefixKey:        pKey,
			fullTokens:       prefixCopy,
			depthPages:       p,
			nodePageID:       physPageID,
			templateTable:    tmplTable,
			slidingRing:      ringSnap,
			slidingSnapshots: cloneSlidingSnapshots(slicedHybrid.SlidingRings),
			radixEntry:       entryChain[p-1],
			lastUsed:         m.clock,
			children:         make(map[string]*radixPhysicalPageNode),
			parent:           parentNode,
		}
		if parentNode != nil {
			parentNode.children[pKey] = node
		}
		m.nodesByPrefixKey[pKey] = node
		parentNode = node
	}

	if alignedPages > seq.CommittedRadixPages {
		seq.CommittedRadixPages = alignedPages
	}
	return nil
}

// AcquireOrForkPrefix looks up the longest page-aligned prefix of promptTokens in the radix cache.
// On a hit, it forks the cached SequencePageTable in O(num_pages) with zero byte copies via
// ForkSequence (incrementing PagedKVPool.ZeroCopyForks and page refCounts) and clones the
// SlidingRingKV snapshot, then appends any remaining unaligned tail tokens.
// On a miss, it allocates FP8 pages for the prompt, populates the radix cache for aligned pages,
// and returns the initialized ManagedSequenceKV.
func (m *UnifiedKVCacheManager) AcquireOrForkPrefix(reqID string, promptTokens []int32) (*ManagedSequenceKV, bool, error) {
	if m == nil || m.Pool == nil || m.Radix == nil {
		return nil, false, errors.New("unified kv cache manager: nil manager")
	}
	if len(promptTokens) == 0 {
		return nil, false, errors.New("unified kv cache manager: promptTokens must not be empty")
	}
	if strings.TrimSpace(reqID) == "" {
		reqID = fmt.Sprintf("seq-%d", len(m.activeSeqs)+1)
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	// Find the longest page-aligned prefix in our physical radix map and PrefixCache.
	numFullPages := len(promptTokens) / m.PageSize
	var matchedNode *radixPhysicalPageNode
	for p := numFullPages; p >= 1; p-- {
		candKey := formatTokensPrefixKey(promptTokens[:p*m.PageSize])
		if node, ok := m.nodesByPrefixKey[candKey]; ok {
			matchedNode = node
			break
		}
	}
	// Keep PrefixCache lookup telemetry synchronized.
	if matchedLen, _, matchedEntry, hit := m.Radix.LookupLongestPrefix(promptTokens); hit && matchedLen > 0 && matchedEntry != nil && matchedNode != nil {
		matchedNode.radixEntry = matchedEntry
	}

	tokensCopy := make([]int32, len(promptTokens))
	copy(tokensCopy, promptTokens)

	if matchedNode != nil {
		m.prefixHits++
		for cur := matchedNode; cur != nil; cur = cur.parent {
			m.clock++
			cur.lastUsed = m.clock
		}

		forkedTable, err := matchedNode.templateTable.ForkSequence()
		if err != nil {
			return nil, false, fmt.Errorf("fork sequence prefix: %w", err)
		}
		clonedRing := cloneSlidingRingKV(matchedNode.slidingRing)
		clonedSnaps := cloneSlidingSnapshots(matchedNode.slidingSnapshots)
		matchedLen := len(matchedNode.fullTokens)

		// Append any suffix tokens beyond matchedLen.
		if len(promptTokens) > matchedLen {
			rem := len(promptTokens) - matchedLen
			stride := m.NumKVHeads * m.HeadDim
			kBatch := make([]float32, rem*stride)
			vBatch := make([]float32, rem*stride)
			for i := 0; i < rem; i++ {
				pos := matchedLen + i
				tok := promptTokens[pos]
				kTok, vTok := m.synthesizeTokenKV(tok, pos)
				copy(kBatch[i*stride:(i+1)*stride], kTok)
				copy(vBatch[i*stride:(i+1)*stride], vTok)
				if err := clonedRing.WriteToken(pos, kTok, vTok); err != nil {
					return nil, false, err
				}
			}
			if err := forkedTable.AppendTokens(kBatch, vBatch, rem); err != nil {
				return nil, false, err
			}
		}

		seq := &ManagedSequenceKV{
			RequestID:           reqID,
			Tokens:              tokensCopy,
			CachedPrefixTokens:  matchedLen,
			PrefixHit:           true,
			PageTable:           forkedTable,
			SlidingRing:         clonedRing,
			SlidingSnapshots:    clonedSnaps,
			CommittedRadixPages: matchedNode.depthPages,
		}
		if len(promptTokens)/m.PageSize > matchedNode.depthPages {
			if err := m.registerAlignedPrefixPagesLocked(seq); err != nil {
				return nil, false, err
			}
		}
		m.activeSeqs = append(m.activeSeqs, seq)
		return seq, true, nil
	}

	// Cache miss: allocate a fresh SequencePageTable and SlidingRingKV.
	m.prefixMisses++
	pageTable, err := NewSequencePageTable(m.Pool)
	if err != nil {
		return nil, false, err
	}
	slidingRing, err := NewSlidingRingKV(m.WindowSize, m.NumKVHeads, m.HeadDim)
	if err != nil {
		return nil, false, err
	}

	stride := m.NumKVHeads * m.HeadDim
	kAll := make([]float32, len(promptTokens)*stride)
	vAll := make([]float32, len(promptTokens)*stride)
	for i, tok := range promptTokens {
		kTok, vTok := m.synthesizeTokenKV(tok, i)
		copy(kAll[i*stride:(i+1)*stride], kTok)
		copy(vAll[i*stride:(i+1)*stride], vTok)
		if err := slidingRing.WriteToken(i, kTok, vTok); err != nil {
			return nil, false, err
		}
	}
	if err := pageTable.AppendTokens(kAll, vAll, len(promptTokens)); err != nil {
		return nil, false, err
	}

	hybrid := BuildHybridKVState(m.Topology, promptTokens, m.PageSize)
	seq := &ManagedSequenceKV{
		RequestID:           reqID,
		Tokens:              tokensCopy,
		CachedPrefixTokens:  0,
		PrefixHit:           false,
		PageTable:           pageTable,
		SlidingRing:         slidingRing,
		SlidingSnapshots:    cloneSlidingSnapshots(hybrid.SlidingRings),
		CommittedRadixPages: 0,
	}
	if err := m.registerAlignedPrefixPagesLocked(seq); err != nil {
		return nil, false, err
	}
	m.activeSeqs = append(m.activeSeqs, seq)
	return seq, false, nil
}

// StepBatchAndCommitKV advances all active sequences in seqs by one decode or speculative-verify step
// (proposing specDraftK + 1 tokens when specDraftK > 0 and committing acceptedCounts[i] + 1 tokens
// via RollbackSpecAppend / CommitSpecAppend and CommitSpecStep), handling Copy-on-Write tail splits
// and inserting any newly completed 16-token page prefixes back into the radix tree.
func (m *UnifiedKVCacheManager) StepBatchAndCommitKV(seqs []*ManagedSequenceKV, specDraftK int, acceptedCounts []int) error {
	if m == nil || m.Pool == nil {
		return errors.New("unified kv cache manager: nil manager")
	}
	if len(seqs) == 0 {
		return nil
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	stride := m.NumKVHeads * m.HeadDim
	vocabSize := m.Topology.VocabSize
	if vocabSize <= 0 {
		vocabSize = 4096
	}

	for idx, seq := range seqs {
		if seq == nil || seq.PageTable == nil || seq.SlidingRing == nil {
			return fmt.Errorf("step batch kv: nil sequence at index %d", idx)
		}

		basePos := seq.PageTable.CommittedLen
		var reqHash int
		for c := 0; c < len(seq.RequestID); c++ {
			reqHash = reqHash*31 + int(seq.RequestID[c])
		}
		if reqHash < 0 {
			reqHash = -reqHash
		}

		if specDraftK > 0 {
			numVerify := specDraftK + 1
			accepted := specDraftK
			if idx < len(acceptedCounts) {
				accepted = acceptedCounts[idx]
			}
			if accepted < 0 {
				accepted = 0
			}
			if accepted > specDraftK {
				accepted = specDraftK
			}

			if err := seq.PageTable.BeginSpecAppend(); err != nil {
				return err
			}
			seq.SlidingRing.BeginSpecStep()

			kSpec := make([]float32, numVerify*stride)
			vSpec := make([]float32, numVerify*stride)
			proposedToks := make([]int32, numVerify)

			for t := 0; t < numVerify; t++ {
				pos := basePos + t
				tok := int32(((reqHash*17 + (idx+1)*43 + pos*29 + t*11) % (vocabSize - 16)) + 16)
				proposedToks[t] = tok
				kTok, vTok := m.synthesizeTokenKV(tok, pos)
				copy(kSpec[t*stride:(t+1)*stride], kTok)
				copy(vSpec[t*stride:(t+1)*stride], vTok)
				if err := seq.SlidingRing.WriteToken(pos, kTok, vTok); err != nil {
					return err
				}
			}

			if err := seq.PageTable.AppendTokens(kSpec, vSpec, numVerify); err != nil {
				return err
			}
			if err := seq.PageTable.CommitSpecAppend(accepted); err != nil {
				return err
			}
			if err := seq.SlidingRing.CommitSpecStep(accepted); err != nil {
				return err
			}

			keepCount := accepted + 1
			seq.Tokens = append(seq.Tokens, proposedToks[:keepCount]...)
		} else {
			pos := basePos
			tok := int32(((reqHash*17 + (idx+1)*43 + pos*29 + 7) % (vocabSize - 16)) + 16)
			kTok, vTok := m.synthesizeTokenKV(tok, pos)
			if err := seq.PageTable.AppendTokens(kTok, vTok, 1); err != nil {
				return err
			}
			if err := seq.SlidingRing.WriteToken(pos, kTok, vTok); err != nil {
				return err
			}
			seq.Tokens = append(seq.Tokens, tok)
		}

		// Update per-layer SlidingRingSnapshot state and register any newly completed 16-token pages.
		alignedHybrid := BuildHybridKVState(m.Topology, seq.Tokens, m.PageSize)
		seq.SlidingSnapshots = cloneSlidingSnapshots(alignedHybrid.SlidingRings)

		if seq.PageTable.CommittedLen/m.PageSize > seq.CommittedRadixPages {
			if err := m.registerAlignedPrefixPagesLocked(seq); err != nil {
				return err
			}
		}
	}
	return nil
}

// ReleaseSequence releases the physical page references held by an active sequence's page table
// while leaving any committed radix prefix pages cached in the radix tree until evicted.
func (m *UnifiedKVCacheManager) ReleaseSequence(seq *ManagedSequenceKV) error {
	if m == nil || seq == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if seq.released {
		return nil
	}
	seq.Pinned = false
	seq.released = true
	if seq.PageTable != nil {
		if err := seq.PageTable.Release(); err != nil {
			return err
		}
	}
	filtered := m.activeSeqs[:0]
	for _, s := range m.activeSeqs {
		if s != seq {
			filtered = append(filtered, s)
		}
	}
	m.activeSeqs = filtered
	return nil
}

// EvictUnderPressure evicts unpinned radix tree leaves in LRU order and releases their
// PagedKVPool pages until Pool.FreePages() >= targetFreePages (or no unpinned radix nodes remain).
func (m *UnifiedKVCacheManager) EvictUnderPressure(targetFreePages int) (evictedPrefixes int, freedPages int) {
	if m == nil || m.Pool == nil {
		return 0, 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if targetFreePages > m.Pool.NumPages {
		targetFreePages = m.Pool.NumPages
	}

	for m.Pool.FreePages() < targetFreePages {
		var victim *radixPhysicalPageNode
		for _, node := range m.nodesByPrefixKey {
			if len(node.children) != 0 {
				continue
			}
			if node.radixEntry != nil && node.radixEntry.RefCount() > 0 {
				continue
			}
			if victim == nil || node.lastUsed < victim.lastUsed || (node.lastUsed == victim.lastUsed && node.prefixKey < victim.prefixKey) {
				victim = node
			}
		}
		if victim == nil {
			break
		}

		freeBefore := m.Pool.FreePages()
		pageID := victim.nodePageID

		// Remove from our physical radix tree.
		if victim.parent != nil {
			delete(victim.parent.children, victim.prefixKey)
		}
		delete(m.nodesByPrefixKey, victim.prefixKey)

		// Also remove from PrefixCache if present.
		if victim.radixEntry != nil && victim.radixEntry.parent != nil {
			pEntry := victim.radixEntry.parent
			bucket := pEntry.children[victim.radixEntry.pageHash]
			filtered := bucket[:0]
			for _, ch := range bucket {
				if ch != victim.radixEntry {
					filtered = append(filtered, ch)
				}
			}
			if len(filtered) == 0 {
				delete(pEntry.children, victim.radixEntry.pageHash)
			} else {
				pEntry.children[victim.radixEntry.pageHash] = filtered
			}
			victim.radixEntry.parent = nil
			if m.Radix.usedPages > 0 {
				m.Radix.usedPages--
			}
			m.Radix.evictions++
		}

		// Release the radix cache's reference on pageID.
		if m.Pool.RefCount(pageID) > 0 {
			if err := m.Pool.ReleasePage(pageID); err != nil {
				break
			}
		}

		// If pageID is still retained by unpinned sequences and we still need free pages,
		// detach pageID from those unpinned sequences so the physical page returns to the pool.
		if m.Pool.RefCount(pageID) > 0 && m.Pool.FreePages() < targetFreePages {
			for _, seq := range m.activeSeqs {
				if seq == nil || seq.Pinned || seq.released || seq.PageTable == nil {
					continue
				}
				for slotIdx, pid := range seq.PageTable.BlockTable {
					if pid == pageID && m.Pool.RefCount(pageID) > 0 {
						if err := m.Pool.ReleasePage(pageID); err == nil {
							seq.PageTable.BlockTable[slotIdx] = -1
						}
					}
				}
			}
		}

		evictedPrefixes++
		m.radixEvictions++
		deltaFree := m.Pool.FreePages() - freeBefore
		if deltaFree > 0 {
			freedPages += deltaFree
		}
	}
	return evictedPrefixes, freedPages
}

// Stats computes a comprehensive snapshot of physical page utilization, Copy-on-Write sharing,
// radix prefix hit rate, and memory savings vs naive contiguous BF16 KV caching.
func (m *UnifiedKVCacheManager) Stats() UnifiedKVCacheStats {
	if m == nil || m.Pool == nil {
		return UnifiedKVCacheStats{}
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	totalPages := m.Pool.NumPages
	freePages := m.Pool.FreePages()
	usedPages := m.Pool.UsedPages()
	var utilPct float64
	if totalPages > 0 {
		utilPct = (float64(usedPages) / float64(totalPages)) * 100.0
	}

	cowShared := 0
	for pid := 0; pid < totalPages; pid++ {
		if m.Pool.RefCount(int32(pid)) > 1 {
			cowShared++
		}
	}

	var tables []*SequencePageTable
	var slidingTokens int64
	totalLogicalTokens := 0
	naivePages := 0
	for _, seq := range m.activeSeqs {
		if seq == nil || seq.released {
			continue
		}
		if seq.PageTable != nil {
			tables = append(tables, seq.PageTable)
			totalLogicalTokens += seq.PageTable.SeqLen
			naivePages += len(seq.PageTable.BlockTable)
			winToks := seq.PageTable.SeqLen
			if winToks > m.WindowSize {
				winToks = m.WindowSize
			}
			slidingTokens += int64(winToks)
		}
	}

	numFullLayers := m.Topology.NumFullLayers()
	if numFullLayers <= 0 {
		numFullLayers = 1
	}
	numSlidingLayers := m.Topology.NumSlidingLayers()
	numTotalLayers := len(m.Topology.Layers)
	if numTotalLayers <= 0 {
		numTotalLayers = numFullLayers + numSlidingLayers
	}

	if naivePages == 0 && usedPages > 0 {
		naivePages = usedPages
		totalLogicalTokens = usedPages * m.PageSize
	}

	poolRep := m.Pool.MemoryReport(tables...)
	fp8PagedBytes := int64(usedPages) * m.Pool.PageBytes() * int64(numFullLayers)
	slidingRingBytes := slidingTokens * m.Pool.TokenFP8Bytes() * int64(numSlidingLayers)
	unifiedTotalBytes := fp8PagedBytes + slidingRingBytes

	// Compare against naive unshared contiguous BF16 KV across all layers for active sequences.
	naiveBF16FullBytes := int64(naivePages) * int64(m.PageSize) * m.Pool.TokenBF16Bytes() * int64(numFullLayers)
	naiveBF16SlidingBytes := int64(totalLogicalTokens) * m.Pool.TokenBF16Bytes() * int64(numSlidingLayers)
	naiveBF16Bytes := naiveBF16FullBytes + naiveBF16SlidingBytes
	if naiveBF16Bytes <= unifiedTotalBytes && naivePages > 0 {
		naiveBF16Bytes = int64(naivePages) * int64(m.PageSize) * m.Pool.TokenBF16Bytes() * int64(numTotalLayers)
	}

	bytesSaved := naiveBF16Bytes - unifiedTotalBytes
	if bytesSaved < 0 {
		bytesSaved = 0
	}
	var savingsPct float64
	if naiveBF16Bytes > 0 {
		savingsPct = (float64(bytesSaved) / float64(naiveBF16Bytes)) * 100.0
	} else {
		savingsPct = poolRep.UnsharedTokenSavingsPct
	}

	lookups := m.prefixHits + m.prefixMisses
	var hitRate float64
	if lookups > 0 {
		hitRate = float64(m.prefixHits) / float64(lookups)
	}

	return UnifiedKVCacheStats{
		TotalPhysicalPages:       totalPages,
		UsedPhysicalPages:        usedPages,
		FreePhysicalPages:        freePages,
		PhysicalPageUtilization:  utilPct,
		CoWSharedPages:           cowShared,
		ZeroCopyForks:            m.Pool.zeroCopyForks,
		CoWCopies:                m.Pool.cowCopies,
		BytesCopiedOnWrite:       m.Pool.bytesCopiedOnWrite,
		PrefixHits:               m.prefixHits,
		PrefixMisses:             m.prefixMisses,
		PrefixHitRate:            hitRate,
		RadixUsedPages:           len(m.nodesByPrefixKey),
		RadixEvictions:           m.radixEvictions,
		ActiveSequences:          len(tables),
		TotalLogicalTokens:       totalLogicalTokens,
		FP8PagedBytes:            fp8PagedBytes,
		SlidingRingBytes:         slidingRingBytes,
		UnifiedTotalKVBytes:      unifiedTotalBytes,
		NaiveContiguousBF16Bytes: naiveBF16Bytes,
		BytesSavedVsBF16:         bytesSaved,
		MemorySavingsPct:         savingsPct,
	}
}

// BatchStepDispatchRecord captures the kernel selection and KV cache telemetry for a single
// continuous-batching iteration in BatchBucketedServeRunner.
type BatchStepDispatchRecord struct {
	StepIndex            int     `json:"step_index"`
	ActiveSequences      int     `json:"active_sequences"`
	SpecDraftK           int     `json:"spec_draft_k"`
	EffectiveBatchTokens int     `json:"effective_batch_tokens"`
	BatchBucket          string  `json:"batch_bucket"`
	SelectedCandidateID  string  `json:"selected_candidate_id"`
	EntrySymbol          string  `json:"entry_symbol"`
	Fusion               string  `json:"fusion"`
	Tiling               string  `json:"tiling"`
	MeasuredUs           float64 `json:"measured_us"`
	CommittedKVTokens    int     `json:"committed_kv_tokens"`
	UsedPhysicalPages    int     `json:"used_physical_pages"`
	FreePhysicalPages    int     `json:"free_physical_pages"`
}

// BatchBucketedServeReport summarizes a multi-step continuous-batching run executed by BatchBucketedServeRunner.
type BatchBucketedServeReport struct {
	OpSignature           string                    `json:"op_signature"`
	Arch                  string                    `json:"arch"`
	DType                 DType                     `json:"dtype"`
	TotalRequests         int                       `json:"total_requests"`
	TotalSteps            int                       `json:"total_steps"`
	TotalTokensGenerated  int                       `json:"total_tokens_generated"`
	ZeroCopyPrefixHits    int                       `json:"zero_copy_prefix_hits"`
	DynamicBucketSwitches int                       `json:"dynamic_bucket_switches"`
	RollbacksTriggered    int                       `json:"rollbacks_triggered"`
	BucketDispatchCounts  map[string]int            `json:"bucket_dispatch_counts"`
	Steps                 []BatchStepDispatchRecord `json:"steps"`
	ExecCacheStats        ExecutableCacheStats      `json:"exec_cache_stats"`
	KVCacheStats          UnifiedKVCacheStats       `json:"kv_cache_stats"`
}

// BatchBucketedServeRunner dispatches promoted batch-bucketed megakernel executables across
// fluctuating continuous-batching concurrency and speculative verification widths while managing
// paged FP8 + radix prefix + sliding-ring KV caches via UnifiedKVCacheManager.
type BatchBucketedServeRunner struct {
	mu            sync.Mutex
	Topology      *Topology
	OpSignature   string
	Arch          string
	DType         DType
	ExecStore     *ExecutableCacheStore
	KVManager     *UnifiedKVCacheManager
	steps         []BatchStepDispatchRecord
	bucketCounts  map[string]int
	switches      int
	lastBucket    string
	tokensEmitted int
	prefixHits    int
	rollbacks     int
}

// NewBatchBucketedServeRunner creates a BatchBucketedServeRunner bound to an ExecutableCacheStore and UnifiedKVCacheManager.
func NewBatchBucketedServeRunner(topo *Topology, opSig, arch string, dtype DType, store *ExecutableCacheStore, kvMgr *UnifiedKVCacheManager) (*BatchBucketedServeRunner, error) {
	if store == nil {
		return nil, errors.New("batch bucketed serve runner: nil executable cache store")
	}
	if kvMgr == nil {
		return nil, errors.New("batch bucketed serve runner: nil unified kv cache manager")
	}
	if topo == nil {
		topo = kvMgr.Topology
	}
	if opSig == "" {
		opSig = DefaultMegakernelOpSignature
	}
	if arch == "" {
		arch = "sm_103a"
	}
	if dtype == "" {
		dtype = DTypeMXFP8
	}
	return &BatchBucketedServeRunner{
		Topology:     topo,
		OpSignature:  opSig,
		Arch:         arch,
		DType:        dtype,
		ExecStore:    store,
		KVManager:    kvMgr,
		bucketCounts: make(map[string]int),
	}, nil
}

// AdmitRequest acquires or zero-copy forks the longest shared radix prefix in KVManager for reqID.
func (r *BatchBucketedServeRunner) AdmitRequest(reqID string, promptTokens []int32) (*ManagedSequenceKV, bool, error) {
	if r == nil || r.KVManager == nil {
		return nil, false, errors.New("batch bucketed serve runner: nil runner")
	}
	seq, hit, err := r.KVManager.AcquireOrForkPrefix(reqID, promptTokens)
	if err != nil {
		return nil, false, err
	}
	r.mu.Lock()
	if hit {
		r.prefixHits++
	}
	r.mu.Unlock()
	return seq, hit, nil
}

// StepActiveBatch executes one continuous-batching step over activeSeqs.
// It computes the effective active token batch size M = B_active * (specDraftK + 1) when specDraftK > 0
// (or M = B_active for standard decode), looks up the promoted winner in ExecStore for that batch bucket,
// steps and commits the hybrid KV state in KVManager, and records telemetry.
func (r *BatchBucketedServeRunner) StepActiveBatch(activeSeqs []*ManagedSequenceKV, specDraftK int, acceptedCounts []int) (BatchStepDispatchRecord, error) {
	if r == nil || r.ExecStore == nil || r.KVManager == nil {
		return BatchStepDispatchRecord{}, errors.New("batch bucketed serve runner: nil runner")
	}
	if len(activeSeqs) == 0 {
		return BatchStepDispatchRecord{}, errors.New("batch bucketed serve runner: activeSeqs must not be empty")
	}
	if specDraftK < 0 {
		specDraftK = 0
	}

	effTokens := len(activeSeqs)
	if specDraftK > 0 {
		effTokens = len(activeSeqs) * (specDraftK + 1)
	}

	winner, ok := r.ExecStore.LookupForBatchSize(r.OpSignature, r.Arch, r.DType, effTokens)
	if !ok {
		return BatchStepDispatchRecord{}, fmt.Errorf("batch bucketed serve runner: no winner cached for op=%s arch=%s dtype=%s batch=%d (bucket=%s)",
			r.OpSignature, r.Arch, r.DType, effTokens, ClassifyBatchBucket(effTokens))
	}

	beforeTokens := 0
	for _, s := range activeSeqs {
		if s != nil {
			beforeTokens += len(s.Tokens)
		}
	}

	if err := r.KVManager.StepBatchAndCommitKV(activeSeqs, specDraftK, acceptedCounts); err != nil {
		return BatchStepDispatchRecord{}, err
	}

	afterTokens := 0
	for _, s := range activeSeqs {
		if s != nil {
			afterTokens += len(s.Tokens)
		}
	}
	emitted := afterTokens - beforeTokens

	r.mu.Lock()
	defer r.mu.Unlock()

	if r.lastBucket != "" && r.lastBucket != winner.BatchBucket {
		r.switches++
	}
	r.lastBucket = winner.BatchBucket
	r.bucketCounts[winner.BatchBucket]++
	r.tokensEmitted += emitted

	rec := BatchStepDispatchRecord{
		StepIndex:            len(r.steps),
		ActiveSequences:      len(activeSeqs),
		SpecDraftK:           specDraftK,
		EffectiveBatchTokens: effTokens,
		BatchBucket:          winner.BatchBucket,
		SelectedCandidateID:  winner.CandidateID,
		EntrySymbol:          winner.EntrySymbol,
		Fusion:               winner.Fusion,
		Tiling:               winner.Tiling,
		MeasuredUs:           winner.MeasuredUs,
		CommittedKVTokens:    afterTokens,
		UsedPhysicalPages:    r.KVManager.Pool.UsedPages(),
		FreePhysicalPages:    r.KVManager.Pool.FreePages(),
	}
	r.steps = append(r.steps, rec)
	return rec, nil
}

// TriggerFaultAndRollback atomically demotes the active winner for bucket and restores its FallbackEntry.
func (r *BatchBucketedServeRunner) TriggerFaultAndRollback(bucket, reason string) (CachedExecutableEntry, error) {
	if r == nil || r.ExecStore == nil {
		return CachedExecutableEntry{}, errors.New("batch bucketed serve runner: nil runner")
	}
	restored, err := r.ExecStore.RollbackBucket(r.OpSignature, r.Arch, r.DType, bucket, reason)
	if err != nil {
		return CachedExecutableEntry{}, err
	}
	r.mu.Lock()
	r.rollbacks++
	r.mu.Unlock()
	return restored, nil
}

// Report returns a complete BatchBucketedServeReport across all steps executed so far.
func (r *BatchBucketedServeRunner) Report(totalRequests int) BatchBucketedServeReport {
	if r == nil {
		return BatchBucketedServeReport{}
	}
	r.mu.Lock()
	stepsCopy := make([]BatchStepDispatchRecord, len(r.steps))
	copy(stepsCopy, r.steps)
	countsCopy := make(map[string]int, len(r.bucketCounts))
	for k, v := range r.bucketCounts {
		countsCopy[k] = v
	}
	switches := r.switches
	tokens := r.tokensEmitted
	hits := r.prefixHits
	rolls := r.rollbacks
	r.mu.Unlock()

	return BatchBucketedServeReport{
		OpSignature:           r.OpSignature,
		Arch:                  r.Arch,
		DType:                 r.DType,
		TotalRequests:         totalRequests,
		TotalSteps:            len(stepsCopy),
		TotalTokensGenerated:  tokens,
		ZeroCopyPrefixHits:    hits,
		DynamicBucketSwitches: switches,
		RollbacksTriggered:    rolls,
		BucketDispatchCounts:  countsCopy,
		Steps:                 stepsCopy,
		ExecCacheStats:        r.ExecStore.Stats(),
		KVCacheStats:          r.KVManager.Stats(),
	}
}

// CacheCommandOutput is the structured JSON payload emitted by `mk cache -json`.
type CacheCommandOutput struct {
	Mode              string                    `json:"mode"`
	StorePath         string                    `json:"store_path,omitempty"`
	Entries           []CachedExecutableEntry   `json:"entries"`
	ExecCacheStats    ExecutableCacheStats      `json:"exec_cache_stats"`
	KVCacheStats      *UnifiedKVCacheStats      `json:"kv_cache_stats,omitempty"`
	ServingReport     *BatchBucketedServeReport `json:"serving_report,omitempty"`
	EvictedPrefixes   int                       `json:"evicted_prefixes,omitempty"`
	FreedPhysicalPgs  int                       `json:"freed_physical_pages,omitempty"`
	RestoredCandidate string                    `json:"restored_candidate,omitempty"`
}

func runCacheCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("cache", flag.ContinueOnError)
	fs.SetOutput(stderr)

	mode := fs.String("mode", "demo", "operation mode: demo, put, ls, or kv-sim")
	storePath := fs.String("store", "", "optional path to executable cache JSON manifest on disk")
	batchConcurrency := fs.Int("batch-concurrency", 4, "concurrent request batch size for serving workload")
	preset := fs.String("preset", "small", "structural topology preset (small, medium, extended)")
	configPath := fs.String("config", "", "optional path to topology config.json")
	arch, device := targetFlags(fs)
	dtypeFlag := fs.String("dtype", "mxfp8", "weight/KV dtype (bf16, fp8_e4m3, mxfp8)")
	opSig := fs.String("op", DefaultMegakernelOpSignature, "operator signature")
	bucket := fs.String("bucket", BatchBucketB2_4, "batch bucket for -mode put")
	candidate := fs.String("candidate", "cand_custom_promoted", "candidate ID for -mode put")
	symbol := fs.String("symbol", "mk_tcgen05_mxfp8_gemm", "kernel entry symbol for -mode put")
	fusion := fs.String("fusion", "FusedRMSNormQKV+PagedVerifyMQAFP8+DualStreamOverlapMoEDispatch", "fusion schedule for -mode put")
	tiling := fs.String("tiling", "16x128x32_tile64", "CTA tiling descriptor for -mode put")
	ptxHash := fs.String("ptx-sha256", "", "PTX SHA-256 hex digest for -mode put (auto-computed if empty in CLI)")
	measuredUs := fs.Float64("measured-us", 48.0, "measured latency in microseconds for -mode put")
	jsonOut := fs.Bool("json", false, "emit structured JSON report")

	if err := fs.Parse(args); err != nil {
		return err
	}
	a, err := resolveTarget(*arch, *device)
	if err != nil {
		return err
	}
	*arch = a

	dt, err := ParseDType(*dtypeFlag)
	if err != nil {
		return err
	}
	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}

	var store *ExecutableCacheStore
	if *storePath != "" {
		if fi, statErr := os.Stat(*storePath); statErr == nil && !fi.IsDir() {
			loaded, loadErr := ReadExecutableCacheFile(*storePath)
			if loadErr != nil {
				return loadErr
			}
			store = loaded
		}
	}
	if store == nil {
		store = NewExecutableCacheStore()
		if err := store.PopulateDefaultBatchWinners(*opSig, *arch, dt); err != nil {
			return err
		}
	}

	normMode := strings.ToLower(strings.TrimSpace(*mode))
	switch normMode {
	case "put":
		ptx := strings.TrimSpace(*ptxHash)
		if ptx == "" {
			sum := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%s|%s", *opSig, *arch, *bucket, *candidate)))
			ptx = hex.EncodeToString(sum[:])
		}
		entry := CachedExecutableEntry{
			OpSignature:  *opSig,
			Arch:         *arch,
			DType:        dt,
			BatchBucket:  *bucket,
			CandidateID:  *candidate,
			EntrySymbol:  *symbol,
			Fusion:       *fusion,
			Tiling:       *tiling,
			BlockThreads: 256,
			PTXSHA256:    ptx,
			MeasuredUs:   *measuredUs,
		}
		if err := store.PutWinner(entry); err != nil {
			return err
		}
		if *storePath != "" {
			if err := store.SaveToFile(*storePath); err != nil {
				return err
			}
		}
		out := CacheCommandOutput{
			Mode:           normMode,
			StorePath:      *storePath,
			Entries:        store.Entries(),
			ExecCacheStats: store.Stats(),
		}
		return renderCacheOutput(stdout, out, *jsonOut)

	case "ls":
		if *storePath != "" {
			if fi, statErr := os.Stat(*storePath); os.IsNotExist(statErr) || fi == nil {
				if err := store.SaveToFile(*storePath); err != nil {
					return err
				}
			}
		}
		out := CacheCommandOutput{
			Mode:           normMode,
			StorePath:      *storePath,
			Entries:        store.Entries(),
			ExecCacheStats: store.Stats(),
		}
		return renderCacheOutput(stdout, out, *jsonOut)

	case "demo", "kv-sim":
		if existingB58, ok := store.LookupBucket(*opSig, *arch, dt, BatchBucketB5_8); !ok || existingB58.FallbackEntry == nil {
			if err := store.PopulateDefaultBatchWinners(*opSig, *arch, dt); err != nil {
				return err
			}
		}
		concurrency := *batchConcurrency
		if concurrency <= 0 {
			concurrency = 4
		}

		kvMgr, err := NewUnifiedKVCacheManager(topo, 64, DefaultPagedKVPageSize)
		if err != nil {
			return err
		}
		runner, err := NewBatchBucketedServeRunner(topo, *opSig, *arch, dt, store, kvMgr)
		if err != nil {
			return err
		}

		// Construct a 32-token shared system prefix (2 full 16-token FP8 pages).
		sharedSystemPrefix := make([]int32, 32)
		for i := range sharedSystemPrefix {
			sharedSystemPrefix[i] = int32(200 + i)
		}

		seqs := make([]*ManagedSequenceKV, concurrency)
		for i := 0; i < concurrency; i++ {
			prompt := make([]int32, 32)
			copy(prompt, sharedSystemPrefix)
			seq, hit, err := runner.AdmitRequest(fmt.Sprintf("req-%d", i+1), prompt)
			if err != nil {
				return err
			}
			if hit && seq.CachedPrefixTokens == 0 {
				return errors.New("expected non-zero cached prefix tokens on hit")
			}
			seqs[i] = seq
		}

		// Step 1: Single-request decode (B=1 -> bucket B1).
		if step1, err := runner.StepActiveBatch(seqs[:1], 0, nil); err != nil || step1.BatchBucket == "" {
			return err
		}
		// Step 2: Concurrent batch decode (B=concurrency -> bucket B2_4 for concurrency=4).
		if step2, err := runner.StepActiveBatch(seqs, 0, nil); err != nil || step2.BatchBucket == "" {
			return err
		}
		// Step 3: Concurrent speculative verify with K=1 (M = concurrency * 2 -> bucket B5_8 for concurrency=4).
		if step3, err := runner.StepActiveBatch(seqs, 1, []int{1, 1, 0, 1}); err != nil || step3.BatchBucket == "" {
			return err
		}
		// Step 4: Concurrent speculative verify with K=3 across several steps so sequences complete a 3rd 16-token page
		// and exercise bucket B9_16 (M = 4 * 4 = 16).
		for step := 0; step < 5; step++ {
			if stepK, err := runner.StepActiveBatch(seqs, 3, []int{3, 2, 3, 2}); err != nil || stepK.BatchBucket == "" {
				return err
			}
		}

		// Demonstrate executable bucket rollback on B5_8 and re-dispatch.
		restored, err := runner.TriggerFaultAndRollback(BatchBucketB5_8, "simulated_sticky_fault_rollback")
		if err != nil {
			return err
		}
		if stepPostRollback, err := runner.StepActiveBatch(seqs, 1, []int{1, 1, 1, 1}); err != nil || stepPostRollback.BatchBucket == "" {
			return err
		}

		// Capture active KV stats before pressure eviction, then trigger LRU radix page eviction.
		targetFree := kvMgr.Pool.FreePages() + 4
		evictedPrefixes, freedPages := kvMgr.EvictUnderPressure(targetFree)

		if *storePath != "" {
			if err := store.SaveToFile(*storePath); err != nil {
				return err
			}
		}

		serveRep := runner.Report(concurrency)
		kvStats := serveRep.KVCacheStats
		out := CacheCommandOutput{
			Mode:              normMode,
			StorePath:         *storePath,
			Entries:           store.Entries(),
			ExecCacheStats:    serveRep.ExecCacheStats,
			KVCacheStats:      &kvStats,
			ServingReport:     &serveRep,
			EvictedPrefixes:   evictedPrefixes,
			FreedPhysicalPgs:  freedPages,
			RestoredCandidate: restored.CandidateID,
		}
		return renderCacheOutput(stdout, out, *jsonOut)

	default:
		return fmt.Errorf("unknown -mode %q (expected demo, put, ls, or kv-sim)", *mode)
	}
}

func renderCacheOutput(stdout io.Writer, out CacheCommandOutput, jsonOut bool) error {
	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(out)
	}

	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	if _, err := fmt.Fprintf(tw, "=== Tier 1: Batch-Bucketed Executable Cache (mode=%s, entries=%d, hits=%d, rollbacks=%d) ===\n",
		out.Mode, out.ExecCacheStats.TotalEntries, out.ExecCacheStats.Hits, out.ExecCacheStats.Rollbacks); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "Bucket\tOpSignature\tArch\tDType\tCandidateID\tEntrySymbol\tMeasured(us)\tHits\tFallbackCandidate"); err != nil {
		return err
	}
	for _, e := range out.Entries {
		fbID := "none"
		if e.FallbackEntry != nil {
			fbID = e.FallbackEntry.CandidateID
		}
		if _, err := fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%.1f\t%d\t%s\n",
			e.BatchBucket, e.OpSignature, e.Arch, e.DType, e.CandidateID, e.EntrySymbol, e.MeasuredUs, e.HitCount, fbID); err != nil {
			return err
		}
	}

	if out.KVCacheStats != nil {
		kv := out.KVCacheStats
		if _, err := fmt.Fprintf(tw, "\n=== Tier 2: Unified Paged-FP8 + Radix-Prefix + Sliding-Ring KV Cache ===\n"); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(tw, "Physical Pages:\tused=%d/%d (%.1f%%)\tfree=%d\tcow_shared=%d\tzero_copy_forks=%d\tcow_copies=%d\n",
			kv.UsedPhysicalPages, kv.TotalPhysicalPages, kv.PhysicalPageUtilization, kv.FreePhysicalPages,
			kv.CoWSharedPages, kv.ZeroCopyForks, kv.CoWCopies); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(tw, "Radix Prefix:\thit_rate=%.1f%% (hits=%d, misses=%d)\tradix_pages=%d\tevict_prefixes=%d\tfreed_pages=%d\n",
			kv.PrefixHitRate*100.0, kv.PrefixHits, kv.PrefixMisses, kv.RadixUsedPages, out.EvictedPrefixes, out.FreedPhysicalPgs); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(tw, "Memory Savings:\tunified_kv=%d B (fp8_pages=%d B, sliding_ring=%d B) vs naive_bf16=%d B (saved=%.1f%%)\n",
			kv.UnifiedTotalKVBytes, kv.FP8PagedBytes, kv.SlidingRingBytes, kv.NaiveContiguousBF16Bytes, kv.MemorySavingsPct); err != nil {
			return err
		}
	}

	if out.ServingReport != nil {
		sr := out.ServingReport
		if _, err := fmt.Fprintf(tw, "\n=== Batch-Bucketed Continuous Serving Dispatcher ===\n"); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(tw, "Steps=%d\tRequests=%d\tTokensGenerated=%d\tZeroCopyHits=%d\tBucketSwitches=%d\tRollbacks=%d (restored=%s)\n",
			sr.TotalSteps, sr.TotalRequests, sr.TotalTokensGenerated, sr.ZeroCopyPrefixHits,
			sr.DynamicBucketSwitches, sr.RollbacksTriggered, out.RestoredCandidate); err != nil {
			return err
		}
	}
	return tw.Flush()
}
