package artifact_test

import (
	"archive/tar"
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/artifact"
)

func TestManifestPinnedCrossLanguageVector(t *testing.T) {
	// Cross-checked against ModelExpress
	// modelexpress_common/src/artifact_manifest.rs:517-558
	// (pinned_artifact_manifest_id_cross_checked_with_python).
	m := &artifact.Manifest{
		Version:   artifact.ManifestVersion,
		Kind:      artifact.KindTorchCompileCache,
		ChunkSize: 8,
		Files: []artifact.FileEntry{
			{
				FileIndex: 0,
				Path:      "/cache/sub.txt",
				Size:      4,
				CRC32C:    "text-file-checksum",
			},
			{
				FileIndex: 1,
				Path:      "/cache/sub/inner.bin",
				Size:      5,
				CRC32C:    "inner-file-checksum",
			},
		},
		Chunks: []artifact.ChunkEntry{
			{
				ChunkIndex: 0,
				FileIndex:  0,
				FileOffset: 0,
				Length:     4,
				CRC32C:     "text-chunk-checksum",
			},
			{
				ChunkIndex: 1,
				FileIndex:  1,
				FileOffset: 0,
				Length:     5,
				CRC32C:     "inner-chunk-checksum",
			},
		},
	}

	got, err := m.Seal()
	if err != nil {
		t.Fatalf("Seal: %v", err)
	}
	const want = "a0f08392f2abc45f78bd59f0fe2c601750c2b270dc5cc37c2166d86a65398466"
	if got != want {
		t.Fatalf("pinned artifact_id mismatch: got %s, want %s", got, want)
	}
}

func TestBuildManifestDeterminismAndChunking(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "nested"), 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "nested", "b.bin"), []byte("abcdef"), 0o644); err != nil {
		t.Fatalf("write b.bin: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "a.txt"), []byte("xyz"), 0o644); err != nil {
		t.Fatalf("write a.txt: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "empty"), nil, 0o644); err != nil {
		t.Fatalf("write empty: %v", err)
	}
	if runtime.GOOS != "windows" {
		if err := os.Symlink(filepath.Join(dir, "a.txt"), filepath.Join(dir, "link.txt")); err != nil {
			t.Fatalf("Symlink: %v", err)
		}
	}

	m1, id1, err := artifact.BuildManifest(dir, artifact.KindTorchCompileCache, 4)
	if err != nil {
		t.Fatalf("BuildManifest #1: %v", err)
	}
	m2, id2, err := artifact.BuildManifest(dir, artifact.KindTorchCompileCache, 4)
	if err != nil {
		t.Fatalf("BuildManifest #2: %v", err)
	}
	if id1 != id2 || len(id1) != 64 {
		t.Fatalf("unstable or malformed artifact_id: id1=%q id2=%q", id1, id2)
	}

	// Symlink must be skipped; files sorted lexicographically: a.txt, empty, nested/b.bin.
	wantPaths := []string{"a.txt", "empty", "nested/b.bin"}
	if len(m1.Files) != len(wantPaths) {
		t.Fatalf("file count: got %d (%+v), want %d", len(m1.Files), m1.Files, len(wantPaths))
	}
	for i, wp := range wantPaths {
		if m1.Files[i].Path != wp {
			t.Errorf("file[%d].Path = %q, want %q", i, m1.Files[i].Path, wp)
		}
		if m1.Files[i].FileIndex != uint32(i) {
			t.Errorf("file[%d].FileIndex = %d, want %d", i, m1.Files[i].FileIndex, i)
		}
	}
	if m1.Files[1].CRC32C != "00000000" {
		t.Errorf("empty file checksum = %q, want 00000000", m1.Files[1].CRC32C)
	}

	// Exact Castagnoli CRC32C vectors from artifact_manifest.rs:379-381.
	wantChunks := []artifact.ChunkEntry{
		{ChunkIndex: 0, FileIndex: 0, FileOffset: 0, Length: 3, CRC32C: "25236885"},
		{ChunkIndex: 1, FileIndex: 2, FileOffset: 0, Length: 4, CRC32C: "92c80a31"},
		{ChunkIndex: 2, FileIndex: 2, FileOffset: 4, Length: 2, CRC32C: "6bb2dff5"},
	}
	if len(m1.Chunks) != len(wantChunks) {
		t.Fatalf("chunk count: got %d, want %d", len(m1.Chunks), len(wantChunks))
	}
	for i, wc := range wantChunks {
		if m1.Chunks[i] != wc {
			t.Errorf("chunk[%d] = %+v, want %+v", i, m1.Chunks[i], wc)
		}
	}

	total, err := m2.TotalSize()
	if err != nil {
		t.Fatalf("TotalSize: %v", err)
	}
	if total != 9 {
		t.Errorf("TotalSize = %d, want 9", total)
	}

	// Pagination completeness check.
	page1, next, err := m1.ChunkPage(0, 2)
	if err != nil || len(page1) != 2 || next != 2 {
		t.Fatalf("ChunkPage(0,2) = (%d, %d, %v), want (2, 2, nil)", len(page1), next, err)
	}
	page2, next, err := m1.ChunkPage(next, 2)
	if err != nil || len(page2) != 1 || next != 0 {
		t.Fatalf("ChunkPage(2,2) = (%d, %d, %v), want (1, 0, nil)", len(page2), next, err)
	}

	// VerifyChunk positive and negative checks.
	if err := artifact.VerifyChunk([]byte("xyz"), m1.Chunks[0]); err != nil {
		t.Errorf("VerifyChunk valid: %v", err)
	}
	if err := artifact.VerifyChunk([]byte("xyZ"), m1.Chunks[0]); !errors.Is(err, artifact.ErrChecksumMismatch) {
		t.Errorf("VerifyChunk corrupt: got %v, want ErrChecksumMismatch", err)
	}

	// Prefix collision ordering: sub.txt before sub/inner.bin.
	prefixDir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(prefixDir, "sub"), 0o755); err != nil {
		t.Fatalf("MkdirAll sub: %v", err)
	}
	if err := os.WriteFile(filepath.Join(prefixDir, "sub", "inner.bin"), []byte("inner"), 0o644); err != nil {
		t.Fatalf("write inner.bin: %v", err)
	}
	if err := os.WriteFile(filepath.Join(prefixDir, "sub.txt"), []byte("text"), 0o644); err != nil {
		t.Fatalf("write sub.txt: %v", err)
	}
	pm, _, err := artifact.BuildManifest(prefixDir, artifact.KindTritonCache, 8)
	if err != nil {
		t.Fatalf("BuildManifest prefixDir: %v", err)
	}
	if len(pm.Files) != 2 || pm.Files[0].Path != "sub.txt" || pm.Files[1].Path != "sub/inner.bin" {
		t.Fatalf("prefix-collision sort order wrong: %+v", pm.Files)
	}

	// Invalid chunk sizes rejected.
	if _, _, err := artifact.BuildManifest(dir, artifact.KindCUDAGraph, 0); err == nil {
		t.Errorf("expected error for chunkSize=0")
	}
	if _, _, err := artifact.BuildManifest(dir, artifact.KindCUDAGraph, artifact.MaxChunkSize+1); err == nil {
		t.Errorf("expected error for chunkSize > MaxChunkSize")
	}
}

func TestPackRootsAndExtractTarRoundTrip(t *testing.T) {
	base := t.TempDir()
	primarySrc := filepath.Join(base, "primary")
	secondarySrc := filepath.Join(base, "triton")
	optionalMissing := filepath.Join(base, "optional-missing")
	bundleDir := filepath.Join(base, "bundle")

	if err := os.MkdirAll(filepath.Join(primarySrc, "sub"), 0o755); err != nil {
		t.Fatalf("MkdirAll primary: %v", err)
	}
	if err := os.WriteFile(filepath.Join(primarySrc, "sub", "graph.bin"), []byte("cuda-graph-bytes"), 0o644); err != nil {
		t.Fatalf("write graph.bin: %v", err)
	}
	if err := os.MkdirAll(secondarySrc, 0o755); err != nil {
		t.Fatalf("MkdirAll secondary: %v", err)
	}
	if err := os.WriteFile(filepath.Join(secondarySrc, "kernel.ptx"), []byte(".version 8.0\n"), 0o644); err != nil {
		t.Fatalf("write kernel.ptx: %v", err)
	}

	roots := []artifact.CacheRoot{
		{Name: "primary", SourceRoot: primarySrc},
		{Name: "triton", SourceRoot: secondarySrc},
		{Name: "extra", SourceRoot: optionalMissing, Optional: true},
	}

	// Reject bundleDir inside a SourceRoot.
	if _, _, err := artifact.PackRoots(roots, filepath.Join(primarySrc, "inside"), artifact.KindCUDAGraph, 1024); !errors.Is(err, artifact.ErrUnsafePath) {
		t.Fatalf("PackRoots inside source root: got %v, want ErrUnsafePath", err)
	}

	m, id, err := artifact.PackRoots(roots, bundleDir, artifact.KindCUDAGraph, 1024)
	if err != nil {
		t.Fatalf("PackRoots: %v", err)
	}
	if len(id) != 64 {
		t.Fatalf("artifact_id len = %d, want 64", len(id))
	}
	if len(m.Files) != 3 {
		t.Fatalf("bundle file count = %d, want 3 (artifact.tar, extra.tar, triton.tar)", len(m.Files))
	}

	// Extract primary tar into fresh target directory and verify contents.
	outPrimary := filepath.Join(base, "out-primary")
	f, err := os.Open(filepath.Join(bundleDir, "artifact.tar"))
	if err != nil {
		t.Fatalf("open artifact.tar: %v", err)
	}
	defer f.Close()
	if err := artifact.ExtractTar(f, outPrimary, 1<<20); err != nil {
		t.Fatalf("ExtractTar primary: %v", err)
	}
	got, err := os.ReadFile(filepath.Join(outPrimary, "sub", "graph.bin"))
	if err != nil {
		t.Fatalf("read extracted graph.bin: %v", err)
	}
	if string(got) != "cuda-graph-bytes" {
		t.Fatalf("extracted body = %q, want %q", string(got), "cuda-graph-bytes")
	}

	// Non-dedicated bundle directory with unexpected file must be rejected.
	if err := os.WriteFile(filepath.Join(bundleDir, "stray.txt"), []byte("x"), 0o644); err != nil {
		t.Fatalf("write stray: %v", err)
	}
	if _, _, err := artifact.PackRoots(roots, bundleDir, artifact.KindCUDAGraph, 1024); err == nil {
		t.Fatalf("expected error for non-dedicated bundle directory")
	}
}

func makeTar(t *testing.T, write func(tw *tar.Writer)) []byte {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	write(tw)
	if err := tw.Close(); err != nil {
		t.Fatalf("tar Close: %v", err)
	}
	return buf.Bytes()
}

func TestExtractTarRejectsAdversarialArchives(t *testing.T) {
	tests := []struct {
		name     string
		maxBytes int64
		wantErr  error
		build    func(tw *tar.Writer)
	}{
		{
			name:    "parent_traversal",
			wantErr: artifact.ErrUnsafePath,
			build: func(tw *tar.Writer) {
				body := []byte("pwned")
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: "../escape.txt", Size: int64(len(body)), Mode: 0o644})
				_, _ = tw.Write(body)
			},
		},
		{
			name:    "absolute_path",
			wantErr: artifact.ErrUnsafePath,
			build: func(tw *tar.Writer) {
				body := []byte("pwned")
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: "/etc/passwd", Size: int64(len(body)), Mode: 0o644})
				_, _ = tw.Write(body)
			},
		},
		{
			name:    "symlink_escape",
			wantErr: artifact.ErrUnsafePath,
			build: func(tw *tar.Writer) {
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeSymlink, Name: "sub/link", Linkname: "../../outside.txt", Mode: 0o777})
			},
		},
		{
			name:    "absolute_symlink",
			wantErr: artifact.ErrUnsafePath,
			build: func(tw *tar.Writer) {
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeSymlink, Name: "link", Linkname: "/etc/passwd", Mode: 0o777})
			},
		},
		{
			name:    "hardlink_escape",
			wantErr: artifact.ErrUnsafePath,
			build: func(tw *tar.Writer) {
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeLink, Name: "hard", Linkname: "../outside.txt", Mode: 0o644})
			},
		},
		{
			name:     "oversized_payload",
			maxBytes: 8,
			wantErr:  artifact.ErrExtractTooLarge,
			build: func(tw *tar.Writer) {
				body := []byte("0123456789abcdef")
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeReg, Name: "big.bin", Size: int64(len(body)), Mode: 0o644})
				_, _ = tw.Write(body)
			},
		},
		{
			name:    "device_entry",
			wantErr: artifact.ErrUnsafePath,
			build: func(tw *tar.Writer) {
				_ = tw.WriteHeader(&tar.Header{Typeflag: tar.TypeFifo, Name: "pipe", Mode: 0o644})
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			raw := makeTar(t, tc.build)
			target := t.TempDir()
			err := artifact.ExtractTar(bytes.NewReader(raw), target, tc.maxBytes)
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("negative control %s failed: got err=%v, want %v", tc.name, err, tc.wantErr)
			}
		})
	}
}

func TestSettleGate(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	engineReady := false

	roots := []artifact.CacheRoot{
		{Name: "primary", SourceRoot: dir},
		{Name: "optional", SourceRoot: filepath.Join(dir, "absent"), Optional: true},
	}
	gate := artifact.NewSettleGate(roots, func() bool { return engineReady }, 5*time.Second, func() time.Time { return now })

	if gate.Ready() {
		t.Fatalf("gate ready before engineReady")
	}

	engineReady = true
	// Still empty directory -> not ready.
	if gate.Ready() {
		t.Fatalf("gate ready with empty root")
	}

	// Write a file -> first observation records signature at t=0.
	filePath := filepath.Join(dir, "cache.bin")
	if err := os.WriteFile(filePath, []byte("aaaa"), 0o644); err != nil {
		t.Fatalf("write cache.bin: %v", err)
	}
	t0 := now
	if err := os.Chtimes(filePath, t0, t0); err != nil {
		t.Fatalf("Chtimes t0: %v", err)
	}
	if gate.Ready() {
		t.Fatalf("gate ready immediately on first signature observation")
	}

	// Advance 4s -> still below 5s settle window.
	now = now.Add(4 * time.Second)
	if gate.Ready() {
		t.Fatalf("gate ready before settle window elapsed (4s < 5s)")
	}

	// Overwrite file in-place with same size but newer mtime -> must reset settle window.
	if err := os.WriteFile(filePath, []byte("bbbb"), 0o644); err != nil {
		t.Fatalf("rewrite cache.bin: %v", err)
	}
	if err := os.Chtimes(filePath, now, now); err != nil {
		t.Fatalf("Chtimes t+4s: %v", err)
	}
	if gate.Ready() {
		t.Fatalf("gate ready after in-place mtime change")
	}

	// Advance 4s after rewrite -> still not settled.
	now = now.Add(4 * time.Second)
	if gate.Ready() {
		t.Fatalf("gate ready 4s after rewrite")
	}

	// Advance 1 more second (total 5s since rewrite) -> settled!
	now = now.Add(1 * time.Second)
	if !gate.Ready() {
		t.Fatalf("gate should be ready 5s after last change")
	}
}

func TestCoordinatorInstallOnceAndPublishLease(t *testing.T) {
	lockDir := t.TempDir()
	coord, err := artifact.NewCoordinator(lockDir)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}

	// Opaque sourceID with characters that would be unsafe as raw filenames.
	sourceID := "mx:src/v1:../a0b1c2d3e4f56789"

	// 1. Concurrent InstallOnce: callback must execute exactly once.
	const workers = 6
	var runs atomic.Int32
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	states := make(chan artifact.InstallState, workers)

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			st, err := coord.InstallOnce(context.Background(), sourceID, func(_ context.Context, prev *artifact.InstallState) (artifact.InstallState, error) {
				runs.Add(1)
				time.Sleep(15 * time.Millisecond)
				return artifact.InstallState{
					Status:     artifact.StatusInstalled,
					ArtifactID: "deadbeef",
					Transport:  "mem",
				}, nil
			})
			if err != nil {
				errs <- err
				return
			}
			states <- st
		}()
	}
	wg.Wait()
	close(errs)
	close(states)

	for err := range errs {
		t.Fatalf("InstallOnce error: %v", err)
	}
	if got := runs.Load(); got != 1 {
		t.Fatalf("InstallOnce callback ran %d times, want 1", got)
	}
	for st := range states {
		if st.Status != artifact.StatusInstalled || st.ArtifactID != "deadbeef" {
			t.Errorf("unexpected InstallState: %+v", st)
		}
	}

	// 2. Miss marker persistence and observation on subsequent call.
	missID := "miss-source-id"
	missErr := errors.New("cache miss")
	_, err = coord.InstallOnce(context.Background(), missID, func(_ context.Context, prev *artifact.InstallState) (artifact.InstallState, error) {
		if prev != nil {
			t.Errorf("expected nil prev on first call, got %+v", prev)
		}
		return artifact.InstallState{Status: artifact.StatusMiss, Transport: "http", OwnerPID: os.Getpid()}, missErr
	})
	if !errors.Is(err, missErr) {
		t.Fatalf("expected missErr, got %v", err)
	}
	var sawMiss bool
	_, err = coord.InstallOnce(context.Background(), missID, func(_ context.Context, prev *artifact.InstallState) (artifact.InstallState, error) {
		if prev != nil && prev.Status == artifact.StatusMiss {
			sawMiss = true
		}
		return artifact.InstallState{Status: artifact.StatusInstalled, ArtifactID: "after-miss"}, nil
	})
	if err != nil {
		t.Fatalf("InstallOnce after miss: %v", err)
	}
	if !sawMiss {
		t.Errorf("second InstallOnce did not observe persisted StatusMiss")
	}

	// 3. Non-blocking publish lease contention and release.
	release, acquired, err := coord.TryPublishLease(sourceID)
	if err != nil || !acquired || release == nil {
		t.Fatalf("first TryPublishLease = (%v, %v, %v), want acquired", release != nil, acquired, err)
	}
	release2, acquired2, err := coord.TryPublishLease(sourceID)
	if err != nil || acquired2 || release2 != nil {
		t.Fatalf("contended TryPublishLease = (%v, %v, %v), want not acquired", release2 != nil, acquired2, err)
	}
	if err := release(); err != nil {
		t.Fatalf("release publish lease: %v", err)
	}
	release3, acquired3, err := coord.TryPublishLease(sourceID)
	if err != nil || !acquired3 || release3 == nil {
		t.Fatalf("re-acquire TryPublishLease = (%v, %v, %v), want acquired", release3 != nil, acquired3, err)
	}
	if err := release3(); err != nil {
		t.Fatalf("release3: %v", err)
	}
}

type memTransport struct {
	chunks map[uint32][]byte
}

func (m *memTransport) FetchChunk(_ context.Context, _ string, chunk artifact.ChunkEntry, w io.Writer) error {
	data, ok := m.chunks[chunk.ChunkIndex]
	if !ok {
		return errors.New("missing chunk")
	}
	_, err := w.Write(data)
	return err
}

func TestChunkLeasePool(t *testing.T) {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	pool, err := artifact.NewChunkLeasePool(2, 30*time.Second, func() time.Time { return now })
	if err != nil {
		t.Fatalf("NewChunkLeasePool: %v", err)
	}

	c0 := artifact.ChunkEntry{ChunkIndex: 0, FileIndex: 0, FileOffset: 0, Length: 3, CRC32C: "25236885"}
	c1 := artifact.ChunkEntry{ChunkIndex: 1, FileIndex: 0, FileOffset: 3, Length: 4, CRC32C: "92c80a31"}

	l0, err := pool.Acquire("art-1", c0)
	if err != nil {
		t.Fatalf("Acquire #1: %v", err)
	}
	l1, err := pool.Acquire("art-1", c1)
	if err != nil {
		t.Fatalf("Acquire #2: %v", err)
	}
	if pool.Active() != 2 {
		t.Fatalf("Active = %d, want 2", pool.Active())
	}

	// Pool exhausted on 3rd acquire.
	if _, err := pool.Acquire("art-1", c0); !errors.Is(err, artifact.ErrPoolExhausted) {
		t.Fatalf("Acquire #3: got %v, want ErrPoolExhausted", err)
	}

	// Release l0 and verify double-release is rejected.
	rel, err := pool.Release(l0.LeaseID)
	if err != nil {
		t.Fatalf("Release l0: %v", err)
	}
	if rel.Slot != l0.Slot {
		t.Errorf("released slot = %d, want %d", rel.Slot, l0.Slot)
	}
	if _, err := pool.Release(l0.LeaseID); !errors.Is(err, artifact.ErrLeaseNotFound) {
		t.Errorf("double-release negative control failed: got %v, want ErrLeaseNotFound", err)
	}

	// Acquire again into freed slot, then advance clock past TTL to verify automatic expiry.
	l2, err := pool.Acquire("art-1", c0)
	if err != nil {
		t.Fatalf("Acquire after release: %v", err)
	}
	now = now.Add(31 * time.Second)
	if pool.Active() != 0 {
		t.Fatalf("Active after TTL expiry = %d, want 0", pool.Active())
	}
	if _, err := pool.Release(l1.LeaseID); !errors.Is(err, artifact.ErrLeaseNotFound) {
		t.Errorf("expired-lease release negative control failed: got %v, want ErrLeaseNotFound", err)
	}
	if _, err := pool.Release(l2.LeaseID); !errors.Is(err, artifact.ErrLeaseNotFound) {
		t.Errorf("expired l2 release: got %v, want ErrLeaseNotFound", err)
	}
	if _, err := pool.Acquire("art-1", c0); err != nil {
		t.Fatalf("Acquire after TTL expiry failed: %v", err)
	}

	// Verify Transport interface composition with VerifyChunk.
	var tr artifact.Transport = &memTransport{chunks: map[uint32][]byte{0: []byte("xyz")}}
	var buf bytes.Buffer
	if err := tr.FetchChunk(context.Background(), "art-1", c0, &buf); err != nil {
		t.Fatalf("FetchChunk: %v", err)
	}
	if err := artifact.VerifyChunk(buf.Bytes(), c0); err != nil {
		t.Fatalf("VerifyChunk: %v", err)
	}
}
