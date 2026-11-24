//go:build darwin || linux

package chdbengine_test

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
	"github.com/tmc/lib/nvidia/x/obs/tracedb/chdbengine"
)

func TestVerifyPinnedLibraryAndCUDAIsolationGuard(t *testing.T) {
	chdbengine.SetCUDAProcessActive(false)
	t.Cleanup(func() { chdbengine.SetCUDAProcessActive(false) })

	dir := t.TempDir()
	libPath := filepath.Join(dir, "libchdb.so")
	payload := []byte("fake-libchdb-binary-payload-for-sha256-verification")
	if err := os.WriteFile(libPath, payload, 0o644); err != nil {
		t.Fatalf("write fake lib: %v", err)
	}
	sum := sha256.Sum256(payload)
	goodSHA := hex.EncodeToString(sum[:])
	badSHA := "0000000000000000000000000000000000000000000000000000000000000000"

	// Valid pinned checksum passes VerifyPinnedLibrary.
	gotSHA, err := chdbengine.VerifyPinnedLibrary(libPath, goodSHA)
	if err != nil {
		t.Fatalf("VerifyPinnedLibrary(good): %v", err)
	}
	if gotSHA != goodSHA {
		t.Fatalf("got sha %s, want %s", gotSHA, goodSHA)
	}

	// Mismatched checksum is rejected with ErrChecksumMismatch.
	if _, err := chdbengine.VerifyPinnedLibrary(libPath, badSHA); !errors.Is(err, chdbengine.ErrChecksumMismatch) {
		t.Fatalf("VerifyPinnedLibrary(bad) = %v, want ErrChecksumMismatch", err)
	}

	// Remote URLs are rejected with ErrInvalidConfig.
	for _, remote := range []string{"https://example.com/libchdb.so", "http://127.0.0.1/libchdb.so", "ftp://example.com/libchdb.so"} {
		if _, err := chdbengine.VerifyPinnedLibrary(remote, goodSHA); !errors.Is(err, chdbengine.ErrInvalidConfig) {
			t.Fatalf("VerifyPinnedLibrary(%q) = %v, want ErrInvalidConfig", remote, err)
		}
	}

	// Missing file returns ErrLibraryNotFound.
	if _, err := chdbengine.VerifyPinnedLibrary(filepath.Join(dir, "missing.so"), goodSHA); !errors.Is(err, chdbengine.ErrLibraryNotFound) {
		t.Fatalf("VerifyPinnedLibrary(missing) = %v, want ErrLibraryNotFound", err)
	}

	// Non-regular directory path returns ErrInvalidConfig.
	if _, err := chdbengine.VerifyPinnedLibrary(dir, goodSHA); !errors.Is(err, chdbengine.ErrInvalidConfig) {
		t.Fatalf("VerifyPinnedLibrary(dir) = %v, want ErrInvalidConfig", err)
	}

	// Hard CUDA process isolation guard via SetCUDAProcessActive(true).
	chdbengine.SetCUDAProcessActive(true)
	if _, err := chdbengine.Open(chdbengine.Config{
		LibraryPath:    libPath,
		ExpectedSHA256: goodSHA,
	}); !errors.Is(err, chdbengine.ErrCUDAProcessIsolation) {
		t.Fatalf("Open under SetCUDAProcessActive(true) = %v, want ErrCUDAProcessIsolation", err)
	}
	chdbengine.SetCUDAProcessActive(false)

	// Hard CUDA process isolation guard via env TRACEDB_CUDA_ACTIVE=1.
	t.Setenv(chdbengine.EnvCUDAActive, "1")
	if !chdbengine.IsCUDAProcessActive() {
		t.Fatalf("expected IsCUDAProcessActive()=true when %s=1", chdbengine.EnvCUDAActive)
	}
	if _, err := chdbengine.Open(chdbengine.Config{
		LibraryPath:    libPath,
		ExpectedSHA256: goodSHA,
	}); !errors.Is(err, chdbengine.ErrCUDAProcessIsolation) {
		t.Fatalf("Open under %s=1 = %v, want ErrCUDAProcessIsolation", chdbengine.EnvCUDAActive, err)
	}

	// OpenBestEngine under CUDA isolation falls back cleanly to local_fallback.
	eng, err := chdbengine.OpenBestEngine(chdbengine.BestEngineConfig{
		SessionDir:     t.TempDir(),
		LibraryPath:    libPath,
		ExpectedSHA256: goodSHA,
	})
	if err != nil {
		t.Fatalf("OpenBestEngine under CUDA isolation: %v", err)
	}
	defer eng.Close()
	if got := tracedb.EngineName(eng); got != tracedb.EngineLocalFallback {
		t.Fatalf("EngineName under CUDA isolation = %q, want %q", got, tracedb.EngineLocalFallback)
	}
}

func TestOpenBestEngineFallbackAndFailClosed(t *testing.T) {
	chdbengine.SetCUDAProcessActive(false)
	t.Cleanup(func() { chdbengine.SetCUDAProcessActive(false) })
	t.Setenv(chdbengine.EnvCUDAActive, "")
	t.Setenv(chdbengine.EnvChDBLib, "")
	t.Setenv(chdbengine.EnvChDBSHA256, "")

	// Unconfigured falls back cleanly to local_fallback.
	eng, err := chdbengine.OpenBestEngine(chdbengine.BestEngineConfig{
		SessionDir: t.TempDir(),
	})
	if err != nil {
		t.Fatalf("OpenBestEngine unconfigured: %v", err)
	}
	defer eng.Close()
	if got := tracedb.EngineName(eng); got != tracedb.EngineLocalFallback {
		t.Fatalf("EngineName unconfigured = %q, want %q", got, tracedb.EngineLocalFallback)
	}

	// Configured with mismatched SHA-256 fails closed (never falls back).
	dir := t.TempDir()
	libPath := filepath.Join(dir, "libchdb.so")
	if err := os.WriteFile(libPath, []byte("not-matching"), 0o644); err != nil {
		t.Fatalf("write fake lib: %v", err)
	}
	badSHA := "0000000000000000000000000000000000000000000000000000000000000000"
	if _, err := chdbengine.OpenBestEngine(chdbengine.BestEngineConfig{
		SessionDir:     t.TempDir(),
		LibraryPath:    libPath,
		ExpectedSHA256: badSHA,
	}); !errors.Is(err, chdbengine.ErrChecksumMismatch) {
		t.Fatalf("OpenBestEngine bad SHA = %v, want ErrChecksumMismatch", err)
	}
}
