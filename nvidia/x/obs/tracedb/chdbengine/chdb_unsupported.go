//go:build !darwin && !linux

package chdbengine

import (
	"context"
	"errors"
	"os"
	"strings"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
	"github.com/tmc/lib/nvidia/x/obs/tracedb/localengine"
)

const (
	// EnvChDBLib configures the local file path to a pinned libchdb shared library.
	EnvChDBLib = "TRACEDB_CHDB_LIB"

	// EnvChDBSHA256 configures the required 64-char hex SHA-256 digest of EnvChDBLib.
	EnvChDBSHA256 = "TRACEDB_CHDB_SHA256"

	// EnvCUDAActive forces CUDA process isolation, preventing libchdb from ever
	// being dlopen'd inside a GPU/CUDA worker process.
	EnvCUDAActive = "TRACEDB_CUDA_ACTIVE"
)

var (
	// ErrCUDAProcessIsolation is returned when attempting to open or query
	// libchdb in a process where CUDA is active.
	ErrCUDAProcessIsolation = errors.New("chdbengine: refusing to load libchdb in a CUDA-active process (analysis process only)")

	// ErrInvalidConfig indicates a missing library path, missing SHA-256 pin, invalid database identifier, or forbidden remote URL.
	ErrInvalidConfig = errors.New("chdbengine: invalid pinned libchdb config")

	// ErrChecksumMismatch is returned when the on-disk libchdb SHA-256 does not match ExpectedSHA256.
	ErrChecksumMismatch = errors.New("chdbengine: libchdb SHA-256 mismatch against pinned digest")

	// ErrLibraryNotFound is returned when the pinned libchdb shared library does not exist.
	ErrLibraryNotFound = errors.New("chdbengine: pinned libchdb shared library not found")

	// ErrSymbolMissing is returned when the loaded library does not expose the expected chDB C ABI.
	ErrSymbolMissing = errors.New("chdbengine: libchdb symbol not found")

	// ErrEngineClosed is returned when querying or executing against a closed chDB engine.
	ErrEngineClosed = errors.New("chdbengine: engine is closed")

	// ErrChDBClassifierRejected is returned when ClickHouse's own C++ parser
	// classifies a query as non-read-only or multi-statement.
	ErrChDBClassifierRejected = errors.New("chdbengine: chDB parser rejected non-read-only or multi-statement query")

	// ErrUnsupportedPlatform is returned on platforms where purego libchdb is unsupported.
	ErrUnsupportedPlatform = errors.New("chdbengine: purego libchdb is only supported on darwin and linux")
)

var cudaProcessActive atomic.Bool

// SetCUDAProcessActive marks whether the current OS process uses CUDA.
func SetCUDAProcessActive(active bool) { cudaProcessActive.Store(active) }

// IsCUDAProcessActive reports whether CUDA isolation forbids loading libchdb in this process.
func IsCUDAProcessActive() bool {
	if cudaProcessActive.Load() {
		return true
	}
	v := strings.TrimSpace(strings.ToLower(os.Getenv(EnvCUDAActive)))
	return v == "1" || v == "true" || v == "yes"
}

// Config configures the pinned purego libchdb engine.
type Config struct {
	LibraryPath    string
	ExpectedSHA256 string
	Version        string
	DataDir        string
	Database       string
	Limits         tracedb.QueryLimits
}

// BestEngineConfig configures [OpenBestEngine].
type BestEngineConfig struct {
	SessionDir     string
	Database       string
	LibraryPath    string
	ExpectedSHA256 string
	Limits         tracedb.QueryLimits
}

// Engine is a stub [tracedb.Engine] and [tracedb.NamedEngine] for platforms
// where purego libchdb is unsupported, providing full compile-time API parity.
type Engine struct {
	cfg Config
}

var (
	_ tracedb.Engine      = (*Engine)(nil)
	_ tracedb.NamedEngine = (*Engine)(nil)
)

// VerifyPinnedLibrary always returns [ErrUnsupportedPlatform] on unsupported platforms.
func VerifyPinnedLibrary(path, expectedSHA256 string) (string, error) {
	return "", ErrUnsupportedPlatform
}

// Open always returns [ErrUnsupportedPlatform] on unsupported platforms.
func Open(cfg Config) (*Engine, error) {
	if IsCUDAProcessActive() {
		return nil, ErrCUDAProcessIsolation
	}
	return nil, ErrUnsupportedPlatform
}

// OpenBestEngine falls back to [localengine.Open] on platforms where purego
// libchdb is unsupported.
func OpenBestEngine(cfg BestEngineConfig) (tracedb.Engine, error) {
	if strings.TrimSpace(cfg.Database) == "" {
		cfg.Database = tracedb.DefaultDatabase
	}
	return localengine.Open(cfg.SessionDir, cfg.Database)
}

// EngineName returns [tracedb.EngineChDB].
func (e *Engine) EngineName() string { return tracedb.EngineChDB }

// Database returns the configured database name.
func (e *Engine) Database() string { return e.cfg.Database }

// ChDBVersion returns an empty string on unsupported platforms.
func (e *Engine) ChDBVersion() string { return "" }

// RestrictedSessionSettings returns nil on unsupported platforms.
func (e *Engine) RestrictedSessionSettings() []string { return nil }

// Databases returns the configured session database.
func (e *Engine) Databases() []string { return []string{e.cfg.Database} }

// Tables returns catalog table metadata for db.
func (e *Engine) Tables(db string) []tracedb.TableInfo {
	if db != "" && !strings.EqualFold(db, e.cfg.Database) {
		return nil
	}
	return tracedb.TableCatalog(e.cfg.Database)
}

// Exec always returns [ErrUnsupportedPlatform].
func (e *Engine) Exec(ctx context.Context, sql string) error { return ErrUnsupportedPlatform }

// Query always returns [ErrUnsupportedPlatform].
func (e *Engine) Query(ctx context.Context, sql string, params map[string]tracedb.Param) (*tracedb.Result, error) {
	return nil, ErrUnsupportedPlatform
}

// Close is a no-op on unsupported platforms.
func (e *Engine) Close() error { return nil }
