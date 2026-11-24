//go:build !darwin && !linux

package chdbengine

import (
	"errors"
	"os"
	"strings"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
	"github.com/tmc/lib/nvidia/x/obs/tracedb/localengine"
)

const (
	EnvChDBLib    = "TRACEDB_CHDB_LIB"
	EnvChDBSHA256 = "TRACEDB_CHDB_SHA256"
	EnvCUDAActive = "TRACEDB_CUDA_ACTIVE"
)

var (
	ErrCUDAProcessIsolation = errors.New("chdbengine: refusing to load libchdb in a CUDA-active process (analysis process only)")
	ErrUnsupportedPlatform  = errors.New("chdbengine: purego libchdb is only supported on darwin and linux")
)

var cudaProcessActive atomic.Bool

func SetCUDAProcessActive(active bool) { cudaProcessActive.Store(active) }

func IsCUDAProcessActive() bool {
	if cudaProcessActive.Load() {
		return true
	}
	v := strings.TrimSpace(strings.ToLower(os.Getenv(EnvCUDAActive)))
	return v == "1" || v == "true" || v == "yes"
}

type Config struct {
	LibraryPath    string
	ExpectedSHA256 string
	Version        string
	DataDir        string
	Database       string
	Limits         tracedb.QueryLimits
}

type BestEngineConfig struct {
	SessionDir     string
	Database       string
	LibraryPath    string
	ExpectedSHA256 string
	Limits         tracedb.QueryLimits
}

func OpenBestEngine(cfg BestEngineConfig) (tracedb.Engine, error) {
	if strings.TrimSpace(cfg.Database) == "" {
		cfg.Database = tracedb.DefaultDatabase
	}
	return localengine.Open(cfg.SessionDir, cfg.Database)
}
