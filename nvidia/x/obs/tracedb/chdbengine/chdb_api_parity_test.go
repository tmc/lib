package chdbengine_test

import (
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
	"github.com/tmc/lib/nvidia/x/obs/tracedb/chdbengine"
)

// TestAPIParityCompile verifies that every exported constant, sentinel error,
// config type, constructor, and Engine method compiles identically across both
// darwin/linux (chdb_purego.go) and unsupported platforms (chdb_unsupported.go).
func TestAPIParityCompile(t *testing.T) {
	_ = chdbengine.EnvChDBLib
	_ = chdbengine.EnvChDBSHA256
	_ = chdbengine.EnvCUDAActive

	_ = chdbengine.ErrCUDAProcessIsolation
	_ = chdbengine.ErrInvalidConfig
	_ = chdbengine.ErrChecksumMismatch
	_ = chdbengine.ErrLibraryNotFound
	_ = chdbengine.ErrSymbolMissing
	_ = chdbengine.ErrEngineClosed
	_ = chdbengine.ErrChDBClassifierRejected

	var _ func(bool) = chdbengine.SetCUDAProcessActive
	var _ func() bool = chdbengine.IsCUDAProcessActive
	var _ func(string, string) (string, error) = chdbengine.VerifyPinnedLibrary
	var _ func(chdbengine.Config) (*chdbengine.Engine, error) = chdbengine.Open
	var _ func(chdbengine.BestEngineConfig) (tracedb.Engine, error) = chdbengine.OpenBestEngine

	var eng *chdbengine.Engine
	var _ tracedb.Engine = eng
	var _ tracedb.NamedEngine = eng
	var _ func() string = eng.EngineName
	var _ func() string = eng.Database
	var _ func() string = eng.ChDBVersion
	var _ func() []string = eng.RestrictedSessionSettings
	var _ func() []string = eng.Databases
	var _ func(string) []tracedb.TableInfo = eng.Tables
	var _ func(context.Context, string) error = eng.Exec
	var _ func(context.Context, string, map[string]tracedb.Param) (*tracedb.Result, error) = eng.Query
	var _ func() error = eng.Close
}
