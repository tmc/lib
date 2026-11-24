package tracedb

import (
	"context"
	"errors"
)

const (
	// DefaultDatabase is the default local session database name exposed to agents.
	DefaultDatabase = "session_traces"

	// DefaultRestrictedUser is the dedicated least-privilege ClickHouse user
	// used for all read-only agent queries.
	DefaultRestrictedUser = "tracedb_ro"

	// AgentsRootTable is the ClickHouse MCP discovery table read first by agents.
	AgentsRootTable = "AGENTS.ROOT"

	// EngineChDB is the engine name reported when executing on real libchdb.
	EngineChDB = "chdb"

	// EngineLocalFallback is the engine name reported when executing on the
	// fail-closed pure-Go local fallback engine.
	EngineLocalFallback = "local_fallback"
)

// ErrUnsupportedLocalSQL is returned by the fail-closed local fallback engine
// when a query uses a ClickHouse SQL construct it cannot evaluate with exact
// ClickHouse semantics (zero silent approximation).
var ErrUnsupportedLocalSQL = errors.New("tracedb: SQL construct not supported by local_fallback engine; configure pinned libchdb for full ClickHouse SQL")

// Engine is the minimal SQL execution interface implemented by trace database
// backends such as chDB or a ClickHouse client.
type Engine interface {
	// Exec executes a statement that does not return rows (such as DDL or INSERT).
	Exec(ctx context.Context, sql string) error
	// Query executes a read-only query with optional ClickHouse {name:Type} parameters.
	Query(ctx context.Context, sql string, params map[string]Param) (*Result, error)
	// Close releases resources held by the engine.
	Close() error
}

// NamedEngine is an optional interface implemented by [Engine] backends to
// report their execution backend name (such as [EngineChDB] or
// [EngineLocalFallback]).
type NamedEngine interface {
	EngineName() string
}

// EngineName returns eng's reported backend name if eng implements
// [NamedEngine], or the empty string otherwise.
func EngineName(eng Engine) string {
	if ne, ok := eng.(NamedEngine); ok {
		return ne.EngineName()
	}
	return ""
}

// Param is a typed query parameter bound to a ClickHouse {name:Type} placeholder.
type Param struct {
	Type  string `json:"type"`
	Value any    `json:"value"`
}

// Column describes a single column in a query result or table schema.
type Column struct {
	Name string `json:"name"`
	Type string `json:"type"`
}

// Result holds the tabular output of an [Engine.Query] call.
type Result struct {
	Columns []Column `json:"columns"`
	Rows    [][]any  `json:"rows"`
}

// QueryLimits configures ClickHouse execution limits for read-only users and
// query sessions.
type QueryLimits struct {
	// ReadOnly sets ClickHouse readonly mode (1 forbids SET overrides).
	ReadOnly int
	// MaxExecutionTimeSec caps query wall-clock runtime in seconds.
	MaxExecutionTimeSec int
	// MaxMemoryUsageBytes caps per-query memory usage in bytes.
	MaxMemoryUsageBytes uint64
	// MaxResultRows caps the number of returned rows.
	MaxResultRows uint64
	// MaxResultBytes caps the serialized result size in bytes.
	MaxResultBytes uint64
}

// DefaultQueryLimits returns conservative read-only execution limits suitable
// for interactive trace exploration.
func DefaultQueryLimits() QueryLimits {
	return QueryLimits{
		ReadOnly:            1,
		MaxExecutionTimeSec: 30,
		MaxMemoryUsageBytes: 2 << 30, // 2 GiB
		MaxResultRows:       10000,
		MaxResultBytes:      64 << 20, // 64 MiB
	}
}

// WithDefaults fills any unset or non-positive limit fields with safe defaults.
func (l QueryLimits) WithDefaults() QueryLimits {
	d := DefaultQueryLimits()
	if l.ReadOnly <= 0 {
		l.ReadOnly = d.ReadOnly
	}
	if l.MaxExecutionTimeSec <= 0 {
		l.MaxExecutionTimeSec = d.MaxExecutionTimeSec
	}
	if l.MaxMemoryUsageBytes == 0 {
		l.MaxMemoryUsageBytes = d.MaxMemoryUsageBytes
	}
	if l.MaxResultRows == 0 {
		l.MaxResultRows = d.MaxResultRows
	}
	if l.MaxResultBytes == 0 {
		l.MaxResultBytes = d.MaxResultBytes
	}
	return l
}
