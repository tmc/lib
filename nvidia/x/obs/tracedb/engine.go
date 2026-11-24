package tracedb

import "context"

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
