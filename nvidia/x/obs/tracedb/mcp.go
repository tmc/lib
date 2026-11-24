package tracedb

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

const (
	// MaxSafeJSONInt is the largest integer exactly representable as an IEEE 754
	// double-precision float (2^53 - 1). Integers outside [-MaxSafeJSONInt, MaxSafeJSONInt]
	// are encoded as JSON strings in [RunQueryResponse].
	MaxSafeJSONInt = (1 << 53) - 1

	// MinSafeJSONInt is the smallest integer exactly representable as an IEEE 754
	// double-precision float (-(2^53 - 1)).
	MinSafeJSONInt = -MaxSafeJSONInt

	// DefaultPageSize is the default page size for [ListTablesRequest].
	DefaultPageSize = 50
)

// RunQueryRequest is the mcp-clickhouse-compatible request for executing a
// read-only SQL query.
type RunQueryRequest struct {
	Query    string           `json:"query"`
	Database string           `json:"database,omitempty"`
	Params   map[string]Param `json:"params,omitempty"`
}

// RunQueryResponse is the mcp-clickhouse-compatible response for a SQL query.
// Its [RunQueryResponse.MarshalJSON] method encodes any int64/uint64 values
// outside ±(2^53-1) as JSON strings to avoid JavaScript precision loss.
type RunQueryResponse struct {
	Columns  []Column `json:"columns"`
	Rows     [][]any  `json:"rows"`
	RowCount int      `json:"row_count"`
}

// MarshalJSON encodes r as JSON, converting any int, int64, uint, or uint64
// value beyond ±(2^53-1) into a base-10 JSON string.
func (r RunQueryResponse) MarshalJSON() ([]byte, error) {
	type wireResponse struct {
		Columns  []Column `json:"columns"`
		Rows     [][]any  `json:"rows"`
		RowCount int      `json:"row_count"`
	}
	cols := r.Columns
	if cols == nil {
		cols = []Column{}
	}
	rows := make([][]any, len(r.Rows))
	for i, row := range r.Rows {
		sanitized := make([]any, len(row))
		for j, cell := range row {
			sanitized[j] = SanitizeJSONValue(cell)
		}
		rows[i] = sanitized
	}
	return json.Marshal(wireResponse{
		Columns:  cols,
		Rows:     rows,
		RowCount: r.RowCount,
	})
}

// SanitizeJSONValue recursively converts integers outside ±(2^53-1) into
// base-10 strings so JSON consumers using IEEE 754 floats do not lose precision.
func SanitizeJSONValue(v any) any {
	switch x := v.(type) {
	case int64:
		if x > MaxSafeJSONInt || x < MinSafeJSONInt {
			return strconv.FormatInt(x, 10)
		}
		return x
	case uint64:
		if x > MaxSafeJSONInt {
			return strconv.FormatUint(x, 10)
		}
		return x
	case int:
		if int64(x) > MaxSafeJSONInt || int64(x) < MinSafeJSONInt {
			return strconv.FormatInt(int64(x), 10)
		}
		return x
	case uint:
		if uint64(x) > MaxSafeJSONInt {
			return strconv.FormatUint(uint64(x), 10)
		}
		return x
	case []any:
		out := make([]any, len(x))
		for i, elem := range x {
			out[i] = SanitizeJSONValue(elem)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = SanitizeJSONValue(val)
		}
		return out
	default:
		return v
	}
}

// RunQuery validates req.Query against [ValidateQuery] for sessionDB, executes
// it on eng, and returns a [RunQueryResponse].
func RunQuery(ctx context.Context, eng Engine, sessionDB string, req RunQueryRequest) (*RunQueryResponse, error) {
	if eng == nil {
		return nil, fmt.Errorf("run query: nil engine")
	}
	db := sessionDB
	if db == "" {
		db = req.Database
	}
	if err := ValidateQuery(req.Query, db); err != nil {
		return nil, err
	}
	res, err := eng.Query(ctx, req.Query, req.Params)
	if err != nil {
		return nil, fmt.Errorf("run query: %w", err)
	}
	if res == nil {
		return &RunQueryResponse{Columns: []Column{}, Rows: [][]any{}}, nil
	}
	return &RunQueryResponse{
		Columns:  res.Columns,
		Rows:     res.Rows,
		RowCount: len(res.Rows),
	}, nil
}

// ListDatabasesResponse is the mcp-clickhouse-compatible response for listing
// available databases.
type ListDatabasesResponse struct {
	Databases []string `json:"databases"`
}

// ListTablesRequest is the mcp-clickhouse-compatible request for listing tables
// with optional LIKE/NOT LIKE filtering and cursor pagination.
type ListTablesRequest struct {
	Database               string `json:"database"`
	Like                   string `json:"like,omitempty"`
	NotLike                string `json:"not_like,omitempty"`
	PageToken              string `json:"page_token,omitempty"`
	PageSize               int    `json:"page_size,omitempty"`
	IncludeDetailedColumns bool   `json:"include_detailed_columns,omitempty"`
}

// TableInfo describes a table returned by [ListTablesResponse].
type TableInfo struct {
	Database string   `json:"database"`
	Name     string   `json:"name"`
	Engine   string   `json:"engine,omitempty"`
	Comment  string   `json:"comment,omitempty"`
	Columns  []Column `json:"columns,omitempty"`
}

// ListTablesResponse is the mcp-clickhouse-compatible paginated table listing.
type ListTablesResponse struct {
	Tables        []TableInfo `json:"tables"`
	NextPageToken string      `json:"next_page_token,omitempty"`
	TotalTables   int         `json:"total_tables"`
}

// PaginateTables filters tables according to req (Database, Like, NotLike,
// IncludeDetailedColumns) and returns the requested page. PageSize defaults to
// [DefaultPageSize] (50) when <= 0.
func PaginateTables(tables []TableInfo, req ListTablesRequest) (*ListTablesResponse, error) {
	pageSize := req.PageSize
	if pageSize <= 0 {
		pageSize = DefaultPageSize
	}

	offset := 0
	if req.PageToken != "" {
		raw, err := base64.RawURLEncoding.DecodeString(req.PageToken)
		if err != nil {
			return nil, fmt.Errorf("list tables: invalid page_token: %w", err)
		}
		n, err := strconv.Atoi(string(raw))
		if err != nil || n < 0 {
			return nil, fmt.Errorf("list tables: invalid page_token offset")
		}
		offset = n
	}

	var filtered []TableInfo
	for _, t := range tables {
		if req.Database != "" && t.Database != req.Database {
			continue
		}
		if req.Like != "" && !matchSQLLike(t.Name, req.Like) {
			continue
		}
		if req.NotLike != "" && matchSQLLike(t.Name, req.NotLike) {
			continue
		}
		item := t
		if !req.IncludeDetailedColumns {
			item.Columns = nil
		}
		filtered = append(filtered, item)
	}

	total := len(filtered)
	if offset > total {
		offset = total
	}
	end := offset + pageSize
	if end > total {
		end = total
	}

	page := make([]TableInfo, end-offset)
	copy(page, filtered[offset:end])

	var nextToken string
	if end < total {
		nextToken = base64.RawURLEncoding.EncodeToString([]byte(strconv.Itoa(end)))
	}

	return &ListTablesResponse{
		Tables:        page,
		NextPageToken: nextToken,
		TotalTables:   total,
	}, nil
}

// matchSQLLike matches s against a SQL LIKE pattern where '%' matches any
// sequence of runes and '_' matches any single rune (case-insensitive).
func matchSQLLike(s, pattern string) bool {
	sr := []rune(strings.ToLower(s))
	pr := []rune(strings.ToLower(pattern))
	si, pi := 0, 0
	starIdx, matchIdx := -1, 0
	for si < len(sr) {
		if pi < len(pr) && (pr[pi] == '_' || pr[pi] == sr[si]) {
			si++
			pi++
		} else if pi < len(pr) && pr[pi] == '%' {
			starIdx = pi
			matchIdx = si
			pi++
		} else if starIdx != -1 {
			pi = starIdx + 1
			matchIdx++
			si = matchIdx
		} else {
			return false
		}
	}
	for pi < len(pr) && pr[pi] == '%' {
		pi++
	}
	return pi == len(pr)
}
