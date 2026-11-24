package main

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// MaxSafeJSONInt is 2^53 - 1 (9007199254740991, Number.MAX_SAFE_INTEGER).
// Integers with magnitude strictly greater than this lose precision in
// IEEE-754 float64 / JavaScript JSON parsers and are encoded as JSON strings.
const MaxSafeJSONInt = (1 << 53) - 1

// QueryLimits configures ClickHouse read-only execution limits.
type QueryLimits struct {
	MaxExecutionTimeSec int
	MaxMemoryBytes      int64
	MaxResultRows       int
}

// DefaultQueryLimits returns conservative read-only limits for analysis queries.
func DefaultQueryLimits() QueryLimits {
	return QueryLimits{
		MaxExecutionTimeSec: 30,
		MaxMemoryBytes:      1 << 30, // 1 GiB
		MaxResultRows:       10000,
	}
}

// RunQueryRequest is the mcp-clickhouse-aligned SQL query request.
type RunQueryRequest struct {
	SQL      string         `json:"sql"`
	Database string         `json:"database,omitempty"`
	Params   map[string]any `json:"params,omitempty"`
	Limit    int            `json:"limit,omitempty"`
}

// RunQueryResponse is the mcp-clickhouse-aligned SQL query response.
// Values exceeding ±2^53 are encoded as JSON strings to preserve precision.
type RunQueryResponse struct {
	Backend   string           `json:"backend"`
	Database  string           `json:"database"`
	Columns   []ColumnInfo     `json:"columns"`
	Rows      []map[string]any `json:"rows"`
	RowCount  int              `json:"row_count"`
	ElapsedMs float64          `json:"elapsed_ms"`
}

// ListDatabasesResponse matches the mcp-clickhouse list_databases contract.
type ListDatabasesResponse struct {
	Databases []string `json:"databases"`
}

// ListTablesRequest matches the mcp-clickhouse list_tables contract.
type ListTablesRequest struct {
	Database               string `json:"database,omitempty"`
	Like                   string `json:"like,omitempty"`
	NotLike                string `json:"not_like,omitempty"`
	PageToken              string `json:"page_token,omitempty"`
	PageSize               int    `json:"page_size,omitempty"`
	IncludeDetailedColumns bool   `json:"include_detailed_columns,omitempty"`
}

// TableEntry is one entry in ListTablesResponse.
type TableEntry struct {
	Database string       `json:"database"`
	Name     string       `json:"name"`
	Engine   string       `json:"engine"`
	Comment  string       `json:"comment,omitempty"`
	RowCount int          `json:"row_count"`
	Columns  []ColumnInfo `json:"columns,omitempty"`
}

// ListTablesResponse matches the mcp-clickhouse list_tables response contract.
type ListTablesResponse struct {
	Database      string       `json:"database"`
	Tables        []TableEntry `json:"tables"`
	NextPageToken string       `json:"next_page_token,omitempty"`
	TotalTables   int          `json:"total_tables"`
}

var (
	bannedFunctions = []string{
		"file", "url", "s3", "s3cluster", "remote", "remotesecure",
		"hdfs", "mysql", "postgresql", "jdbc", "odbc",
		"input", "executable", "dictionary", "cluster", "clusterallreplicas",
	}

	bannedKeywords = map[string]bool{
		"INSERT":   true,
		"CREATE":   true,
		"DROP":     true,
		"ALTER":    true,
		"SET":      true,
		"SYSTEM":   true,
		"ATTACH":   true,
		"DETACH":   true,
		"KILL":     true,
		"TRUNCATE": true,
		"RENAME":   true,
		"GRANT":    true,
		"REVOKE":   true,
		"OPTIMIZE": true,
		"EXCHANGE": true,
		"DELETE":   true,
		"UPDATE":   true,
		"OUTFILE":  true,
	}

	// Matches function calls like file(, url ( , s3(.
	funcCallRe = regexp.MustCompile(`(?i)\b([a-z_][a-z0-9_]*)\s*\(`)
	// Matches word tokens for keyword screening.
	wordTokenRe = regexp.MustCompile(`\b[A-Za-z_][A-Za-z0-9_]*\b`)
	// Matches FROM/JOIN/DESCRIBE table references that might qualify db.table.
	tableRefRe = regexp.MustCompile("(?i)\\b(?:FROM|JOIN|DESCRIBE|DESC)\\s+((?:`[^`]+`|\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*)(?:\\s*\\.\\s*(?:`[^`]+`|\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_]*))?)")
)

// ValidateQuery enforces the read-only SQL security policy.
//
// Only single-statement SELECT, DESCRIBE, and EXPLAIN ESTIMATE queries against
// sessionDB are permitted. External table functions, DDL/DML/admin keywords,
// multi-statement semicolons, and cross-database references are rejected.
func ValidateQuery(sql, sessionDB string) error {
	if sessionDB == "" {
		sessionDB = DefaultDatabase
	}
	cleaned, err := stripSQLCommentsAndStrings(sql)
	if err != nil {
		return err
	}
	cleaned = strings.TrimSpace(cleaned)
	if cleaned == "" {
		return errors.New("empty sql query")
	}

	// Allow at most one trailing semicolon; reject any embedded semicolon.
	cleaned = strings.TrimSuffix(cleaned, ";")
	cleaned = strings.TrimSpace(cleaned)
	if strings.Contains(cleaned, ";") {
		return errors.New("multi-statement queries are forbidden")
	}

	// Check leading statement form.
	fields := strings.Fields(strings.ToUpper(cleaned))
	if len(fields) == 0 {
		return errors.New("empty sql query")
	}
	switch fields[0] {
	case "SELECT", "DESCRIBE", "DESC":
		// Allowed.
	case "EXPLAIN":
		if len(fields) < 2 || fields[1] != "ESTIMATE" {
			return errors.New("only EXPLAIN ESTIMATE is permitted")
		}
	default:
		return fmt.Errorf("statement %q is not permitted; only SELECT, DESCRIBE, and EXPLAIN ESTIMATE are allowed", fields[0])
	}

	// Reject banned external table functions.
	for _, m := range funcCallRe.FindAllStringSubmatch(cleaned, -1) {
		fn := strings.ToLower(m[1])
		for _, banned := range bannedFunctions {
			if fn == banned {
				return fmt.Errorf("table function %s() is forbidden in read-only mode", fn)
			}
		}
	}

	// Reject mutating/admin keywords anywhere in the stripped query.
	for _, tok := range wordTokenRe.FindAllString(cleaned, -1) {
		up := strings.ToUpper(tok)
		if bannedKeywords[up] {
			return fmt.Errorf("keyword %s is forbidden in read-only mode", up)
		}
	}

	// Reject cross-database table references outside sessionDB.
	// Note: AGENTS.ROOT is a valid single table name in sessionDB.
	for _, m := range tableRefRe.FindAllStringSubmatch(cleaned, -1) {
		ref := strings.TrimSpace(m[1])
		if err := validateTableRef(ref, sessionDB); err != nil {
			return err
		}
	}

	return nil
}

func validateTableRef(ref, sessionDB string) error {
	// Strip surrounding backticks/quotes around the entire identifier first:
	// `AGENTS.ROOT` is a single table identifier, not db=AGENTS table=ROOT.
	if (strings.HasPrefix(ref, "`") && strings.HasSuffix(ref, "`") && strings.Count(ref, "`") == 2) ||
		(strings.HasPrefix(ref, `"`) && strings.HasSuffix(ref, `"`) && strings.Count(ref, `"`) == 2) {
		return nil
	}
	// Bare AGENTS.ROOT is also our known table name in sessionDB.
	if strings.EqualFold(ref, "AGENTS.ROOT") {
		return nil
	}
	// Split on dot outside quotes to check db.table qualification.
	dotIdx := indexDotOutsideQuotes(ref)
	if dotIdx < 0 {
		return nil
	}
	dbPart := strings.TrimSpace(ref[:dotIdx])
	dbPart = strings.Trim(dbPart, "`\"")
	if !strings.EqualFold(dbPart, sessionDB) {
		return fmt.Errorf("cross-database reference %q is forbidden outside session database %q", ref, sessionDB)
	}
	return nil
}

func indexDotOutsideQuotes(s string) int {
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == quote {
				quote = 0
			}
			continue
		}
		if c == '`' || c == '"' {
			quote = c
			continue
		}
		if c == '.' {
			return i
		}
	}
	return -1
}

// stripSQLCommentsAndStrings removes SQL line/block comments and replaces
// single-quoted string literals with empty literals so keyword and semicolon
// checks cannot be bypassed via comments or trigger false positives on strings.
func stripSQLCommentsAndStrings(sql string) (string, error) {
	var b strings.Builder
	b.Grow(len(sql))
	i := 0
	for i < len(sql) {
		c := sql[i]
		// Line comment --
		if c == '-' && i+1 < len(sql) && sql[i+1] == '-' {
			i += 2
			for i < len(sql) && sql[i] != '\n' {
				i++
			}
			b.WriteByte(' ')
			continue
		}
		// Block comment /* ... */
		if c == '/' && i+1 < len(sql) && sql[i+1] == '*' {
			i += 2
			closed := false
			for i+1 < len(sql) {
				if sql[i] == '*' && sql[i+1] == '/' {
					i += 2
					closed = true
					break
				}
				i++
			}
			if !closed {
				return "", errors.New("unterminated block comment in sql")
			}
			b.WriteByte(' ')
			continue
		}
		// Single-quoted string literal
		if c == '\'' {
			i++
			closed := false
			for i < len(sql) {
				if sql[i] == '\\' && i+1 < len(sql) {
					i += 2
					continue
				}
				if sql[i] == '\'' {
					if i+1 < len(sql) && sql[i+1] == '\'' {
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return "", errors.New("unterminated string literal in sql")
			}
			b.WriteString("''")
			continue
		}
		b.WriteByte(c)
		i++
	}
	return b.String(), nil
}

// RestrictedUserDDL returns ClickHouse RBAC DDL statements that create a
// read-only user restricted to db.* with all external source grants revoked.
func RestrictedUserDDL(user, db string) []string {
	if db == "" {
		db = DefaultDatabase
	}
	qUser := quoteIdent(user)
	qDB := quoteIdent(db)
	lim := DefaultQueryLimits()
	return []string{
		fmt.Sprintf("CREATE USER IF NOT EXISTS %s", qUser),
		fmt.Sprintf("REVOKE FILE, URL, S3, REMOTE, HDFS, MYSQL, POSTGRES, JDBC, ODBC, CREATE TEMPORARY TABLE ON *.* FROM %s", qUser),
		fmt.Sprintf("GRANT SELECT ON %s.* TO %s", qDB, qUser),
		fmt.Sprintf("ALTER USER %s SETTINGS readonly = 1, max_execution_time = %d, max_memory_usage = %d, max_result_rows = %d",
			qUser, lim.MaxExecutionTimeSec, lim.MaxMemoryBytes, lim.MaxResultRows),
	}
}

// NormalizeJSONValue converts int64/uint64 values whose magnitude exceeds 2^53
// into decimal strings so JavaScript/JSON clients never lose precision.
func NormalizeJSONValue(v any) any {
	switch x := v.(type) {
	case int64:
		if x > MaxSafeJSONInt || x < -MaxSafeJSONInt {
			return strconv.FormatInt(x, 10)
		}
		return x
	case uint64:
		if x > MaxSafeJSONInt {
			return strconv.FormatUint(x, 10)
		}
		return x
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = NormalizeJSONValue(val)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, val := range x {
			out[i] = NormalizeJSONValue(val)
		}
		return out
	default:
		return v
	}
}
