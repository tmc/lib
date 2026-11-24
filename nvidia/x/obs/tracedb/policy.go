package tracedb

import (
	"fmt"
	"strings"
)

type tokenKind int

const (
	tokWord tokenKind = iota
	tokQuotedIdent
	tokString
	tokNumber
	tokParam
	tokLParen
	tokRParen
	tokDot
	tokComma
	tokSemicolon
	tokSymbol
)

type sqlToken struct {
	kind tokenKind
	text string // unquoted content for tokQuotedIdent, raw text otherwise
}

var forbiddenKeywords = map[string]bool{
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
	"OUTFILE":  true,
	"UPDATE":   true,
	"DELETE":   true,
}

var forbiddenFunctions = map[string]bool{
	"FILE":               true,
	"FILECLUSTER":        true,
	"URL":                true,
	"URLCLUSTER":         true,
	"S3":                 true,
	"S3CLUSTER":          true,
	"REMOTE":             true,
	"REMOTESECURE":       true,
	"CLUSTER":            true,
	"CLUSTERALLREPLICAS": true,
	"HDFS":               true,
	"HDFSCLUSTER":        true,
	"MYSQL":              true,
	"POSTGRESQL":         true,
	"JDBC":               true,
	"ODBC":               true,
	"GCS":                true,
	"AZUREBLOBSTORAGE":   true,
	"EXECUTABLE":         true,
	"EXECUTABLEPOOL":     true,
	"INPUT":              true,
}

// ValidateQuery checks that sql is a single read-only ClickHouse query allowed
// by the tracedb security policy for sessionDB.
//
// Only SELECT, DESCRIBE, and EXPLAIN ESTIMATE statements (with optional
// {name:Type} parameter placeholders) are allowed. External table functions,
// mutating keywords, multi-statement semicolons, and cross-database table
// references outside sessionDB are rejected.
func ValidateQuery(sql, sessionDB string) error {
	tokens, err := tokenizeSQL(sql)
	if err != nil {
		return fmt.Errorf("validate query: %w", err)
	}
	if len(tokens) == 0 {
		return fmt.Errorf("validate query: empty query")
	}

	// Reject multi-statement semicolons; allow at most one trailing semicolon.
	for i, tok := range tokens {
		if tok.kind == tokSemicolon {
			if i != len(tokens)-1 {
				return fmt.Errorf("validate query: multi-statement semicolon is forbidden")
			}
		}
	}
	if tokens[len(tokens)-1].kind == tokSemicolon {
		tokens = tokens[:len(tokens)-1]
		if len(tokens) == 0 {
			return fmt.Errorf("validate query: empty query")
		}
	}

	// Verify allowed leading statement.
	if tokens[0].kind != tokWord {
		return fmt.Errorf("validate query: statement must start with SELECT, DESCRIBE, or EXPLAIN ESTIMATE")
	}
	first := strings.ToUpper(tokens[0].text)
	switch first {
	case "SELECT", "DESCRIBE":
	case "EXPLAIN":
		if len(tokens) < 3 || tokens[1].kind != tokWord || strings.ToUpper(tokens[1].text) != "ESTIMATE" {
			return fmt.Errorf("validate query: only EXPLAIN ESTIMATE is allowed")
		}
		if tokens[2].kind != tokWord || strings.ToUpper(tokens[2].text) != "SELECT" {
			return fmt.Errorf("validate query: EXPLAIN ESTIMATE must wrap a SELECT statement")
		}
	default:
		return fmt.Errorf("validate query: statement %q is not allowed; only SELECT, DESCRIBE, and EXPLAIN ESTIMATE are permitted", first)
	}

	// Scan all tokens for forbidden keywords, forbidden table functions, and
	// cross-database references.
	for i, tok := range tokens {
		if tok.kind == tokWord {
			upper := strings.ToUpper(tok.text)
			if forbiddenKeywords[upper] {
				return fmt.Errorf("validate query: forbidden keyword %s", upper)
			}
			if forbiddenFunctions[upper] && i+1 < len(tokens) && tokens[i+1].kind == tokLParen {
				return fmt.Errorf("validate query: forbidden table function %s()", strings.ToLower(tok.text))
			}
		}
		if tok.kind == tokQuotedIdent {
			upper := strings.ToUpper(tok.text)
			if forbiddenFunctions[upper] && i+1 < len(tokens) && tokens[i+1].kind == tokLParen {
				return fmt.Errorf("validate query: forbidden table function %s()", strings.ToLower(tok.text))
			}
		}
	}

	if err := checkTableDatabaseRefs(tokens, sessionDB); err != nil {
		return fmt.Errorf("validate query: %w", err)
	}
	return nil
}

// checkTableDatabaseRefs inspects table-reference positions (after FROM, JOIN,
// and DESCRIBE) for db.table qualifiers outside sessionDB.
func checkTableDatabaseRefs(tokens []sqlToken, sessionDB string) error {
	for i := 0; i < len(tokens); i++ {
		if tokens[i].kind != tokWord {
			continue
		}
		upper := strings.ToUpper(tokens[i].text)
		switch upper {
		case "DESCRIBE":
			j := i + 1
			if j < len(tokens) && tokens[j].kind == tokWord && strings.ToUpper(tokens[j].text) == "TABLE" {
				j++
			}
			if err := checkSingleTableRef(tokens, j, sessionDB); err != nil {
				return err
			}
		case "FROM", "JOIN":
			j := i + 1
			if err := checkTableRefList(tokens, j, sessionDB); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkTableRefList(tokens []sqlToken, start int, sessionDB string) error {
	i := start
	for i < len(tokens) {
		if tokens[i].kind == tokLParen {
			// Subquery or parenthesized table expression; inner FROM/JOIN will be checked by outer scan.
			return nil
		}
		if err := checkSingleTableRef(tokens, i, sessionDB); err != nil {
			return err
		}
		// Advance past table name (ident or ident.ident).
		if i+2 < len(tokens) && isIdentToken(tokens[i]) && tokens[i+1].kind == tokDot && isIdentToken(tokens[i+2]) {
			i += 3
		} else if isIdentToken(tokens[i]) {
			i++
		} else {
			return nil
		}
		// Skip optional alias: [AS] alias
		if i < len(tokens) && tokens[i].kind == tokWord && strings.ToUpper(tokens[i].text) == "AS" {
			i++
			if i < len(tokens) && isIdentToken(tokens[i]) {
				i++
			}
		} else if i < len(tokens) && isIdentToken(tokens[i]) && !isClauseBoundary(tokens[i]) {
			i++
		}
		// Continue only on comma-separated table list.
		if i < len(tokens) && tokens[i].kind == tokComma {
			i++
			continue
		}
		return nil
	}
	return nil
}

func checkSingleTableRef(tokens []sqlToken, idx int, sessionDB string) error {
	if idx+2 >= len(tokens) {
		return nil
	}
	if !isIdentToken(tokens[idx]) || tokens[idx+1].kind != tokDot || !isIdentToken(tokens[idx+2]) {
		return nil
	}
	db := tokens[idx].text
	if sessionDB == "" || db != sessionDB {
		return fmt.Errorf("cross-database reference %q.%q outside session database %q is forbidden", db, tokens[idx+2].text, sessionDB)
	}
	return nil
}

func isIdentToken(tok sqlToken) bool {
	return tok.kind == tokWord || tok.kind == tokQuotedIdent
}

func isClauseBoundary(tok sqlToken) bool {
	if tok.kind != tokWord {
		return false
	}
	switch strings.ToUpper(tok.text) {
	case "WHERE", "GROUP", "ORDER", "LIMIT", "HAVING", "UNION", "JOIN",
		"INNER", "LEFT", "RIGHT", "FULL", "CROSS", "GLOBAL", "ANY", "ALL",
		"ASOF", "ARRAY", "ON", "USING", "PREWHERE", "SETTINGS", "FORMAT",
		"QUALIFY", "WINDOW", "INTO", "FINAL", "SAMPLE":
		return true
	}
	return false
}

func tokenizeSQL(s string) ([]sqlToken, error) {
	var tokens []sqlToken
	n := len(s)
	i := 0
	for i < n {
		c := s[i]
		// Whitespace
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			i++
			continue
		}
		// Line comment --
		if c == '-' && i+1 < n && s[i+1] == '-' {
			i += 2
			for i < n && s[i] != '\n' {
				i++
			}
			continue
		}
		// Block comment /* ... */
		if c == '/' && i+1 < n && s[i+1] == '*' {
			i += 2
			closed := false
			for i+1 < n {
				if s[i] == '*' && s[i+1] == '/' {
					i += 2
					closed = true
					break
				}
				i++
			}
			if !closed {
				return nil, fmt.Errorf("unterminated block comment")
			}
			continue
		}
		// Single-quoted string literal
		if c == '\'' {
			start := i
			i++
			closed := false
			for i < n {
				if s[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if s[i] == '\'' {
					if i+1 < n && s[i+1] == '\'' {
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
				return nil, fmt.Errorf("unterminated string literal")
			}
			tokens = append(tokens, sqlToken{kind: tokString, text: s[start:i]})
			continue
		}
		// Backtick or double-quoted identifier
		if c == '`' || c == '"' {
			quote := c
			i++
			var buf strings.Builder
			closed := false
			for i < n {
				if s[i] == '\\' && i+1 < n {
					buf.WriteByte(s[i+1])
					i += 2
					continue
				}
				if s[i] == quote {
					if i+1 < n && s[i+1] == quote {
						buf.WriteByte(quote)
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				buf.WriteByte(s[i])
				i++
			}
			if !closed {
				return nil, fmt.Errorf("unterminated quoted identifier")
			}
			tokens = append(tokens, sqlToken{kind: tokQuotedIdent, text: buf.String()})
			continue
		}
		// ClickHouse parameter placeholder {name:Type}
		if c == '{' {
			start := i
			i++
			depth := 1
			for i < n && depth > 0 {
				if s[i] == '{' {
					depth++
				} else if s[i] == '}' {
					depth--
				}
				i++
			}
			if depth != 0 {
				return nil, fmt.Errorf("unterminated parameter placeholder")
			}
			raw := s[start:i]
			if err := validateParamPlaceholder(raw); err != nil {
				return nil, err
			}
			tokens = append(tokens, sqlToken{kind: tokParam, text: raw})
			continue
		}
		// Single-char structural tokens
		switch c {
		case '(':
			tokens = append(tokens, sqlToken{kind: tokLParen, text: "("})
			i++
			continue
		case ')':
			tokens = append(tokens, sqlToken{kind: tokRParen, text: ")"})
			i++
			continue
		case '.':
			tokens = append(tokens, sqlToken{kind: tokDot, text: "."})
			i++
			continue
		case ',':
			tokens = append(tokens, sqlToken{kind: tokComma, text: ","})
			i++
			continue
		case ';':
			tokens = append(tokens, sqlToken{kind: tokSemicolon, text: ";"})
			i++
			continue
		}
		// Identifier / keyword
		if isIdentStart(c) {
			start := i
			i++
			for i < n && isIdentPart(s[i]) {
				i++
			}
			tokens = append(tokens, sqlToken{kind: tokWord, text: s[start:i]})
			continue
		}
		// Number
		if c >= '0' && c <= '9' {
			start := i
			i++
			for i < n && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '_') {
				i++
			}
			tokens = append(tokens, sqlToken{kind: tokNumber, text: s[start:i]})
			continue
		}
		// Any other operator/symbol
		tokens = append(tokens, sqlToken{kind: tokSymbol, text: s[i : i+1]})
		i++
	}
	return tokens, nil
}

func validateParamPlaceholder(raw string) error {
	inner := raw[1 : len(raw)-1]
	name, typ, ok := strings.Cut(inner, ":")
	if !ok || !isSafeIdentifier(name) {
		return fmt.Errorf("invalid parameter placeholder %q", raw)
	}
	typ = strings.TrimSpace(typ)
	if typ == "" || strings.ContainsAny(typ, ";'\"`") {
		return fmt.Errorf("invalid parameter type in %q", raw)
	}
	return nil
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentPart(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func isSafeIdentifier(s string) bool {
	if s == "" || !isIdentStart(s[0]) {
		return false
	}
	for i := 1; i < len(s); i++ {
		if !isIdentPart(s[i]) {
			return false
		}
	}
	return true
}

// RestrictedUserDDL returns ClickHouse DDL statements that provision user as a
// least-privilege read-only account limited to db.
//
// It revokes all external source grants (FILE, URL, S3, REMOTE, HDFS, MYSQL,
// POSTGRES, JDBC, ODBC) and CREATE TEMPORARY TABLE, grants SELECT on db.* only,
// and applies readonly, execution time, memory, and result limits. If limits is
// omitted, [DefaultQueryLimits] is used.
func RestrictedUserDDL(user, db string, limits ...QueryLimits) ([]string, error) {
	if !isSafeIdentifier(user) {
		return nil, fmt.Errorf("restricted user ddl: invalid user identifier %q", user)
	}
	if !isSafeIdentifier(db) {
		return nil, fmt.Errorf("restricted user ddl: invalid database identifier %q", db)
	}
	lim := DefaultQueryLimits()
	if len(limits) > 0 {
		lim = limits[0]
		if lim.ReadOnly <= 0 {
			lim.ReadOnly = 1
		}
	}
	settings := fmt.Sprintf(
		"readonly = %d, max_execution_time = %d, max_memory_usage = %d, max_result_rows = %d, max_result_bytes = %d",
		lim.ReadOnly,
		lim.MaxExecutionTimeSec,
		lim.MaxMemoryUsageBytes,
		lim.MaxResultRows,
		lim.MaxResultBytes,
	)
	return []string{
		fmt.Sprintf("CREATE USER IF NOT EXISTS %s SETTINGS %s", user, settings),
		fmt.Sprintf("REVOKE ALL ON *.* FROM %s", user),
		fmt.Sprintf("REVOKE FILE, URL, S3, REMOTE, HDFS, MYSQL, POSTGRES, JDBC, ODBC, CREATE TEMPORARY TABLE ON *.* FROM %s", user),
		fmt.Sprintf("GRANT SELECT ON %s.* TO %s", db, user),
		fmt.Sprintf("ALTER USER %s SETTINGS %s", user, settings),
	}, nil
}
