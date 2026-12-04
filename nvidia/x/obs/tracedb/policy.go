package tracedb

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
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
	"INSERT":    true,
	"CREATE":    true,
	"DROP":      true,
	"ALTER":     true,
	"SET":       true,
	"SYSTEM":    true,
	"ATTACH":    true,
	"DETACH":    true,
	"KILL":      true,
	"TRUNCATE":  true,
	"RENAME":    true,
	"GRANT":     true,
	"REVOKE":    true,
	"OPTIMIZE":  true,
	"EXCHANGE":  true,
	"OUTFILE":   true,
	"INFILE":    true,
	"DUMPFILE":  true,
	"INTO":      true,
	"UPDATE":    true,
	"DELETE":    true,
	"SETTINGS":  true,
	"TEMPORARY": true,
	"FORMAT":    true,
}

var forbiddenFunctions = map[string]bool{
	"FILE":                        true,
	"FILECLUSTER":                 true,
	"URL":                         true,
	"URLCLUSTER":                  true,
	"S3":                          true,
	"S3CLUSTER":                   true,
	"REMOTE":                      true,
	"REMOTESECURE":                true,
	"CLUSTER":                     true,
	"CLUSTERALLREPLICAS":          true,
	"HDFS":                        true,
	"HDFSCLUSTER":                 true,
	"MYSQL":                       true,
	"POSTGRESQL":                  true,
	"POSTGRES":                    true,
	"JDBC":                        true,
	"ODBC":                        true,
	"GCS":                         true,
	"AZUREBLOBSTORAGE":            true,
	"AZUREBLOBSTORAGECLUSTER":     true,
	"EXECUTABLE":                  true,
	"EXECUTABLEPOOL":              true,
	"INPUT":                       true,
	"FORMAT":                      true,
	"MONGODB":                     true,
	"REDIS":                       true,
	"SQLITE":                      true,
	"HIVE":                        true,
	"ICEBERG":                     true,
	"ICEBERGS3":                   true,
	"ICEBERGAZURE":                true,
	"ICEBERGLOCAL":                true,
	"ICEBERGHDFS":                 true,
	"ICEBERGS3CLUSTER":            true,
	"ICEBERGAZURECLUSTER":         true,
	"ICEBERGHDFSCLUSTER":          true,
	"DELTALAKE":                   true,
	"DELTALAKES3":                 true,
	"DELTALAKEAZURE":              true,
	"DELTALAKELOCAL":              true,
	"HUDI":                        true,
	"MERGE":                       true,
	"MERGEREGEXP":                 true,
	"MERGETREEINDEX":              true,
	"MERGETREEANALYZEINDEXES":     true,
	"MERGETREEANALYZEINDEXESUUID": true,
	"MERGETREEPROJECTION":         true,
	"MERGETREETEXTINDEX":          true,
	"DICTIONARY":                  true,
	"DICTGET":                     true,
	"DICTHAS":                     true,
	"DICTISIN":                    true,
	"LOOP":                        true,
	"FUZZQUERY":                   true,
	"GENERATERANDOM":              true,
}

func isForbiddenFunction(upper string) bool {
	if forbiddenFunctions[upper] {
		return true
	}
	return strings.HasPrefix(upper, "DICTGET") ||
		strings.HasPrefix(upper, "ICEBERG") ||
		strings.HasPrefix(upper, "DELTALAKE") ||
		strings.HasPrefix(upper, "HUDI") ||
		strings.HasPrefix(upper, "MERGETREE")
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
		return fmt.Errorf("validate query: statement must start with SELECT, WITH, DESCRIBE, or EXPLAIN ESTIMATE")
	}
	first := strings.ToUpper(tokens[0].text)
	switch first {
	case "SELECT", "DESCRIBE":
	case "WITH":
		hasSelect := false
		for _, tok := range tokens {
			if tok.kind == tokWord && strings.ToUpper(tok.text) == "SELECT" {
				hasSelect = true
				break
			}
		}
		if !hasSelect {
			return fmt.Errorf("validate query: WITH statement must contain SELECT")
		}
	case "EXPLAIN":
		if len(tokens) < 3 || tokens[1].kind != tokWord || strings.ToUpper(tokens[1].text) != "ESTIMATE" {
			return fmt.Errorf("validate query: only EXPLAIN ESTIMATE is allowed")
		}
		if tokens[2].kind != tokWord || (strings.ToUpper(tokens[2].text) != "SELECT" && strings.ToUpper(tokens[2].text) != "WITH") {
			return fmt.Errorf("validate query: EXPLAIN ESTIMATE must wrap a SELECT statement")
		}
	default:
		return fmt.Errorf("validate query: statement %q is not allowed; only SELECT, WITH, DESCRIBE, and EXPLAIN ESTIMATE are permitted", first)
	}

	// Scan all tokens for forbidden keywords, forbidden table functions, and
	// cross-database references.
	for i, tok := range tokens {
		if tok.kind == tokWord {
			upper := strings.ToUpper(tok.text)
			if forbiddenKeywords[upper] {
				return fmt.Errorf("validate query: forbidden keyword %s", upper)
			}
			if isForbiddenFunction(upper) && i+1 < len(tokens) && tokens[i+1].kind == tokLParen {
				return fmt.Errorf("validate query: forbidden table function %s()", strings.ToLower(tok.text))
			}
		}
		if tok.kind == tokQuotedIdent {
			upper := strings.ToUpper(tok.text)
			if isForbiddenFunction(upper) && i+1 < len(tokens) && tokens[i+1].kind == tokLParen {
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
		switch {
		case tokens[i].kind == tokLParen:
			// Parenthesized subquery or table expression: find matching ')' so we
			// continue checking any trailing alias / modifiers / comma-separated tables.
			end := findMatchingRParen(tokens, i)
			if end < 0 {
				return fmt.Errorf("unterminated parenthesized table expression")
			}
			// If the parenthesized expression is not a subquery (SELECT/WITH),
			// inspect it as a nested table reference list (e.g. FROM (otherdb.t)).
			inner := tokens[i+1 : end]
			if len(inner) > 0 && !(inner[0].kind == tokWord && (strings.EqualFold(inner[0].text, "SELECT") || strings.EqualFold(inner[0].text, "WITH"))) {
				if err := checkTableRefList(inner, 0, sessionDB); err != nil {
					return err
				}
			}
			i = end + 1
		case isIdentToken(tokens[i]):
			if err := checkSingleTableRef(tokens, i, sessionDB); err != nil {
				return err
			}
			// Advance past table name (ident or ident.ident).
			if i+2 < len(tokens) && tokens[i+1].kind == tokDot && isIdentToken(tokens[i+2]) {
				i += 3
			} else {
				i++
			}
			// Skip optional table-function argument list (e.g. numbers(10)).
			if i < len(tokens) && tokens[i].kind == tokLParen {
				end := findMatchingRParen(tokens, i)
				if end < 0 {
					return fmt.Errorf("unterminated table function call")
				}
				i = end + 1
			}
		default:
			return nil
		}

		// Consume optional table-factor modifiers (AS alias, bare alias, FINAL,
		// SAMPLE <expr> [OFFSET <expr>]) until a comma or a real clause boundary.
		nextItem := false
		for i < len(tokens) {
			tok := tokens[i]
			if tok.kind == tokComma {
				i++
				nextItem = true
				break
			}
			if tok.kind == tokRParen || tok.kind == tokSemicolon {
				return nil
			}
			if tok.kind == tokWord {
				upper := strings.ToUpper(tok.text)
				switch upper {
				case "FINAL":
					i++
					continue
				case "SAMPLE", "OFFSET":
					i++
					// Skip sample/offset factor (number, fraction a/b, or parameter).
					for i < len(tokens) {
						t := tokens[i]
						if t.kind == tokNumber || t.kind == tokParam || (t.kind == tokSymbol && (t.text == "/" || t.text == "+" || t.text == "-")) {
							i++
							continue
						}
						break
					}
					continue
				case "AS":
					i++
					if i < len(tokens) && isIdentToken(tokens[i]) {
						i++
					}
					continue
				}
				if isClauseBoundary(tok) {
					return nil
				}
				// Bare alias (e.g. FROM otel_traces t FINAL, ...).
				i++
				continue
			}
			if tok.kind == tokQuotedIdent {
				// Quoted bare alias.
				i++
				continue
			}
			return nil
		}
		if !nextItem {
			return nil
		}
	}
	return nil
}

func findMatchingRParen(tokens []sqlToken, openIdx int) int {
	depth := 0
	for i := openIdx; i < len(tokens); i++ {
		if tokens[i].kind == tokLParen {
			depth++
		} else if tokens[i].kind == tokRParen {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func checkSingleTableRef(tokens []sqlToken, idx int, sessionDB string) error {
	if idx+2 >= len(tokens) {
		return nil
	}
	if !isIdentToken(tokens[idx]) || tokens[idx+1].kind != tokDot || !isIdentToken(tokens[idx+2]) {
		return nil
	}
	db := tokens[idx].text
	// Unquoted AGENTS.ROOT refers to the discovery table in the session database.
	if strings.EqualFold(db, "AGENTS") && strings.EqualFold(tokens[idx+2].text, "ROOT") {
		return nil
	}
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
	case "WHERE", "GROUP", "ORDER", "LIMIT", "HAVING", "UNION", "EXCEPT", "INTERSECT",
		"JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "GLOBAL", "ANY", "ALL",
		"SEMI", "ANTI", "ASOF", "ARRAY", "PASTE", "OUTER", "NATURAL",
		"ON", "USING", "PREWHERE", "SETTINGS", "FORMAT",
		"QUALIFY", "WINDOW", "INTO":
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
		// Block comment /* ... */ (ClickHouse supports nested block comments)
		if c == '/' && i+1 < n && s[i+1] == '*' {
			i += 2
			depth := 1
			for i+1 < n && depth > 0 {
				if s[i] == '/' && s[i+1] == '*' {
					depth++
					i += 2
					continue
				}
				if s[i] == '*' && s[i+1] == '/' {
					depth--
					i += 2
					continue
				}
				i++
			}
			if depth != 0 {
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

// IsSafeIdentifier reports whether s is a non-empty ASCII SQL identifier
// starting with a letter or underscore followed by letters, digits, or underscores.
func IsSafeIdentifier(s string) bool {
	return isSafeIdentifier(s)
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

var (
	uuidParamRe     = regexp.MustCompile(`^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$`)
	dateParamRe     = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)
	dateTimeParamRe = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})?$`)
)

// BindParams replaces ClickHouse {name:Type} parameter placeholders outside
// string literals, quoted identifiers, and comments with strictly type-checked,
// SQL-escaped literals. Raw string interpolation is never performed.
func BindParams(query string, params map[string]Param) (string, error) {
	if !strings.ContainsRune(query, '{') {
		return query, nil
	}
	var out strings.Builder
	out.Grow(len(query))
	n := len(query)
	i := 0
	for i < n {
		ch := query[i]
		// Copy single-quoted strings verbatim.
		if ch == '\'' {
			start := i
			i++
			for i < n {
				if query[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if query[i] == '\'' {
					if i+1 < n && query[i+1] == '\'' {
						i += 2
						continue
					}
					i++
					break
				}
				i++
			}
			out.WriteString(query[start:i])
			continue
		}
		// Copy quoted identifiers verbatim.
		if ch == '`' || ch == '"' {
			q := ch
			start := i
			i++
			for i < n {
				if query[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if query[i] == q {
					if i+1 < n && query[i+1] == q {
						i += 2
						continue
					}
					i++
					break
				}
				i++
			}
			out.WriteString(query[start:i])
			continue
		}
		// Copy line comments verbatim.
		if ch == '-' && i+1 < n && query[i+1] == '-' {
			start := i
			i += 2
			for i < n && query[i] != '\n' {
				i++
			}
			out.WriteString(query[start:i])
			continue
		}
		// Copy block comments verbatim (ClickHouse supports nested block comments).
		if ch == '/' && i+1 < n && query[i+1] == '*' {
			start := i
			i += 2
			depth := 1
			for i+1 < n && depth > 0 {
				if query[i] == '/' && query[i+1] == '*' {
					depth++
					i += 2
					continue
				}
				if query[i] == '*' && query[i+1] == '/' {
					depth--
					i += 2
					continue
				}
				i++
			}
			if depth != 0 {
				return "", fmt.Errorf("bind params: unterminated block comment")
			}
			out.WriteString(query[start:i])
			continue
		}
		// Handle {name:Type} parameter placeholder.
		if ch == '{' {
			end := strings.IndexByte(query[i:], '}')
			if end < 0 {
				return "", fmt.Errorf("bind params: unterminated parameter placeholder")
			}
			spec := query[i+1 : i+end]
			name, chType, ok := strings.Cut(spec, ":")
			name = strings.TrimSpace(name)
			chType = strings.TrimSpace(chType)
			if !ok || !isSafeIdentifier(name) || chType == "" {
				return "", fmt.Errorf("bind params: invalid parameter placeholder {%s}", spec)
			}
			p, exists := params[name]
			if !exists {
				return "", fmt.Errorf("bind params: missing parameter %q", name)
			}
			if p.Type != "" && !strings.EqualFold(strings.TrimSpace(p.Type), chType) {
				return "", fmt.Errorf("bind params: parameter %q type %q does not match placeholder type %q", name, p.Type, chType)
			}
			lit, err := formatTypedParam(chType, p.Value)
			if err != nil {
				return "", fmt.Errorf("bind params: parameter %q (%s): %w", name, chType, err)
			}
			out.WriteString(lit)
			i += end + 1
			continue
		}
		out.WriteByte(ch)
		i++
	}
	return out.String(), nil
}

func formatTypedParam(chType string, val any) (string, error) {
	t := strings.TrimSpace(chType)
	if strings.HasPrefix(t, "Nullable(") && strings.HasSuffix(t, ")") {
		if val == nil {
			return "NULL", nil
		}
		t = strings.TrimSpace(t[len("Nullable(") : len(t)-1])
	}
	if strings.HasPrefix(t, "LowCardinality(") && strings.HasSuffix(t, ")") {
		t = strings.TrimSpace(t[len("LowCardinality(") : len(t)-1])
	}
	if strings.HasPrefix(t, "Array(") && strings.HasSuffix(t, ")") {
		elemType := strings.TrimSpace(t[len("Array(") : len(t)-1])
		return formatArrayParam(elemType, val)
	}

	switch t {
	case "String":
		s, ok := val.(string)
		if !ok {
			return "", fmt.Errorf("expected string, got %T", val)
		}
		return quoteSQLString(s), nil
	case "Int8":
		n, err := toInt64Param(val)
		if err != nil || n < math.MinInt8 || n > math.MaxInt8 {
			return "", fmt.Errorf("expected Int8, got %v", val)
		}
		return strconv.FormatInt(n, 10), nil
	case "Int16":
		n, err := toInt64Param(val)
		if err != nil || n < math.MinInt16 || n > math.MaxInt16 {
			return "", fmt.Errorf("expected Int16, got %v", val)
		}
		return strconv.FormatInt(n, 10), nil
	case "Int32":
		n, err := toInt64Param(val)
		if err != nil || n < math.MinInt32 || n > math.MaxInt32 {
			return "", fmt.Errorf("expected Int32, got %v", val)
		}
		return strconv.FormatInt(n, 10), nil
	case "Int64":
		n, err := toInt64Param(val)
		if err != nil {
			return "", fmt.Errorf("expected Int64, got %v", val)
		}
		return strconv.FormatInt(n, 10), nil
	case "UInt8":
		n, err := toUint64Param(val)
		if err != nil || n > math.MaxUint8 {
			return "", fmt.Errorf("expected UInt8, got %v", val)
		}
		return strconv.FormatUint(n, 10), nil
	case "UInt16":
		n, err := toUint64Param(val)
		if err != nil || n > math.MaxUint16 {
			return "", fmt.Errorf("expected UInt16, got %v", val)
		}
		return strconv.FormatUint(n, 10), nil
	case "UInt32":
		n, err := toUint64Param(val)
		if err != nil || n > math.MaxUint32 {
			return "", fmt.Errorf("expected UInt32, got %v", val)
		}
		return strconv.FormatUint(n, 10), nil
	case "UInt64":
		n, err := toUint64Param(val)
		if err != nil {
			return "", fmt.Errorf("expected UInt64, got %v", val)
		}
		return strconv.FormatUint(n, 10), nil
	case "Float32", "Float64":
		f, err := toFloat64Param(val)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return "", fmt.Errorf("expected finite %s, got %v", t, val)
		}
		return strconv.FormatFloat(f, 'g', -1, 64), nil
	case "Bool":
		b, ok := val.(bool)
		if !ok {
			return "", fmt.Errorf("expected bool, got %T", val)
		}
		if b {
			return "true", nil
		}
		return "false", nil
	case "Date":
		s, err := toTimeParam(val, "2006-01-02")
		if err != nil || !dateParamRe.MatchString(s) {
			return "", fmt.Errorf("expected Date (YYYY-MM-DD), got %v", val)
		}
		return quoteSQLString(s), nil
	case "DateTime", "DateTime64", "DateTime64(3)", "DateTime64(6)", "DateTime64(9)":
		s, err := toTimeParam(val, time.RFC3339Nano)
		if err != nil || !dateTimeParamRe.MatchString(s) {
			return "", fmt.Errorf("expected %s, got %v", t, val)
		}
		return quoteSQLString(s), nil
	case "UUID":
		s, ok := val.(string)
		if !ok || !uuidParamRe.MatchString(s) {
			return "", fmt.Errorf("expected UUID, got %v", val)
		}
		return quoteSQLString(s), nil
	default:
		return "", fmt.Errorf("unsupported parameter type %q", chType)
	}
}

func formatArrayParam(elemType string, val any) (string, error) {
	var elems []any
	switch xs := val.(type) {
	case []any:
		elems = xs
	case []string:
		elems = make([]any, len(xs))
		for i, x := range xs {
			elems[i] = x
		}
	case []int:
		elems = make([]any, len(xs))
		for i, x := range xs {
			elems[i] = x
		}
	case []int64:
		elems = make([]any, len(xs))
		for i, x := range xs {
			elems[i] = x
		}
	case []float64:
		elems = make([]any, len(xs))
		for i, x := range xs {
			elems[i] = x
		}
	default:
		return "", fmt.Errorf("expected array slice, got %T", val)
	}
	parts := make([]string, len(elems))
	for i, e := range elems {
		lit, err := formatTypedParam(elemType, e)
		if err != nil {
			return "", fmt.Errorf("element %d: %w", i, err)
		}
		parts[i] = lit
	}
	return "[" + strings.Join(parts, ", ") + "]", nil
}

func toInt64Param(v any) (int64, error) {
	switch x := v.(type) {
	case int:
		return int64(x), nil
	case int8:
		return int64(x), nil
	case int16:
		return int64(x), nil
	case int32:
		return int64(x), nil
	case int64:
		return x, nil
	case uint:
		if uint64(x) > math.MaxInt64 {
			return 0, errors.New("overflow")
		}
		return int64(x), nil
	case uint8:
		return int64(x), nil
	case uint16:
		return int64(x), nil
	case uint32:
		return int64(x), nil
	case uint64:
		if x > math.MaxInt64 {
			return 0, errors.New("overflow")
		}
		return int64(x), nil
	case json.Number:
		return strconv.ParseInt(x.String(), 10, 64)
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Trunc(x) != x {
			return 0, errors.New("not an integer")
		}
		if x < float64(MinSafeJSONInt) || x > float64(MaxSafeJSONInt) {
			return 0, errors.New("float64 outside safe integer precision; pass int64 or decimal string")
		}
		return int64(x), nil
	case string:
		return strconv.ParseInt(strings.TrimSpace(x), 10, 64)
	default:
		return 0, fmt.Errorf("unexpected type %T", v)
	}
}

func toUint64Param(v any) (uint64, error) {
	switch x := v.(type) {
	case uint:
		return uint64(x), nil
	case uint8:
		return uint64(x), nil
	case uint16:
		return uint64(x), nil
	case uint32:
		return uint64(x), nil
	case uint64:
		return x, nil
	case int:
		if x < 0 {
			return 0, errors.New("negative")
		}
		return uint64(x), nil
	case int32:
		if x < 0 {
			return 0, errors.New("negative")
		}
		return uint64(x), nil
	case int64:
		if x < 0 {
			return 0, errors.New("negative")
		}
		return uint64(x), nil
	case json.Number:
		return strconv.ParseUint(x.String(), 10, 64)
	case string:
		return strconv.ParseUint(strings.TrimSpace(x), 10, 64)
	default:
		return 0, fmt.Errorf("unexpected type %T", v)
	}
}

func toFloat64Param(v any) (float64, error) {
	switch x := v.(type) {
	case float32:
		return float64(x), nil
	case float64:
		return x, nil
	case int:
		return float64(x), nil
	case int64:
		return float64(x), nil
	case uint64:
		return float64(x), nil
	case json.Number:
		return strconv.ParseFloat(x.String(), 64)
	default:
		return 0, fmt.Errorf("unexpected type %T", v)
	}
}

func toTimeParam(v any, layout string) (string, error) {
	switch x := v.(type) {
	case string:
		return strings.TrimSpace(x), nil
	case time.Time:
		return x.UTC().Format(layout), nil
	default:
		return "", fmt.Errorf("unexpected type %T", v)
	}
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
		lim = limits[0].WithDefaults()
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
