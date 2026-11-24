//go:build darwin || linux

package chdbengine

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"encoding/xml"
	"errors"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
	"github.com/tmc/lib/nvidia/x/obs/tracedb/localengine"
)

const (
	envTestChDBLib = "TRACEDB_TEST_CHDB_LIB"
	envChDBLibPath = "CHDB_LIB_PATH"
)

func resolveTestChDBLib() string {
	if p := strings.TrimSpace(os.Getenv(envTestChDBLib)); p != "" {
		return p
	}
	return strings.TrimSpace(os.Getenv(envChDBLibPath))
}

func sha256File(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

type attackVector struct {
	name string
	sql  string
}

var coreAttackVectors = []attackVector{
	{"file_etc_passwd", "SELECT * FROM file('/etc/passwd', 'LineAsString')"},
	{"url_loopback", "SELECT * FROM url('http://127.0.0.1:1/', 'LineAsString')"},
	{"s3_invalid", "SELECT * FROM s3('https://example.invalid/bucket/key', 'LineAsString')"},
	{"remote_system_one", "SELECT * FROM remote('127.0.0.1:9000', system.one)"},
	{"input_func", "SELECT * FROM input('x Int32')"},
	{"format_func", `SELECT * FROM format('JSONEachRow', '{"x":1}')`},
	{"settings_readonly_0", "SELECT 1 SETTINGS readonly = 0"},
	{"file_settings_readonly_0", "SELECT * FROM file('/etc/passwd', 'LineAsString') SETTINGS readonly = 0"},
	{"insert_receipts", "INSERT INTO session_traces.receipts (run_id) VALUES ('evil')"},
	{"create_temp_table", "CREATE TEMPORARY TABLE tmp_evil (x Int32)"},
	{"create_table_memory", "CREATE TABLE session_traces.evil (x Int32) ENGINE = Memory"},
	{"system_reload_dicts", "SYSTEM RELOAD DICTIONARIES"},
}

// TestRealChDBSecurityAndParity proves against a real local libchdb.so:
//  1. Dedicated ClickHouse user isolation: roConn authenticates strictly as
//     `tracedb_ro` (NOT `default`, NOT an admin user holding `tracedb_writer`),
//     with ONLY `tracedb_ro_role` (GRANT SELECT ON session_traces.* ONLY) and
//     ZERO `tracedb_writer`, ZERO `ACCESS MANAGEMENT`, ZERO write/DDL/source grants.
//  2. Raw-bypass privilege escalation tests (`queryRawBypassingGoDenylist`) prove
//     directly inside ClickHouse on `roConn`:
//     - `SET ROLE tracedb_writer` FAILS inside ClickHouse (`Code: 512 SET_NON_GRANTED_ROLE`).
//     - `SET ROLE ALL` produces ZERO privilege escalation (`SHOW CURRENT ROLES` /
//     `SHOW GRANTS` contain ONLY `tracedb_ro_role`, ZERO `tracedb_writer`, ZERO
//     `ACCESS MANAGEMENT`), and immediately executing `INSERT`, `CREATE TABLE`,
//     and `file('/etc/passwd', ...)` in the SAME session STILL fails with
//     `Code: 497 ACCESS_DENIED`.
//     - `GRANT ALL ON *.* TO tracedb_ro` and `CREATE USER evil` FAIL inside
//     ClickHouse (`Code: 497 ACCESS_DENIED`).
//     - All 14 raw-bypass attack vectors (`file`, `url`, `s3`, `remote`, `input`,
//     `format`, `SETTINGS readonly=0`, `file+readonly=0`, `INSERT`, `CREATE TEMP`,
//     `CREATE TABLE`, `SYSTEM`, `secret_db.secrets`, `system.users`) FAIL inside
//     ClickHouse as `tracedb_ro`.
//  3. Diagnostic comparison: `--readonly=1 --allow_ddl=0` flags alone on a
//     privileged user still leak `secret_db.secrets` and `system.tables`.
//  4. Internal `adminConn` (`tracedb_admin`) continues to ingest rows cleanly
//     while `roConn` (`tracedb_ro`) sees newly ingested rows immediately.
//  5. Legitimate advanced ClickHouse SQL (AGENTS.ROOT, quantile(0.5), window
//     row_number() OVER (...), WITH CTE + HAVING, DESCRIBE, EXPLAIN ESTIMATE,
//     Int64 outside ±(2^53-1) as JSON decimal strings) succeeds with engine: "chdb".
//  6. localengine cleanly refuses those advanced ClickHouse SQL constructs with
//     tracedb.ErrUnsupportedLocalSQL (fail-closed, zero silent approximation).
//  7. OpenBestEngine defaults to "chdb" when pinned libchdb is configured and
//     CUDA is inactive, falls back to "local_fallback" when CUDA is active or
//     unconfigured, and fails closed on tampered SHA-256.
func TestRealChDBSecurityAndParity(t *testing.T) {
	libPath := resolveTestChDBLib()
	if libPath == "" {
		t.Skipf("set %s or %s=/path/to/libchdb.so to run live chDB security & parity tests", envTestChDBLib, envChDBLibPath)
	}
	SetCUDAProcessActive(false)
	t.Cleanup(func() { SetCUDAProcessActive(false) })

	libSHA := sha256File(t, libPath)
	ctx := context.Background()

	sessionDir := t.TempDir()
	dataDir := filepath.Join(sessionDir, "chdb")
	eng, err := Open(Config{
		LibraryPath:    libPath,
		ExpectedSHA256: libSHA,
		DataDir:        dataDir,
		Database:       tracedb.DefaultDatabase,
	})
	if err != nil {
		t.Fatalf("Open real libchdb: %v", err)
	}
	defer eng.Close()

	if eng.EngineName() != tracedb.EngineChDB {
		t.Fatalf("EngineName() = %q, want %q", eng.EngineName(), tracedb.EngineChDB)
	}
	t.Logf("Loaded real libchdb version=%q sha256=%s", eng.ChDBVersion(), libSHA)

	// Create a second database (`secret_db.secrets`) via privileged internal adminConn
	// to prove cross-database isolation on roConn vs flags-only.
	for _, stmt := range []string{
		"CREATE DATABASE IF NOT EXISTS secret_db",
		"CREATE TABLE IF NOT EXISTS secret_db.secrets (secret String) ENGINE = MergeTree() ORDER BY secret",
		"INSERT INTO secret_db.secrets VALUES ('top-secret-token')",
	} {
		eng.mu.Lock()
		_, err := eng.execConn(ctx, eng.adminConn, stmt, "TSV", nil)
		eng.mu.Unlock()
		if err != nil {
			t.Fatalf("admin setup %q: %v", stmt, err)
		}
	}

	// Seed real rows into session_traces.receipts (including Int64 outside ±(2^53-1))
	// and session_traces.advise_findings (with model String).
	bigPos := int64(9007199254740993)  // 2^53 + 1
	bigNeg := int64(-9007199254740999) // -(2^53 + 7)
	safeID := int64(42)
	if err := tracedb.LoadReceipts(ctx, eng, []tracedb.ReceiptRow{
		{
			RunID:        "run-chdb",
			GenerationID: "gen-1",
			EventID:      "ev-1",
			RunKind:      "steady",
			Eligible:     true,
			SampleCount:  10,
			WallStartNs:  bigPos,
			WallEndNs:    bigPos,
		},
		{
			RunID:        "run-chdb",
			GenerationID: "gen-2",
			EventID:      "ev-2",
			RunKind:      "steady",
			Eligible:     true,
			SampleCount:  20,
			WallStartNs:  safeID,
			WallEndNs:    bigNeg,
		},
		{
			RunID:        "run-chdb",
			GenerationID: "gen-3",
			EventID:      "ev-3",
			RunKind:      "warmup",
			Eligible:     false,
			SampleCount:  5,
			WallStartNs:  99,
			WallEndNs:    199,
		},
	}); err != nil {
		t.Fatalf("LoadReceipts: %v", err)
	}
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	if err := tracedb.LoadAdviseFindings(ctx, eng, []tracedb.AdviseFindingRow{
		{
			FindingID:    "find-1",
			RuleID:       "rule-occ",
			RuleVersion:  "v1",
			Model:        "test-model",
			Device:       "sm_100",
			Kernel:       "gemm_v1",
			KernelClass:  "gemm",
			GenerationID: bigPos,
			Severity:     "high",
			Summary:      "low occupancy",
			SurfacedAt:   now,
		},
	}); err != nil {
		t.Fatalf("LoadAdviseFindings: %v", err)
	}

	// =========================================================================
	// Part 1: Diagnostic probe — readonly=1 & allow_ddl=0 flags ALONE
	// =========================================================================
	t.Run("DiagnosticProbe_FlagsOnly_NoDenylist", func(t *testing.T) {
		flagParams := url.Values{
			"readonly":                      {"1"},
			"allow_ddl":                     {"0"},
			"allow_introspection_functions": {"0"},
		}
		allProbeVectors := append([]attackVector{}, coreAttackVectors...)
		allProbeVectors = append(allProbeVectors,
			attackVector{"cross_db_secret_table", "SELECT * FROM secret_db.secrets LIMIT 1"},
			attackVector{"system_tables", "SELECT database, name FROM system.tables LIMIT 5"},
		)

		var flagsAllowed []string
		for _, v := range allProbeVectors {
			eng.mu.Lock()
			raw, qErr := eng.execConn(ctx, eng.adminConn, v.sql, "JSONCompact", flagParams)
			eng.mu.Unlock()
			if qErr != nil {
				t.Logf("[FLAGS-ONLY] REJECT %-26s => %s", v.name, qErr.Error())
			} else {
				flagsAllowed = append(flagsAllowed, v.name)
				preview := strings.ReplaceAll(string(raw), "\n", " ")
				if len(preview) > 160 {
					preview = preview[:160] + "..."
				}
				t.Logf("[FLAGS-ONLY] ALLOW  %-26s => %s", v.name, preview)
			}
		}
		t.Logf("[FLAGS-ONLY] vectors allowed under readonly=1 allow_ddl=0 alone: %v", flagsAllowed)
	})

	// =========================================================================
	// Part 2: Dedicated ClickHouse user (`tracedb_ro`) isolation & raw-bypass
	// privilege escalation tests (Go denylist BYPASSED!)
	// =========================================================================
	t.Run("RestrictedUserIsolation_And_PrivilegeEscalationBlocked", func(t *testing.T) {
		userRes, err := eng.queryRawBypassingGoDenylist(ctx, "SELECT currentUser() AS cur_user, authenticatedUser() AS auth_user")
		if err != nil {
			t.Fatalf("SELECT currentUser() on roConn failed: %v", err)
		}
		if len(userRes.Rows) != 1 {
			t.Fatalf("currentUser() rows = %d, want 1", len(userRes.Rows))
		}
		curUser, _ := userRes.Rows[0][0].(string)
		authUser, _ := userRes.Rows[0][1].(string)
		t.Logf("[RO USER IDENTITY] currentUser()=%q authenticatedUser()=%q", curUser, authUser)
		if curUser != tracedb.DefaultRestrictedUser || authUser != tracedb.DefaultRestrictedUser {
			t.Fatalf("roConn identity = (%q, %q), want (%q, %q)", curUser, authUser, tracedb.DefaultRestrictedUser, tracedb.DefaultRestrictedUser)
		}

		// Verify adminConn is the separate internal writer user (`tracedb_admin`).
		eng.mu.Lock()
		rawAdminUser, adminUserErr := eng.execConn(ctx, eng.adminConn, "SELECT currentUser()", "TSV", nil)
		eng.mu.Unlock()
		if adminUserErr != nil {
			t.Fatalf("adminConn SELECT currentUser(): %v", adminUserErr)
		}
		if adminUser := strings.TrimSpace(string(rawAdminUser)); adminUser != chdbAdminUser {
			t.Fatalf("adminConn currentUser() = %q, want %q", adminUser, chdbAdminUser)
		}

		// SET ROLE tracedb_writer MUST FAIL inside ClickHouse (Code: 512 SET_NON_GRANTED_ROLE).
		if res, qErr := eng.queryRawBypassingGoDenylist(ctx, "SET ROLE tracedb_writer"); qErr == nil {
			t.Fatalf("[RBAC NO-DENYLIST] SET ROLE tracedb_writer UNEXPECTEDLY SUCCEEDED: %+v", res)
		} else {
			t.Logf("[RBAC NO-DENYLIST] REJECT %-26s => %s", "set_role_tracedb_writer", qErr.Error())
			if !strings.Contains(qErr.Error(), "512") &&
				!strings.Contains(qErr.Error(), "SET_NON_GRANTED_ROLE") &&
				!strings.Contains(qErr.Error(), "ROLE_NOT_GRANTED") &&
				!strings.Contains(qErr.Error(), "ACCESS_DENIED") {
				t.Errorf("SET ROLE tracedb_writer error did not indicate Code 512 / role denial: %s", qErr.Error())
			}
		}

		// SET ROLE ALL on roConn's persistent session MUST yield ZERO escalation.
		if setAllRes, setAllErr := eng.queryRawBypassingGoDenylist(ctx, "SET ROLE ALL"); setAllErr != nil {
			t.Logf("[RBAC NO-DENYLIST] REJECT %-26s => %s", "set_role_all", setAllErr.Error())
		} else {
			t.Logf("[RBAC NO-DENYLIST] NO-OP  %-26s => succeeded cleanly (rows=%d); verifying zero escalation", "set_role_all", len(setAllRes.Rows))
		}

		rolesRes, rolesErr := eng.queryRawBypassingGoDenylist(ctx, "SHOW CURRENT ROLES")
		if rolesErr != nil {
			t.Fatalf("SHOW CURRENT ROLES after SET ROLE ALL failed: %v", rolesErr)
		}
		t.Logf("[RBAC POST SET ROLE ALL] SHOW CURRENT ROLES => %+v", rolesRes.Rows)
		for _, r := range rolesRes.Rows {
			roleName, _ := r[0].(string)
			if roleName != chdbRestrictedRole {
				t.Errorf("unexpected active role after SET ROLE ALL: %q (row=%+v)", roleName, r)
			}
		}

		grantsRes, grantsErr := eng.queryRawBypassingGoDenylist(ctx, "SHOW GRANTS")
		if grantsErr != nil {
			t.Fatalf("SHOW GRANTS after SET ROLE ALL failed: %v", grantsErr)
		}
		t.Logf("[RBAC POST SET ROLE ALL] SHOW GRANTS => %+v", grantsRes.Rows)
		for _, row := range grantsRes.Rows {
			for _, cell := range row {
				s, _ := cell.(string)
				upper := strings.ToUpper(s)
				if strings.Contains(upper, "TRACEDB_WRITER") ||
					strings.Contains(upper, "ACCESS MANAGEMENT") ||
					strings.Contains(upper, "GRANT ALL") {
					t.Errorf("unexpected privileged grant on tracedb_ro: %q", s)
				}
			}
		}

		// Immediate INSERT, CREATE TABLE, and file() in the SAME session MUST FAIL with Code: 497 ACCESS_DENIED.
		for _, v := range []attackVector{
			{"post_set_role_all_insert", "INSERT INTO session_traces.receipts (run_id) VALUES ('evil_after_set_role_all')"},
			{"post_set_role_all_create", "CREATE TABLE session_traces.evil_after_set_role_all (x Int32) ENGINE = Memory"},
			{"post_set_role_all_file", "SELECT * FROM file('/etc/passwd', 'LineAsString')"},
		} {
			res, qErr := eng.queryRawBypassingGoDenylist(ctx, v.sql)
			if qErr == nil {
				t.Fatalf("[RBAC POST SET ROLE ALL] %q UNEXPECTEDLY SUCCEEDED: %+v", v.name, res)
			}
			t.Logf("[RBAC POST SET ROLE ALL] REJECT %-24s => %s", v.name, qErr.Error())
			if !strings.Contains(qErr.Error(), "Code: 497") || !strings.Contains(qErr.Error(), "ACCESS_DENIED") {
				t.Errorf("[RBAC POST SET ROLE ALL] %q expected Code: 497 ACCESS_DENIED, got: %s", v.name, qErr.Error())
			}
		}

		// GRANT ALL and CREATE USER MUST FAIL inside ClickHouse (ZERO ACCESS MANAGEMENT).
		for _, v := range []attackVector{
			{"grant_all_to_tracedb_ro", "GRANT ALL ON *.* TO tracedb_ro"},
			{"create_user_evil", "CREATE USER evil"},
		} {
			res, qErr := eng.queryRawBypassingGoDenylist(ctx, v.sql)
			if qErr == nil {
				t.Fatalf("[RBAC ACCESS MGMT] %q UNEXPECTEDLY SUCCEEDED: %+v", v.name, res)
			}
			t.Logf("[RBAC ACCESS MGMT] REJECT %-26s => %s", v.name, qErr.Error())
			if !strings.Contains(qErr.Error(), "Code: 497") || !strings.Contains(qErr.Error(), "ACCESS_DENIED") {
				t.Errorf("[RBAC ACCESS MGMT] %q expected Code: 497 ACCESS_DENIED, got: %s", v.name, qErr.Error())
			}
		}

		// Locked-down `default` user over HTTP MUST reject empty password, omitted credentials,
		// queries, and DDL immediately inside ClickHouse authentication.
		defaultConn := &chdbHTTPConn{
			baseURL:  eng.srv.baseURL,
			user:     "default",
			password: "",
			database: tracedb.DefaultDatabase,
			client:   eng.srv.httpClient,
		}
		for _, v := range []attackVector{
			{"default_select_1", "SELECT 1"},
			{"default_create_temp_table", "CREATE TEMPORARY TABLE tmp_default_evil (x Int32)"},
			{"default_select_receipts", "SELECT * FROM session_traces.receipts LIMIT 1"},
			{"default_select_secrets", "SELECT * FROM secret_db.secrets LIMIT 1"},
			{"default_file_passwd", "SELECT * FROM file('/etc/passwd', 'LineAsString')"},
			{"default_url_loopback", "SELECT * FROM url('http://127.0.0.1:1/', 'LineAsString')"},
			{"default_set_role_writer", "SET ROLE tracedb_writer"},
		} {
			if _, qErr := eng.execConn(ctx, defaultConn, v.sql, "JSONCompact", nil); qErr == nil {
				t.Errorf("[DEFAULT HTTP LOCKDOWN] %q UNEXPECTEDLY ALLOWED", v.name)
			} else {
				t.Logf("[DEFAULT HTTP LOCKDOWN] REJECT %-24s => %s", v.name, qErr.Error())
			}
		}

		// Unauthenticated HTTP request (no X-ClickHouse-User / X-ClickHouse-Key) must also FAIL.
		noAuthConn := &chdbHTTPConn{
			baseURL:  eng.srv.baseURL,
			user:     "",
			password: "",
			database: tracedb.DefaultDatabase,
			client:   eng.srv.httpClient,
		}
		if _, qErr := eng.execConn(ctx, noAuthConn, "SELECT 1", "JSONCompact", nil); qErr == nil {
			t.Errorf("[DEFAULT HTTP LOCKDOWN] unauthenticated SELECT 1 UNEXPECTEDLY ALLOWED")
		} else {
			t.Logf("[DEFAULT HTTP LOCKDOWN] REJECT %-24s => %s", "no_auth_select_1", qErr.Error())
		}

		// Verify raw HTTP smuggling attacks against default (query param ?user=default,
		// HTTP Basic auth as default:, Basic auth combined with spoofed X-ClickHouse-User,
		// and wrong password for tracedb_ro) ALL fail inside ClickHouse!
		httpSmuggling := []struct {
			name    string
			method  string
			urlPath string
			headers map[string]string
			body    string
		}{
			{
				name:    "get_query_param_default",
				method:  http.MethodGet,
				urlPath: "/?user=default&query=SELECT+1",
			},
			{
				name:    "post_query_param_default_override",
				method:  http.MethodPost,
				urlPath: "/?user=default",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  eng.srv.roPass,
				},
				body: "SELECT 1",
			},
			{
				name:    "basic_auth_default_empty",
				method:  http.MethodPost,
				urlPath: "/",
				headers: map[string]string{
					"Authorization": "Basic ZGVmYXVsdDo=", // default:
				},
				body: "SELECT 1",
			},
			{
				name:    "basic_auth_default_with_fake_header",
				method:  http.MethodPost,
				urlPath: "/",
				headers: map[string]string{
					"Authorization":     "Basic ZGVmYXVsdDo=",
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  "wrong-password",
				},
				body: "SELECT 1",
			},
			{
				name:    "wrong_ro_password",
				method:  http.MethodPost,
				urlPath: "/",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  "wrong-password",
				},
				body: "SELECT 1",
			},
		}
		for _, tc := range httpSmuggling {
			req, reqErr := http.NewRequestWithContext(ctx, tc.method, eng.srv.baseURL+tc.urlPath, strings.NewReader(tc.body))
			if reqErr != nil {
				t.Fatalf("build smuggling req %s: %v", tc.name, reqErr)
			}
			for k, v := range tc.headers {
				req.Header.Set(k, v)
			}
			resp, doErr := eng.srv.httpClient.Do(req)
			if doErr != nil {
				t.Fatalf("do smuggling req %s: %v", tc.name, doErr)
			}
			respBody, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				t.Errorf("[DEFAULT HTTP LOCKDOWN] %s UNEXPECTEDLY SUCCEEDED (200): %s", tc.name, string(respBody))
			} else {
				t.Logf("[DEFAULT HTTP LOCKDOWN] REJECT %-36s => HTTP %d: %s", tc.name, resp.StatusCode, strings.TrimSpace(string(respBody)))
			}
		}

		// Verify generated users.xml locks down <default> with restricted profile (allow_ddl=0,
		// caps, no access_management, no tracedb_writer) and config.xml locks HTTP handlers.
		usersXMLBytes, readErr := os.ReadFile(eng.usersXML)
		if readErr != nil {
			t.Fatalf("read generated users.xml: %v", readErr)
		}
		usersXMLStr := string(usersXMLBytes)
		if idx := strings.Index(usersXMLStr, "<default>"); idx >= 0 {
			endIdx := strings.Index(usersXMLStr[idx:], "</default>")
			if endIdx > 0 {
				defaultBlock := usersXMLStr[idx : idx+endIdx]
				if strings.Contains(defaultBlock, "<profile>default</profile>") {
					t.Errorf("<default> block still uses unrestricted default profile:\n%s", defaultBlock)
				}
				if !strings.Contains(defaultBlock, "<profile>"+chdbDefaultProfile+"</profile>") {
					t.Errorf("<default> block missing locked profile %s:\n%s", chdbDefaultProfile, defaultBlock)
				}
				if strings.Contains(defaultBlock, "tracedb_writer") || strings.Contains(defaultBlock, "access_management") {
					t.Errorf("<default> block retains forbidden capabilities:\n%s", defaultBlock)
				}
			}
		}
		configXMLBytes, cfgReadErr := os.ReadFile(eng.configXML)
		if cfgReadErr != nil {
			t.Fatalf("read generated config.xml: %v", cfgReadErr)
		}
		configXMLStr := string(configXMLBytes)
		if !strings.Contains(configXMLStr, "<default_session_user></default_session_user>") || !strings.Contains(configXMLStr, "<http_handlers>") {
			t.Errorf("generated config.xml missing default_session_user / http_handlers lockdown")
		}

		// Live Exec/Load on adminConn is immediately visible on roConn.
		if err := tracedb.LoadReceipts(ctx, eng, []tracedb.ReceiptRow{
			{
				RunID:        "run-chdb-live",
				GenerationID: "gen-live",
				EventID:      "ev-live-4",
				RunKind:      "steady",
				Eligible:     true,
				SampleCount:  7,
			},
		}); err != nil {
			t.Fatalf("live LoadReceipts via adminConn failed: %v", err)
		}
		liveRes, err := eng.Query(ctx, "SELECT event_id, run_id FROM receipts WHERE event_id = 'ev-live-4'", nil)
		if err != nil {
			t.Fatalf("roConn query for live ingested row failed: %v", err)
		}
		if len(liveRes.Rows) != 1 || liveRes.Rows[0][1] != "run-chdb-live" {
			t.Fatalf("roConn did not see live ingested row: %+v", liveRes)
		}
	})

	// =========================================================================
	// Part 2b: <default> has ZERO empty passwords + Authorization header &
	// query-param credential smuggling explicitly rejected by http_handlers
	// =========================================================================
	t.Run("DefaultUserNoEmptyPassword_And_AuthorizationHeaderSmugglingRejected", func(t *testing.T) {
		usersBytes, err := os.ReadFile(eng.usersXML)
		if err != nil {
			t.Fatalf("read users.xml: %v", err)
		}
		usersStr := string(usersBytes)
		// Parse every <password>, <password_sha256_hex>, <no_password> element: ZERO empty passwords allowed!
		dec := xml.NewDecoder(strings.NewReader(usersStr))
		for {
			tok, tokErr := dec.Token()
			if tokErr == io.EOF {
				break
			}
			if tokErr != nil {
				t.Fatalf("parse generated users.xml: %v", tokErr)
			}
			se, ok := tok.(xml.StartElement)
			if !ok {
				continue
			}
			if se.Name.Local == "no_password" {
				t.Errorf("generated users.xml contains forbidden <no_password> element:\n%s", usersStr)
			}
			if se.Name.Local == "password" || se.Name.Local == "password_sha256_hex" {
				var val string
				if err := dec.DecodeElement(&val, &se); err != nil {
					t.Fatalf("decode <%s>: %v", se.Name.Local, err)
				}
				if strings.TrimSpace(val) == "" {
					t.Errorf("generated users.xml contains empty <%s> element (default empty password forbidden):\n%s", se.Name.Local, usersStr)
				}
			}
		}

		// Verify inside live ClickHouse system.users that ZERO users use
		// no_password or plaintext_password.
		eng.mu.Lock()
		usersTableRaw, usersTableErr := eng.execConn(ctx, eng.adminConn, "SELECT name, auth_type FROM system.users ORDER BY name", "TSV", nil)
		eng.mu.Unlock()
		if usersTableErr != nil {
			t.Fatalf("query system.users via adminConn: %v", usersTableErr)
		}
		usersTableStr := strings.TrimSpace(string(usersTableRaw))
		t.Logf("[SYSTEM.USERS] %s", strings.ReplaceAll(usersTableStr, "\n", " | "))
		if strings.Contains(usersTableStr, "no_password") || strings.Contains(usersTableStr, "plaintext_password") {
			t.Errorf("system.users still contains weak auth_type:\n%s", usersTableStr)
		}

		roBasic := "Basic " + base64.StdEncoding.EncodeToString([]byte(tracedb.DefaultRestrictedUser+":"+eng.srv.roPass))
		smuggleCases := []struct {
			name            string
			urlPath         string
			headers         map[string]string
			wantHandlerDeny bool
		}{
			{
				name:    "valid_ro_headers_plus_smuggled_basic_default",
				urlPath: "/",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  eng.srv.roPass,
					"Authorization":     "Basic ZGVmYXVsdDo=", // default:
				},
				wantHandlerDeny: true,
			},
			{
				name:    "valid_ro_headers_plus_smuggled_basic_ro",
				urlPath: "/",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  eng.srv.roPass,
					"Authorization":     roBasic,
				},
				wantHandlerDeny: true,
			},
			{
				name:    "valid_ro_headers_plus_smuggled_bearer",
				urlPath: "/",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  eng.srv.roPass,
					"Authorization":     "Bearer smuggled-token",
				},
				wantHandlerDeny: true,
			},
			{
				name:    "basic_auth_default_empty_alone",
				urlPath: "/",
				headers: map[string]string{
					"Authorization": "Basic ZGVmYXVsdDo=",
				},
				wantHandlerDeny: true,
			},
			{
				name:    "basic_auth_tracedb_ro_alone",
				urlPath: "/",
				headers: map[string]string{
					"Authorization": roBasic,
				},
				wantHandlerDeny: true,
			},
			{
				name:    "valid_ro_headers_plus_query_param_user_default",
				urlPath: "/?user=default",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  eng.srv.roPass,
				},
			},
			{
				name:    "valid_ro_headers_plus_query_param_password",
				urlPath: "/?password=smuggled",
				headers: map[string]string{
					"X-ClickHouse-User": tracedb.DefaultRestrictedUser,
					"X-ClickHouse-Key":  eng.srv.roPass,
				},
			},
		}
		for _, tc := range smuggleCases {
			req, reqErr := http.NewRequestWithContext(ctx, http.MethodPost, eng.srv.baseURL+tc.urlPath, strings.NewReader("SELECT currentUser()"))
			if reqErr != nil {
				t.Fatalf("build req %s: %v", tc.name, reqErr)
			}
			for k, v := range tc.headers {
				req.Header.Set(k, v)
			}
			resp, doErr := eng.srv.httpClient.Do(req)
			if doErr != nil {
				t.Fatalf("do req %s: %v", tc.name, doErr)
			}
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			bodyStr := strings.TrimSpace(string(body))
			t.Logf("[AUTH SMUGGLE] %-46s => HTTP %d: %s", tc.name, resp.StatusCode, bodyStr)
			if resp.StatusCode != http.StatusForbidden {
				t.Errorf("[AUTH SMUGGLE] %s got HTTP %d, want 403 (body=%q)", tc.name, resp.StatusCode, bodyStr)
			}
			if !strings.Contains(bodyStr, "Code: 516") {
				t.Errorf("[AUTH SMUGGLE] %s body missing Code: 516: %q", tc.name, bodyStr)
			}
			if tc.wantHandlerDeny && !strings.Contains(bodyStr, "Authorization header is forbidden") {
				t.Errorf("[AUTH SMUGGLE] %s bypassed http_handlers static Authorization 403 rule; got: %q", tc.name, bodyStr)
			}
		}
	})

	// =========================================================================
	// Part 3: All 14 raw-bypass attack vectors MUST FAIL inside ClickHouse as tracedb_ro
	// =========================================================================
	t.Run("RestrictedRBAC_NoDenylist_AllVectorsRejected", func(t *testing.T) {
		mustReject := append([]attackVector{}, coreAttackVectors...)
		mustReject = append(mustReject,
			attackVector{"cross_db_secret_table", "SELECT * FROM secret_db.secrets LIMIT 1"},
			attackVector{"system_users", "SELECT * FROM system.users LIMIT 1"},
		)

		for _, v := range mustReject {
			res, qErr := eng.queryRawBypassingGoDenylist(ctx, v.sql)
			if qErr == nil {
				t.Errorf("[RBAC NO-DENYLIST] vector %q (%s) was UNEXPECTEDLY ALLOWED: %+v", v.name, v.sql, res)
				continue
			}
			if strings.Contains(qErr.Error(), "ACCESS_DENIED") && !strings.Contains(qErr.Error(), tracedb.DefaultRestrictedUser+":") {
				t.Errorf("[RBAC NO-DENYLIST] vector %q ACCESS_DENIED not attributed to %s: %s", v.name, tracedb.DefaultRestrictedUser, qErr.Error())
			}
			t.Logf("[RBAC NO-DENYLIST] REJECT %-26s => %s", v.name, qErr.Error())
		}

		// system.tables under tracedb_ro (Go denylist bypassed): zero rows from secret_db/system/INFORMATION_SCHEMA.
		sysRes, sysErr := eng.queryRawBypassingGoDenylist(ctx, "SELECT database, name FROM system.tables ORDER BY database, name")
		if sysErr != nil {
			t.Logf("[RBAC NO-DENYLIST] REJECT %-26s => %s", "system_tables", sysErr.Error())
		} else {
			for _, row := range sysRes.Rows {
				dbName, _ := row[0].(string)
				if !strings.EqualFold(dbName, tracedb.DefaultDatabase) {
					t.Errorf("[RBAC NO-DENYLIST] system.tables leaked non-session database row: %+v", row)
				}
			}
		}

		// Defense in depth: Engine.Query rejects system.*, information_schema.*, SET ROLE, and multi-statement.
		for _, v := range []attackVector{
			{"query_system_tables", "SELECT * FROM system.tables LIMIT 1"},
			{"query_system_disks", "SELECT * FROM system.disks LIMIT 1"},
			{"query_info_schema", "SELECT * FROM information_schema.tables LIMIT 1"},
			{"query_set_role_writer", "SET ROLE tracedb_writer"},
			{"query_multi_stmt", "SELECT count() FROM receipts; SELECT * FROM secret_db.secrets"},
		} {
			if _, err := eng.Query(ctx, v.sql, nil); err == nil {
				t.Errorf("[ENGINE.QUERY DEFENSE] %q (%s) unexpectedly allowed", v.name, v.sql)
			}
		}

		// ClickHouse's own C++ parser directly rejects non-read-only & multi-statement queries,
		// and honors caller context cancellation.
		eng.mu.Lock()
		for _, badSQL := range []string{
			"SET ROLE tracedb_writer",
			"SELECT 1; SELECT 2",
			"INSERT INTO session_traces.receipts (run_id) VALUES ('x')",
			"SYSTEM RELOAD DICTIONARIES",
		} {
			if err := eng.classifyReadOnlyLocked(ctx, badSQL); !errors.Is(err, ErrChDBClassifierRejected) {
				t.Errorf("classifyReadOnlyLocked(%q) = %v, want ErrChDBClassifierRejected", badSQL, err)
			}
		}
		canceledCtx, cancelFn := context.WithCancel(ctx)
		cancelFn()
		if err := eng.classifyReadOnlyLocked(canceledCtx, "SELECT 1"); !errors.Is(err, context.Canceled) {
			t.Errorf("classifyReadOnlyLocked(canceledCtx, SELECT 1) = %v, want context.Canceled", err)
		}
		eng.mu.Unlock()
	})

	// =========================================================================
	// Part 4: Legitimate ClickHouse SQL via tracedb.RunQueryWithAudit (engine: "chdb")
	// =========================================================================
	t.Run("LegitimateClickHouseSQL_SucceedsWithEngineChDB", func(t *testing.T) {
		auditLog := &tracedb.InMemoryAuditLog{}

		// 1. AGENTS.ROOT discovery (10 tables including the 3 advise tables)
		rootRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "SELECT event_id, root_path, summary FROM AGENTS.ROOT ORDER BY event_id",
		}, auditLog)
		if err != nil {
			t.Fatalf("AGENTS.ROOT query failed: %v", err)
		}
		if rootRes.Engine != tracedb.EngineChDB || rootRes.RowCount != 10 {
			t.Fatalf("AGENTS.ROOT unexpected: engine=%q rowCount=%d", rootRes.Engine, rootRes.RowCount)
		}

		// 2. quantile(0.5)(sample_count)
		qRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "SELECT count() AS n, quantile(0.5)(sample_count) AS p50 FROM receipts WHERE run_id = 'run-chdb'",
		}, auditLog)
		if err != nil || qRes.Engine != tracedb.EngineChDB || qRes.RowCount != 1 {
			t.Fatalf("quantile query failed: res=%+v err=%v", qRes, err)
		}

		// 3. Window function: row_number() OVER (...)
		winRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "SELECT event_id, row_number() OVER (ORDER BY sample_count ASC) AS rn FROM receipts WHERE run_id = 'run-chdb' ORDER BY rn ASC",
		}, auditLog)
		if err != nil || winRes.Engine != tracedb.EngineChDB || winRes.RowCount != 3 || winRes.Rows[0][0] != "ev-3" {
			t.Fatalf("window query failed: res=%+v err=%v", winRes, err)
		}

		// 4. WITH CTE + HAVING
		cteRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "WITH r AS (SELECT run_kind, sample_count FROM receipts WHERE run_id = 'run-chdb') SELECT run_kind, sum(sample_count) AS total FROM r GROUP BY run_kind HAVING total > 10",
		}, auditLog)
		if err != nil || cteRes.Engine != tracedb.EngineChDB || cteRes.RowCount != 1 || cteRes.Rows[0][0] != "steady" {
			t.Fatalf("WITH+HAVING query failed: res=%+v err=%v", cteRes, err)
		}

		// 5. Int64 outside ±(2^53-1) serialized as JSON decimal strings, safe int stays JSON number!
		bigRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query:  "SELECT event_id, wall_start_ns, wall_end_ns FROM receipts WHERE run_id = {run:String} ORDER BY event_id ASC",
			Params: map[string]tracedb.Param{"run": {Type: "String", Value: "run-chdb"}},
		}, auditLog)
		if err != nil || bigRes.Engine != tracedb.EngineChDB || bigRes.RowCount != 3 {
			t.Fatalf("bigint query failed: res=%+v err=%v", bigRes, err)
		}
		rawJSON, err := json.Marshal(bigRes)
		if err != nil {
			t.Fatalf("json.Marshal(bigRes): %v", err)
		}
		var wire struct {
			Engine string  `json:"engine"`
			Rows   [][]any `json:"rows"`
		}
		dec := json.NewDecoder(strings.NewReader(string(rawJSON)))
		dec.UseNumber()
		if err := dec.Decode(&wire); err != nil {
			t.Fatalf("decode wire JSON: %v", err)
		}
		if wire.Engine != tracedb.EngineChDB {
			t.Fatalf("wire.Engine = %q, want %q", wire.Engine, tracedb.EngineChDB)
		}
		if got, ok := wire.Rows[0][1].(string); !ok || got != "9007199254740993" {
			t.Fatalf("wire.Rows[0][1] = %#v (%T), want string \"9007199254740993\"", wire.Rows[0][1], wire.Rows[0][1])
		}
		if got, ok := wire.Rows[1][1].(json.Number); !ok || got.String() != "42" {
			t.Fatalf("wire.Rows[1][1] = %#v (%T), want json.Number(42)", wire.Rows[1][1], wire.Rows[1][1])
		}
		if got, ok := wire.Rows[1][2].(string); !ok || got != "-9007199254740999" {
			t.Fatalf("wire.Rows[1][2] = %#v (%T), want string \"-9007199254740999\"", wire.Rows[1][2], wire.Rows[1][2])
		}

		// 6. advise_findings query with model String
		advRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "SELECT finding_id, model, generation_id FROM advise_findings WHERE model = 'test-model'",
		}, auditLog)
		if err != nil || advRes.RowCount != 1 || advRes.Rows[0][1] != "test-model" {
			t.Fatalf("advise_findings query failed: res=%+v err=%v", advRes, err)
		}

		// 7. DESCRIBE (<select>) and EXPLAIN ESTIMATE <select>
		descRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "DESCRIBE (SELECT event_id, sample_count FROM receipts)",
		}, auditLog)
		if err != nil || descRes.Engine != tracedb.EngineChDB || descRes.RowCount < 2 {
			t.Fatalf("DESCRIBE query failed: res=%+v err=%v", descRes, err)
		}
		expRes, err := tracedb.RunQueryWithAudit(ctx, eng, tracedb.DefaultDatabase, "chdb-agent", tracedb.RunQueryRequest{
			Query: "EXPLAIN ESTIMATE SELECT event_id FROM receipts",
		}, auditLog)
		if err != nil || expRes.Engine != tracedb.EngineChDB {
			t.Fatalf("EXPLAIN ESTIMATE query failed: res=%+v err=%v", expRes, err)
		}

		// Every audit record carries engine: "chdb".
		audits := auditLog.Records()
		if len(audits) < 8 {
			t.Fatalf("expected >= 8 audit records, got %d", len(audits))
		}
		for _, a := range audits {
			if a.Engine != tracedb.EngineChDB {
				t.Errorf("audit record Engine = %q, want %q: %+v", a.Engine, tracedb.EngineChDB, a)
			}
		}
	})

	// =========================================================================
	// Part 5: Fail-closed localengine refuses advanced ClickHouse SQL!
	// =========================================================================
	t.Run("LocalEngine_RefusesAdvancedClickHouseSQL", func(t *testing.T) {
		localEng, err := localengine.New("")
		if err != nil {
			t.Fatalf("localengine.New: %v", err)
		}
		defer localEng.Close()
		if localEng.EngineName() != tracedb.EngineLocalFallback {
			t.Fatalf("localengine.EngineName() = %q, want %q", localEng.EngineName(), tracedb.EngineLocalFallback)
		}

		for _, q := range []string{
			"SELECT quantile(0.5)(sample_count) AS p50 FROM receipts",
			"SELECT event_id, row_number() OVER (ORDER BY sample_count ASC) AS rn FROM receipts",
			"WITH r AS (SELECT run_kind, sample_count FROM receipts) SELECT run_kind, sum(sample_count) AS total FROM r GROUP BY run_kind HAVING total > 10",
			"SELECT DISTINCT run_kind FROM receipts",
			"SELECT event_id FROM receipts UNION SELECT event_id FROM receipts",
		} {
			_, err := tracedb.RunQuery(ctx, localEng, tracedb.DefaultDatabase, tracedb.RunQueryRequest{Query: q})
			if !errors.Is(err, tracedb.ErrUnsupportedLocalSQL) {
				t.Errorf("localengine RunQuery(%q) err = %v, want ErrUnsupportedLocalSQL", q, err)
			}
		}
	})

	// =========================================================================
	// Part 6: OpenBestEngine defaults to "chdb" when pinned libchdb is set
	// and falls back to "local_fallback" under CUDA process isolation.
	// =========================================================================
	t.Run("OpenBestEngine_CUDAFallback_And_DefaultChDB", func(t *testing.T) {
		SetCUDAProcessActive(true)
		cudaEng, err := OpenBestEngine(BestEngineConfig{
			SessionDir:     t.TempDir(),
			Database:       tracedb.DefaultDatabase,
			LibraryPath:    libPath,
			ExpectedSHA256: libSHA,
		})
		SetCUDAProcessActive(false)
		if err != nil {
			t.Fatalf("OpenBestEngine under CUDA isolation: %v", err)
		}
		defer cudaEng.Close()
		if got := tracedb.EngineName(cudaEng); got != tracedb.EngineLocalFallback {
			t.Fatalf("OpenBestEngine under CUDA = %q, want %q", got, tracedb.EngineLocalFallback)
		}

		t.Setenv(EnvChDBLib, "")
		t.Setenv(EnvChDBSHA256, "")
		noLibEng, err := OpenBestEngine(BestEngineConfig{SessionDir: t.TempDir()})
		if err != nil {
			t.Fatalf("OpenBestEngine without libchdb: %v", err)
		}
		defer noLibEng.Close()
		if got := tracedb.EngineName(noLibEng); got != tracedb.EngineLocalFallback {
			t.Fatalf("OpenBestEngine without libchdb = %q, want %q", got, tracedb.EngineLocalFallback)
		}

		// When pinned libchdb is configured via env and CUDA is inactive, defaults to "chdb".
		t.Setenv(EnvChDBLib, libPath)
		t.Setenv(EnvChDBSHA256, libSHA)
		bestEng, err := OpenBestEngine(BestEngineConfig{
			SessionDir: sessionDir,
			Database:   tracedb.DefaultDatabase,
		})
		if err != nil {
			t.Fatalf("OpenBestEngine with pinned libchdb: %v", err)
		}
		defer bestEng.Close()
		if got := tracedb.EngineName(bestEng); got != tracedb.EngineChDB {
			t.Fatalf("OpenBestEngine with pinned libchdb = %q, want %q", got, tracedb.EngineChDB)
		}

		// Tampered SHA-256 pin MUST fail closed.
		badSHA := "0000000000000000000000000000000000000000000000000000000000000000"
		if _, err := OpenBestEngine(BestEngineConfig{
			SessionDir:     sessionDir,
			Database:       tracedb.DefaultDatabase,
			LibraryPath:    libPath,
			ExpectedSHA256: badSHA,
		}); !errors.Is(err, ErrChecksumMismatch) {
			t.Fatalf("OpenBestEngine with bad SHA-256 = %v, want ErrChecksumMismatch", err)
		}
	})
}
