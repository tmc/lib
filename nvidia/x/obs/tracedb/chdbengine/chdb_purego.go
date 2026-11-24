//go:build darwin || linux

// Package chdbengine provides an isolated, zero-cgo purego adapter for libchdb
// (in-process ClickHouse) with pinned SHA-256 library verification, dedicated
// restricted ClickHouse RBAC user isolation (`tracedb_ro`), ClickHouse C++
// AST classification, and a hard CUDA process isolation guard.
//
// Security & Process Isolation:
//   - libchdb must NEVER be loaded into a process that also runs CUDA. Open
//     refuses to dlopen libchdb whenever SetCUDAProcessActive(true) or
//     TRACEDB_CUDA_ACTIVE=1 is set. chDB signal handlers are disabled via
//     chdb_set_signal_handlers_enabled(0) prior to booting ClickHouse.
//   - libchdb must be provided as a local regular file pinned by expected
//     SHA-256; network URLs and remote installers are strictly forbidden.
//   - Builds stay CGO_ENABLED=0 using github.com/ebitengine/purego.
//   - All agent queries run on a dedicated restricted ClickHouse connection
//     authenticated as user `tracedb_ro` (NOT `default`, NOT an admin user),
//     granted ONLY role `tracedb_ro_role` (GRANT SELECT ON <session_db>.* ONLY;
//     ZERO `tracedb_writer`, ZERO `ACCESS MANAGEMENT`, ZERO external sources
//     FILE/URL/S3/REMOTE/HDFS/MYSQL/POSTGRES/JDBC/ODBC, ZERO CREATE TEMPORARY
//     TABLE/INSERT/DDL/SYSTEM grants) with profile `tracedb_ro_profile` locking
//     readonly=1, allow_ddl=0, allow_introspection_functions=0,
//     allow_python_table_function=0, and strict execution/memory/row/byte caps.
//   - Internal schema setup and Exec/ingestion run exclusively on a separate
//     internal connection authenticated as `tracedb_admin` (role `tracedb_writer`),
//     which is never exposed to agent query paths.
package chdbengine

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
	"unsafe"

	"github.com/ebitengine/purego"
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

	chdbAdminUser         = "tracedb_admin"
	chdbBootAuthServer    = "tracedb_boot_auth"
	chdbRestrictedRole    = "tracedb_ro_role"
	chdbWriterRole        = "tracedb_writer"
	chdbRestrictedProfile = "tracedb_ro_profile"
	chdbDefaultProfile    = "tracedb_default_profile"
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
)

var cudaProcessActive atomic.Bool

// SetCUDAProcessActive marks whether the current OS process uses CUDA.
// Once true, Open refuses to dlopen libchdb with [ErrCUDAProcessIsolation].
func SetCUDAProcessActive(active bool) {
	cudaProcessActive.Store(active)
}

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
	// LibraryPath is the local path to libchdb.so or libchdb.dylib.
	LibraryPath string

	// ExpectedSHA256 is the required 64-char hex SHA-256 digest of LibraryPath.
	ExpectedSHA256 string

	// Version is an optional human-readable pinned chDB version label.
	Version string

	// DataDir is the directory storing the local MergeTree database.
	// If empty, a private temporary directory is created and removed on Close.
	DataDir string

	// Database is the session database name (defaults to tracedb.DefaultDatabase).
	Database string

	// Limits bounds query execution time, memory, rows, and output bytes.
	Limits tracedb.QueryLimits
}

// BestEngineConfig configures [OpenBestEngine], defaulting to pinned libchdb
// whenever configured and CUDA process isolation does not forbid it.
type BestEngineConfig struct {
	SessionDir     string
	Database       string
	LibraryPath    string
	ExpectedSHA256 string
	Limits         tracedb.QueryLimits
}

// OpenBestEngine selects the best available [tracedb.Engine]:
//   - Whenever a pinned libchdb (via cfg or TRACEDB_CHDB_LIB / TRACEDB_CHDB_SHA256)
//     is configured AND CUDA is not active in the process, it opens chdbengine
//     (EngineName() == "chdb").
//   - Falls back to fail-closed localengine (EngineName() == "local_fallback")
//     ONLY when no pinned libchdb is configured OR when CUDA process isolation
//     forbids loading libchdb in this process.
//   - If a libchdb path is explicitly configured with a missing/mismatched
//     SHA-256 or broken library (and CUDA is inactive), OpenBestEngine fails
//     closed by returning the verification/open error.
func OpenBestEngine(cfg BestEngineConfig) (tracedb.Engine, error) {
	if strings.TrimSpace(cfg.Database) == "" {
		cfg.Database = tracedb.DefaultDatabase
	}
	cfg.Limits = cfg.Limits.WithDefaults()

	libPath := strings.TrimSpace(cfg.LibraryPath)
	if libPath == "" {
		libPath = strings.TrimSpace(os.Getenv(EnvChDBLib))
	}
	sha := strings.TrimSpace(cfg.ExpectedSHA256)
	if sha == "" {
		sha = strings.TrimSpace(os.Getenv(EnvChDBSHA256))
	}

	if libPath != "" && !IsCUDAProcessActive() {
		dataDir := ""
		if strings.TrimSpace(cfg.SessionDir) != "" {
			dataDir = filepath.Join(cfg.SessionDir, "chdb")
		}
		return Open(Config{
			LibraryPath:    libPath,
			ExpectedSHA256: sha,
			DataDir:        dataDir,
			Database:       cfg.Database,
			Limits:         cfg.Limits,
		})
	}
	return localengine.Open(cfg.SessionDir, cfg.Database)
}

// VerifyPinnedLibrary validates that path is a local regular file whose SHA-256
// matches expectedSHA256 in constant time. Network URLs and missing pins are
// unconditionally rejected.
func VerifyPinnedLibrary(path, expectedSHA256 string) (string, error) {
	p := strings.TrimSpace(path)
	if p == "" {
		return "", fmt.Errorf("%w: library path is required", ErrInvalidConfig)
	}
	lower := strings.ToLower(p)
	if strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") || strings.HasPrefix(lower, "ftp://") {
		return "", fmt.Errorf("%w: remote library URLs are forbidden; install a locally pinned libchdb binary", ErrInvalidConfig)
	}
	expected := strings.ToLower(strings.TrimSpace(expectedSHA256))
	if len(expected) != 64 {
		return "", fmt.Errorf("%w: expected_sha256 must be a 64-character hex digest", ErrInvalidConfig)
	}
	if _, err := hex.DecodeString(expected); err != nil {
		return "", fmt.Errorf("%w: invalid expected_sha256 hex: %v", ErrInvalidConfig, err)
	}

	absPath, err := filepath.Abs(p)
	if err != nil {
		return "", fmt.Errorf("%w: %v", ErrInvalidConfig, err)
	}
	fi, err := os.Stat(absPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("%w: %s", ErrLibraryNotFound, absPath)
		}
		return "", err
	}
	if !fi.Mode().IsRegular() {
		return "", fmt.Errorf("%w: %s is not a regular file", ErrInvalidConfig, absPath)
	}

	f, err := os.Open(absPath)
	if err != nil {
		return "", err
	}
	defer f.Close()

	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("chdbengine: hash %s: %w", absPath, err)
	}
	actual := hex.EncodeToString(h.Sum(nil))
	if subtle.ConstantTimeCompare([]byte(actual), []byte(expected)) != 1 {
		return actual, fmt.Errorf("%w: got %s, want %s", ErrChecksumMismatch, actual, expected)
	}
	return actual, nil
}

// chdbABI holds registered purego C ABI function pointers for a loaded libchdb.
// libchdb is kept loaded for the lifetime of the process (never dlclose'd
// mid-process) to avoid C++ static teardown races.
type chdbABI struct {
	handle                   uintptr
	version                  func() *byte
	setSignalHandlersEnabled func(enabled int32)
	queryCmdline             func(argc int32, argv **byte) uintptr
	destroyQueryResult       func(res uintptr)
	resultBuffer             func(res uintptr) *byte
	resultLength             func(res uintptr) uintptr
	resultError              func(res uintptr) *byte
}

var (
	abiMu    sync.Mutex
	abiCache = make(map[string]*chdbABI)
)

func loadChDBABI(absPath string) (*chdbABI, error) {
	abiMu.Lock()
	defer abiMu.Unlock()
	if cached, ok := abiCache[absPath]; ok {
		return cached, nil
	}

	handle, err := purego.Dlopen(absPath, purego.RTLD_LAZY|purego.RTLD_LOCAL)
	if err != nil {
		return nil, fmt.Errorf("chdbengine: purego dlopen %s: %w", absPath, err)
	}

	required := []string{
		"chdb_set_signal_handlers_enabled",
		"chdb_query_cmdline",
		"chdb_destroy_query_result",
		"chdb_result_buffer",
		"chdb_result_length",
		"chdb_result_error",
	}
	for _, sym := range required {
		if _, err := purego.Dlsym(handle, sym); err != nil {
			_ = purego.Dlclose(handle)
			return nil, fmt.Errorf("%w: %s: %v", ErrSymbolMissing, sym, err)
		}
	}

	abi := &chdbABI{handle: handle}
	purego.RegisterLibFunc(&abi.setSignalHandlersEnabled, handle, "chdb_set_signal_handlers_enabled")
	purego.RegisterLibFunc(&abi.queryCmdline, handle, "chdb_query_cmdline")
	purego.RegisterLibFunc(&abi.destroyQueryResult, handle, "chdb_destroy_query_result")
	purego.RegisterLibFunc(&abi.resultBuffer, handle, "chdb_result_buffer")
	purego.RegisterLibFunc(&abi.resultLength, handle, "chdb_result_length")
	purego.RegisterLibFunc(&abi.resultError, handle, "chdb_result_error")

	if _, err := purego.Dlsym(handle, "chdb_version"); err == nil {
		purego.RegisterLibFunc(&abi.version, handle, "chdb_version")
	}
	// Disable chDB signal handlers before any ClickHouse boot so host runtime
	// signal dispositions stay untouched (fail-closed: symbol is required above).
	abi.setSignalHandlersEnabled(0)

	abiCache[absPath] = abi
	return abi, nil
}

// chdbHTTPConn represents an authenticated loopback ClickHouse HTTP connection
// bound to a specific ClickHouse RBAC user (either internal `tracedb_admin` or
// restricted `tracedb_ro`).
type chdbHTTPConn struct {
	baseURL  string
	user     string
	password string
	database string
	client   *http.Client
}

// chdbLocalServer owns the in-process libchdb LocalServer HTTP instance for one
// storage path. ClickHouse's Poco::Util::Application permits one live instance
// per process, so multiple Engine handles opened against the same dbPath share
// a reference-counted chdbLocalServer and shut it down cleanly when refs reaches 0.
type chdbLocalServer struct {
	dbPath      string
	database    string
	limits      tracedb.QueryLimits
	dataDir     string
	configXML   string
	usersXML    string
	baseURL     string
	adminPass   string
	roPass      string
	holdSrv     *http.Server
	stopHoldCh  chan struct{}
	stopOnce    sync.Once
	doneCh      chan error
	httpClient  *http.Client
	refs        int
	ownsTempDir bool
}

var (
	serverMu     sync.Mutex
	activeServer *chdbLocalServer
)

func acquireLocalServer(abi *chdbABI, dataDir, dbPath, db string, limits tracedb.QueryLimits, ownsTemp bool) (*chdbLocalServer, error) {
	limits = limits.WithDefaults()

	serverMu.Lock()
	defer serverMu.Unlock()

	if activeServer != nil {
		if activeServer.dbPath == dbPath && activeServer.database == db && activeServer.limits == limits {
			activeServer.refs++
			return activeServer, nil
		}
		return nil, fmt.Errorf(
			"chdbengine: in-process chDB already active for path=%q db=%q limits=%+v; close existing engine before opening path=%q db=%q limits=%+v",
			activeServer.dbPath, activeServer.database, activeServer.limits, dbPath, db, limits,
		)
	}

	cfgDir := filepath.Join(dataDir, "conf")
	for _, d := range []string{dbPath, cfgDir, filepath.Join(dataDir, "tmp"), filepath.Join(dataDir, "user_files")} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			return nil, fmt.Errorf("chdbengine: mkdir %s: %w", d, err)
		}
	}

	// Internal loopback keepalive hold + one-shot bootstrap HTTP auth server.
	// Both endpoints require separate 128-bit random URL path tokens:
	//   - /<authToken>: authorizes ClickHouse LocalServer's single internal
	//     bootstrap session for <default> BEFORE SYSTEM START LISTEN HTTP opens
	//     the HTTP port, then atomically latches closed forever (403) so
	//     <default> has ZERO empty password in users.xml and can NEVER
	//     authenticate over HTTP.
	//   - /<holdToken>: keeps LocalServer alive serving HTTP queries with zero
	//     busy-wait and exits cleanly on Close() when stopHoldCh closes.
	holdLn, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("chdbengine: listen keepalive hold: %w", err)
	}
	holdToken, err := randomHex(16)
	if err != nil {
		_ = holdLn.Close()
		return nil, fmt.Errorf("chdbengine: generate hold token: %w", err)
	}
	authToken, err := randomHex(16)
	if err != nil {
		_ = holdLn.Close()
		return nil, fmt.Errorf("chdbengine: generate boot auth token: %w", err)
	}
	holdURL := fmt.Sprintf("http://%s/%s", holdLn.Addr().String(), holdToken)
	authURL := fmt.Sprintf("http://%s/%s", holdLn.Addr().String(), authToken)
	stopHoldCh := make(chan struct{})
	var bootAuthConsumed atomic.Bool
	holdSrv := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/" + authToken:
				if bootAuthConsumed.CompareAndSwap(false, true) {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write([]byte("{}"))
					return
				}
				w.WriteHeader(http.StatusForbidden)
				return
			case "/" + holdToken:
				w.Header().Set("Content-Type", "text/plain")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("ready\n"))
				if fl, ok := w.(http.Flusher); ok {
					fl.Flush()
				}
				<-stopHoldCh
			default:
				http.NotFound(w, r)
			}
		}),
	}
	go func() { _ = holdSrv.Serve(holdLn) }()

	cleanupHold := func() {
		bootAuthConsumed.Store(true)
		select {
		case <-stopHoldCh:
		default:
			close(stopHoldCh)
		}
		_ = holdSrv.Close()
	}

	adminPass, err := randomHex(24)
	if err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: generate admin secret: %w", err)
	}
	roPass, err := randomHex(24)
	if err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: generate ro secret: %w", err)
	}
	port, err := pickFreeLoopbackPort()
	if err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: pick loopback port: %w", err)
	}

	usersXMLPath := filepath.Join(cfgDir, "users.xml")
	configXMLPath := filepath.Join(cfgDir, "config.xml")
	usersXMLContent, err := renderUsersXML(db, limits, holdURL, sha256Hex(adminPass), sha256Hex(roPass))
	if err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: render users.xml: %w", err)
	}
	configXMLContent, err := renderConfigXML(dbPath, dataDir, usersXMLPath, authURL)
	if err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: render config.xml: %w", err)
	}
	if err := os.WriteFile(usersXMLPath, []byte(usersXMLContent), 0o600); err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: write users.xml: %w", err)
	}
	if err := os.WriteFile(configXMLPath, []byte(configXMLContent), 0o600); err != nil {
		cleanupHold()
		return nil, fmt.Errorf("chdbengine: write config.xml: %w", err)
	}

	doneCh := make(chan error, 1)
	args := []string{
		"clickhouse",
		"--config-file=" + configXMLPath,
		"--path=" + dbPath,
		"--listen_host=127.0.0.1",
		fmt.Sprintf("--http_port=%d", port),
		fmt.Sprintf("--query=SYSTEM START LISTEN HTTP; SELECT * FROM url('%s', 'LineAsString')", holdURL),
	}
	go func() {
		_, runErr := execCmdlineABI(abi, args)
		doneCh <- runErr
	}()

	// Use DisableKeepAlives so LocalServer::cleanup() never waits on idle client
	// sockets during shutdown.
	httpClient := &http.Client{
		Transport: &http.Transport{
			DisableKeepAlives: true,
		},
	}
	baseURL := fmt.Sprintf("http://127.0.0.1:%d", port)

	deadline := time.Now().Add(10 * time.Second)
	ready := false
	for time.Now().Before(deadline) {
		select {
		case bootErr := <-doneCh:
			cleanupHold()
			if bootErr != nil {
				return nil, fmt.Errorf("chdbengine: in-process chDB exited during startup: %w", bootErr)
			}
			return nil, errors.New("chdbengine: in-process chDB exited unexpectedly during startup")
		default:
		}
		resp, pingErr := httpClient.Get(baseURL + "/ping")
		if pingErr == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				ready = true
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !ready {
		cleanupHold()
		select {
		case <-doneCh:
		case <-time.After(3 * time.Second):
		}
		return nil, errors.New("chdbengine: timed out waiting for in-process chDB HTTP listener")
	}

	// Ensure the one-shot bootstrap auth latch is closed before returning.
	bootAuthConsumed.Store(true)

	stopAndWait := func() {
		cleanupHold()
		select {
		case <-doneCh:
		case <-time.After(3 * time.Second):
		}
	}
	adminExec := func(sql string) (string, error) {
		req, reqErr := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/?default_format=TSV", strings.NewReader(sql))
		if reqErr != nil {
			return "", reqErr
		}
		req.Header.Set("X-ClickHouse-User", chdbAdminUser)
		req.Header.Set("X-ClickHouse-Key", adminPass)
		resp, doErr := httpClient.Do(req)
		if doErr != nil {
			return "", doErr
		}
		body, readErr := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if readErr != nil {
			return "", readErr
		}
		if resp.StatusCode != http.StatusOK {
			return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
		}
		return strings.TrimSpace(string(body)), nil
	}
	// Self-verify fail-closed inside ClickHouse AccessControl that ZERO users
	// have no_password or plaintext_password credentials.
	weakAuthCount, err := adminExec("SELECT count() FROM system.users WHERE has(auth_type, 'no_password') OR has(auth_type, 'plaintext_password')")
	if err != nil {
		stopAndWait()
		return nil, fmt.Errorf("chdbengine: verify zero empty/plaintext password users: %w", err)
	}
	if weakAuthCount != "0" {
		usersDump, _ := adminExec("SELECT name, storage, auth_type FROM system.users")
		stopAndWait()
		return nil, fmt.Errorf("chdbengine: security check failed: found %s user(s) with no_password/plaintext_password (users=%q)", weakAuthCount, usersDump)
	}

	// Self-verify fail-closed that `default` with empty password is rejected
	// over HTTP before returning the server handle.
	verifyReq, err := http.NewRequestWithContext(context.Background(), http.MethodPost, baseURL+"/?default_format=TSV", strings.NewReader("SELECT 1"))
	if err != nil {
		stopAndWait()
		return nil, fmt.Errorf("chdbengine: build default-lockdown check: %w", err)
	}
	verifyReq.Header.Set("X-ClickHouse-User", "default")
	verifyReq.Header.Set("X-ClickHouse-Key", "")
	verifyResp, err := httpClient.Do(verifyReq)
	if err != nil {
		stopAndWait()
		return nil, fmt.Errorf("chdbengine: default-lockdown check request failed: %w", err)
	}
	_, _ = io.Copy(io.Discard, verifyResp.Body)
	_ = verifyResp.Body.Close()
	if verifyResp.StatusCode == http.StatusOK {
		stopAndWait()
		return nil, errors.New("chdbengine: security check failed: default user accepted empty password over HTTP")
	}

	srv := &chdbLocalServer{
		dbPath:      dbPath,
		database:    db,
		limits:      limits,
		dataDir:     dataDir,
		configXML:   configXMLPath,
		usersXML:    usersXMLPath,
		baseURL:     baseURL,
		adminPass:   adminPass,
		roPass:      roPass,
		holdSrv:     holdSrv,
		stopHoldCh:  stopHoldCh,
		doneCh:      doneCh,
		httpClient:  httpClient,
		refs:        1,
		ownsTempDir: ownsTemp,
	}
	activeServer = srv
	return srv, nil
}

func releaseLocalServer(srv *chdbLocalServer) {
	if srv == nil {
		return
	}
	serverMu.Lock()
	srv.refs--
	shouldStop := srv.refs <= 0
	if shouldStop && activeServer == srv {
		activeServer = nil
	}
	serverMu.Unlock()

	if !shouldStop {
		return
	}

	srv.stopOnce.Do(func() {
		close(srv.stopHoldCh)
		select {
		case <-srv.doneCh:
		case <-time.After(5 * time.Second):
		}
		_ = srv.holdSrv.Close()
		if srv.ownsTempDir && srv.dataDir != "" {
			_ = os.RemoveAll(srv.dataDir)
		}
	})
}

// Engine is a zero-cgo purego adapter over real libchdb implementing
// [tracedb.Engine] and [tracedb.NamedEngine].
//
// It maintains two strictly separated authenticated ClickHouse user connections:
//   - adminConn (user `tracedb_admin`, role `tracedb_writer`): internal-only for DDL & Exec; never exposed to agent queries.
//   - roConn (user `tracedb_ro`, role `tracedb_ro_role` ONLY + `tracedb_ro_profile` readonly=1 + allow_ddl=0 + limits): executes all queries.
type Engine struct {
	mu          sync.Mutex
	cfg         Config
	abi         *chdbABI
	srv         *chdbLocalServer
	dataDir     string
	dbPath      string
	configXML   string
	usersXML    string
	adminConn   *chdbHTTPConn
	roConn      *chdbHTTPConn
	roSessionID string
	chdbVer     string
	closed      bool
}

var (
	_ tracedb.Engine      = (*Engine)(nil)
	_ tracedb.NamedEngine = (*Engine)(nil)
)

// Open verifies CUDA isolation, verifies the pinned SHA-256 of libchdb,
// dlopens libchdb via purego (CGO_ENABLED=0), boots ClickHouse with a
// restricted RBAC users.xml/config.xml separating `tracedb_admin` and
// `tracedb_ro`, initializes the session schema + AGENTS.ROOT on the privileged
// internal connection, and binds agent queries strictly to user `tracedb_ro`.
func Open(cfg Config) (*Engine, error) {
	if IsCUDAProcessActive() {
		return nil, ErrCUDAProcessIsolation
	}
	if _, err := VerifyPinnedLibrary(cfg.LibraryPath, cfg.ExpectedSHA256); err != nil {
		return nil, err
	}
	if strings.TrimSpace(cfg.Database) == "" {
		cfg.Database = tracedb.DefaultDatabase
	}
	if !tracedb.IsSafeIdentifier(cfg.Database) {
		return nil, fmt.Errorf("%w: invalid database identifier %q", ErrInvalidConfig, cfg.Database)
	}
	cfg.Limits = cfg.Limits.WithDefaults()

	absLib, err := filepath.Abs(strings.TrimSpace(cfg.LibraryPath))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidConfig, err)
	}
	abi, err := loadChDBABI(absLib)
	if err != nil {
		return nil, err
	}

	dataDir := strings.TrimSpace(cfg.DataDir)
	ownsTemp := false
	if dataDir == "" {
		tmp, err := os.MkdirTemp("", "tracedb-chdb-*")
		if err != nil {
			return nil, fmt.Errorf("chdbengine: create temp dir: %w", err)
		}
		dataDir = tmp
		ownsTemp = true
	} else {
		dataDir, err = filepath.Abs(dataDir)
		if err != nil {
			return nil, fmt.Errorf("chdbengine: resolve data dir: %w", err)
		}
		if err := os.MkdirAll(dataDir, 0o700); err != nil {
			return nil, fmt.Errorf("chdbengine: mkdir data dir: %w", err)
		}
	}

	cleanupTemp := func() {
		if ownsTemp {
			_ = os.RemoveAll(dataDir)
		}
	}

	dbPath := filepath.Join(dataDir, "data")
	srv, err := acquireLocalServer(abi, dataDir, dbPath, cfg.Database, cfg.Limits, ownsTemp)
	if err != nil {
		cleanupTemp()
		return nil, err
	}

	roSessID, err := randomHex(12)
	if err != nil {
		releaseLocalServer(srv)
		return nil, fmt.Errorf("chdbengine: generate session id: %w", err)
	}

	e := &Engine{
		cfg:       cfg,
		abi:       abi,
		srv:       srv,
		dataDir:   dataDir,
		dbPath:    dbPath,
		configXML: srv.configXML,
		usersXML:  srv.usersXML,
		adminConn: &chdbHTTPConn{
			baseURL:  srv.baseURL,
			user:     chdbAdminUser,
			password: srv.adminPass,
			database: cfg.Database,
			client:   srv.httpClient,
		},
		roConn: &chdbHTTPConn{
			baseURL:  srv.baseURL,
			user:     tracedb.DefaultRestrictedUser,
			password: srv.roPass,
			database: cfg.Database,
			client:   srv.httpClient,
		},
		roSessionID: "ro_" + roSessID,
	}
	if abi.version != nil {
		e.chdbVer = cStringToGo(abi.version())
	}

	failOpen := func(openErr error) (*Engine, error) {
		_ = e.Close()
		return nil, openErr
	}

	ctx := context.Background()
	// 1. Initialize database and all canonical tables on adminConn.
	createDB := fmt.Sprintf("CREATE DATABASE IF NOT EXISTS %s", quoteIdent(cfg.Database))
	if _, err := e.execConn(ctx, e.adminConn, createDB, "TSV", nil); err != nil {
		return failOpen(fmt.Errorf("chdbengine: create database: %w", err))
	}
	for _, ddl := range tracedb.SchemaDDL() {
		if _, err := e.execConn(ctx, e.adminConn, ddl, "TSV", nil); err != nil {
			return failOpen(fmt.Errorf("chdbengine: init schema DDL: %w", err))
		}
	}
	if err := e.seedAgentsRootLocked(ctx); err != nil {
		return failOpen(fmt.Errorf("chdbengine: seed AGENTS.ROOT: %w", err))
	}

	// 2. Self-verify at open time that roConn authenticates strictly as tracedb_ro!
	rawUser, err := e.execConn(ctx, e.roConn, "SELECT currentUser()", "TSV", nil)
	if err != nil {
		return failOpen(fmt.Errorf("chdbengine: verify restricted user on roConn: %w", err))
	}
	if got := strings.TrimSpace(string(rawUser)); got != tracedb.DefaultRestrictedUser {
		return failOpen(fmt.Errorf("chdbengine: roConn authenticated as %q, want restricted user %q", got, tracedb.DefaultRestrictedUser))
	}

	return e, nil
}

// EngineName returns [tracedb.EngineChDB] ("chdb").
func (e *Engine) EngineName() string {
	return tracedb.EngineChDB
}

// Database returns the session database configured for this engine.
func (e *Engine) Database() string {
	return e.cfg.Database
}

// ChDBVersion returns the runtime libchdb version string reported by chdb_version().
func (e *Engine) ChDBVersion() string {
	return e.chdbVer
}

// RestrictedSessionSettings returns the ClickHouse CLI/session flags enforcing
// read-only mode and defensive resource caps on every agent query.
func (e *Engine) RestrictedSessionSettings() []string {
	limits := e.cfg.Limits.WithDefaults()
	return []string{
		fmt.Sprintf("--user=%s", tracedb.DefaultRestrictedUser),
		fmt.Sprintf("--readonly=%d", limits.ReadOnly),
		"--allow_ddl=0",
		"--allow_introspection_functions=0",
		"--allow_python_table_function=0",
		fmt.Sprintf("--max_execution_time=%d", limits.MaxExecutionTimeSec),
		fmt.Sprintf("--max_memory_usage=%d", limits.MaxMemoryUsageBytes),
		fmt.Sprintf("--max_result_rows=%d", limits.MaxResultRows),
		fmt.Sprintf("--max_result_bytes=%d", limits.MaxResultBytes),
		"--result_overflow_mode=throw",
		fmt.Sprintf("--database=%s", e.cfg.Database),
	}
}

// Databases returns the single session database configured for this engine.
func (e *Engine) Databases() []string {
	return []string{e.cfg.Database}
}

// Tables returns catalog table metadata for db.
func (e *Engine) Tables(db string) []tracedb.TableInfo {
	if db != "" && !strings.EqualFold(db, e.cfg.Database) {
		return nil
	}
	return tracedb.TableCatalog(e.cfg.Database)
}

// Exec executes an internal non-query statement (such as DDL or INSERT) on the
// privileged internal writer connection (`tracedb_admin`). Agent query paths
// never invoke Exec.
func (e *Engine) Exec(ctx context.Context, sql string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if IsCUDAProcessActive() {
		return ErrCUDAProcessIsolation
	}
	if strings.TrimSpace(sql) == "" {
		return nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return ErrEngineClosed
	}

	params := url.Values{}
	params.Set("date_time_input_format", "best_effort")
	_, err := e.execConn(ctx, e.adminConn, sql, "TSV", params)
	return err
}

// Query validates sql via [tracedb.ValidateQuery], binds any {name:Type}
// parameters, verifies read-only AST shape via ClickHouse's own C++ parser
// (`EXPLAIN AST`), enforces CUDA isolation, and executes on the dedicated
// restricted ClickHouse user `tracedb_ro` (`tracedb_ro_role` ONLY +
// `tracedb_ro_profile` readonly=1 + allow_ddl=0 + resource caps).
func (e *Engine) Query(ctx context.Context, sql string, params map[string]tracedb.Param) (*tracedb.Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if IsCUDAProcessActive() {
		return nil, ErrCUDAProcessIsolation
	}
	if err := tracedb.ValidateQuery(sql, e.cfg.Database); err != nil {
		return nil, err
	}
	boundSQL := sql
	if len(params) > 0 || strings.ContainsRune(sql, '{') {
		var err error
		boundSQL, err = tracedb.BindParams(sql, params)
		if err != nil {
			return nil, err
		}
		if err := tracedb.ValidateQuery(boundSQL, e.cfg.Database); err != nil {
			return nil, err
		}
	}

	chSQL := rewriteAgentsRootForClickHouse(boundSQL)

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, ErrEngineClosed
	}

	// Defense in depth: classify using ClickHouse's own C++ parser.
	if err := e.classifyReadOnlyLocked(ctx, chSQL); err != nil {
		return nil, err
	}

	rawJSON, err := e.execConn(ctx, e.roConn, chSQL, "JSONCompact", nil)
	if err != nil {
		return nil, err
	}
	return decodeClickHouseJSONCompactResult(rawJSON)
}

// queryRawBypassingGoDenylist executes sql directly on the restricted chDB
// read-only connection (authenticated as `tracedb_ro` in a persistent ClickHouse
// session) WITHOUT running [tracedb.ValidateQuery] or the ClickHouse AST
// classifier. Unexported test/audit helper so in-package security tests can prove
// ClickHouse/chDB itself rejects malicious queries and privilege escalation
// attempts (including stateful SET ROLE attempts) even if the Go denylist is
// completely bypassed.
func (e *Engine) queryRawBypassingGoDenylist(ctx context.Context, sql string) (*tracedb.Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if IsCUDAProcessActive() {
		return nil, ErrCUDAProcessIsolation
	}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, ErrEngineClosed
	}

	params := url.Values{}
	if e.roSessionID != "" {
		params.Set("session_id", e.roSessionID)
	}
	rawJSON, err := e.execConn(ctx, e.roConn, sql, "JSONCompact", params)
	if err != nil {
		return nil, err
	}
	return decodeClickHouseJSONCompactResult(rawJSON)
}

// Close releases this engine's reference to the in-process chDB server (shutting
// it down cleanly and removing any engine-owned temp dir once the last handle closes).
func (e *Engine) Close() error {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil
	}
	e.closed = true
	srv := e.srv
	e.srv = nil
	e.roConn = nil
	e.adminConn = nil
	e.mu.Unlock()

	releaseLocalServer(srv)
	return nil
}

func (e *Engine) seedAgentsRootLocked(ctx context.Context) error {
	cntQuery := fmt.Sprintf("SELECT count() AS n FROM %s.%s", quoteIdent(e.cfg.Database), quoteIdent(tracedb.AgentsRootTable))
	raw, err := e.execConn(ctx, e.adminConn, cntQuery, "TSV", nil)
	if err == nil {
		if n, parseErr := strconv.ParseInt(strings.TrimSpace(string(raw)), 10, 64); parseErr == nil && n > 0 {
			return nil
		}
	}
	entries := tracedb.AgentsRootCatalogRows(e.cfg.Database)
	cols := []string{"run_id", "generation_id", "serving_generation_id", "event_id", "run_kind", "eligible", "root_path", "summary"}
	rows := make([][]any, len(entries))
	for i, a := range entries {
		elig := uint8(0)
		if a.Eligible {
			elig = 1
		}
		rows[i] = []any{a.RunID, a.GenerationID, a.ServingGenerationID, a.EventID, a.RunKind, elig, a.RootPath, a.Summary}
	}
	stmt, err := tracedb.BuildInsertSQL(tracedb.AgentsRootTable, cols, rows)
	if err != nil {
		return err
	}
	_, err = e.execConn(ctx, e.adminConn, stmt, "TSV", nil)
	return err
}

// classifyReadOnlyLocked uses ClickHouse's own C++ SQL parser (`EXPLAIN AST`)
// on the restricted `tracedb_ro` connection to reject multi-statement queries
// and any AST root other than read-only SELECT/WITH, DESCRIBE, or EXPLAIN
// ESTIMATE before execution.
func (e *Engine) classifyReadOnlyLocked(ctx context.Context, sql string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if e.roConn == nil {
		return nil
	}
	raw, err := e.execConn(ctx, e.roConn, "EXPLAIN AST "+sql, "TSV", nil)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return err
		}
		return fmt.Errorf("%w: %v", ErrChDBClassifierRejected, err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) == 0 {
		return fmt.Errorf("%w: empty AST", ErrChDBClassifierRejected)
	}
	root := strings.TrimSpace(lines[0])
	switch {
	case strings.HasPrefix(root, "SelectWithUnionQuery"),
		strings.HasPrefix(root, "DescribeQuery"):
		return nil
	case strings.HasPrefix(root, "ExplainQuery"),
		strings.HasPrefix(root, "Explain EXPLAIN ESTIMATE"):
		if len(lines) >= 2 && strings.HasPrefix(strings.TrimSpace(lines[1]), "SelectWithUnionQuery") {
			return nil
		}
		return fmt.Errorf("%w: disallowed EXPLAIN target AST %q", ErrChDBClassifierRejected, strings.TrimSpace(strings.Join(lines[:min(len(lines), 2)], " / ")))
	default:
		return fmt.Errorf("%w: disallowed ClickHouse AST root %q (only read-only SELECT/DESCRIBE/EXPLAIN allowed)", ErrChDBClassifierRejected, root)
	}
}

func (e *Engine) execConn(ctx context.Context, conn *chdbHTTPConn, sql, format string, extraParams url.Values) ([]byte, error) {
	if conn == nil {
		return nil, errors.New("chdbengine: nil connection")
	}
	q := url.Values{}
	for k, vals := range extraParams {
		for _, v := range vals {
			q.Add(k, v)
		}
	}
	if conn.database != "" && q.Get("database") == "" {
		if !strings.HasPrefix(strings.ToUpper(strings.TrimSpace(sql)), "CREATE DATABASE") {
			q.Set("database", conn.database)
		}
	}
	if format != "" {
		q.Set("default_format", format)
	}
	endpoint := conn.baseURL + "/?" + q.Encode()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, strings.NewReader(sql))
	if err != nil {
		return nil, fmt.Errorf("chdbengine: build request: %w", err)
	}
	if conn.user != "" {
		req.Header.Set("X-ClickHouse-User", conn.user)
		req.Header.Set("X-ClickHouse-Key", conn.password)
	} else if conn.password != "" {
		req.Header.Set("X-ClickHouse-Key", conn.password)
	}

	resp, err := conn.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("chdbengine: http query failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("chdbengine: read response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		msg := strings.TrimSpace(string(body))
		if msg == "" {
			msg = resp.Status
		}
		return nil, fmt.Errorf("chdbengine: clickhouse error: %s", msg)
	}
	return body, nil
}

func execCmdlineABI(abi *chdbABI, args []string) ([]byte, error) {
	if len(args) == 0 {
		return nil, errors.New("chdbengine: empty cmdline args")
	}
	cStrs := make([][]byte, len(args))
	ptrs := make([]*byte, len(args))
	for i, a := range args {
		b, p := toCString(a)
		cStrs[i] = b
		ptrs[i] = p
	}
	res := abi.queryCmdline(int32(len(ptrs)), &ptrs[0])
	// Keep argv pointer slice and backing C-string byte slices alive across the
	// entire (potentially long-lived) purego call to prevent GC use-after-free.
	runtime.KeepAlive(ptrs)
	runtime.KeepAlive(cStrs)
	if res == 0 {
		return nil, errors.New("chdbengine: chdb_query_cmdline returned nil")
	}
	defer abi.destroyQueryResult(res)

	if ep := abi.resultError(res); ep != nil {
		if msg := strings.TrimSpace(cStringToGo(ep)); msg != "" {
			return nil, fmt.Errorf("chdbengine: clickhouse error: %s", msg)
		}
	}
	bp := abi.resultBuffer(res)
	bl := abi.resultLength(res)
	if bp == nil || bl == 0 {
		return nil, nil
	}
	out := make([]byte, bl)
	copy(out, unsafe.Slice(bp, bl))
	return out, nil
}

func randomHex(nBytes int) (string, error) {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return hex.EncodeToString(b), nil
}

func sha256Hex(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func pickFreeLoopbackPort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	return port, nil
}

func xmlEscape(s string) (string, error) {
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return "", fmt.Errorf("%w: XML value contains forbidden control character 0x%02x", ErrInvalidConfig, s[i])
		}
	}
	var buf bytes.Buffer
	if err := xml.EscapeText(&buf, []byte(s)); err != nil {
		return "", fmt.Errorf("%w: xml escape: %v", ErrInvalidConfig, err)
	}
	return buf.String(), nil
}

func renderUsersXML(db string, limits tracedb.QueryLimits, holdURL, adminPassSHA256, roPassSHA256 string) (string, error) {
	if !tracedb.IsSafeIdentifier(db) {
		return "", fmt.Errorf("%w: invalid database identifier %q", ErrInvalidConfig, db)
	}
	if strings.TrimSpace(holdURL) == "" || strings.ContainsAny(holdURL, "'\\") {
		return "", fmt.Errorf("%w: invalid hold URL %q", ErrInvalidConfig, holdURL)
	}
	if strings.TrimSpace(adminPassSHA256) == "" || strings.TrimSpace(roPassSHA256) == "" {
		return "", fmt.Errorf("%w: non-empty SHA-256 password hashes are required for all users", ErrInvalidConfig)
	}
	limits = limits.WithDefaults()

	escDB, err := xmlEscape(quoteIdent(db))
	if err != nil {
		return "", err
	}
	escHoldURL, err := xmlEscape(holdURL)
	if err != nil {
		return "", err
	}
	escAdminPass, err := xmlEscape(adminPassSHA256)
	if err != nil {
		return "", err
	}
	escRoPass, err := xmlEscape(roPassSHA256)
	if err != nil {
		return "", err
	}
	escProfile, err := xmlEscape(chdbRestrictedProfile)
	if err != nil {
		return "", err
	}
	escDefaultProfile, err := xmlEscape(chdbDefaultProfile)
	if err != nil {
		return "", err
	}
	escBootAuthServer, err := xmlEscape(chdbBootAuthServer)
	if err != nil {
		return "", err
	}
	escWriterRole, err := xmlEscape(chdbWriterRole)
	if err != nil {
		return "", err
	}
	escRoRole, err := xmlEscape(chdbRestrictedRole)
	if err != nil {
		return "", err
	}
	escAdminUser, err := xmlEscape(chdbAdminUser)
	if err != nil {
		return "", err
	}
	escRoUser, err := xmlEscape(tracedb.DefaultRestrictedUser)
	if err != nil {
		return "", err
	}

	return fmt.Sprintf(`<?xml version="1.0"?>
<clickhouse>
    <profiles>
        <default/>
        <%s>
            <readonly>%d</readonly>
            <allow_ddl>0</allow_ddl>
            <allow_introspection_functions>0</allow_introspection_functions>
            <allow_python_table_function>0</allow_python_table_function>
            <max_execution_time>%d</max_execution_time>
            <max_memory_usage>%d</max_memory_usage>
            <max_result_rows>%d</max_result_rows>
            <max_result_bytes>%d</max_result_bytes>
            <result_overflow_mode>throw</result_overflow_mode>
            <constraints>
                <readonly><const/></readonly>
                <allow_ddl><const/></allow_ddl>
                <allow_introspection_functions><const/></allow_introspection_functions>
                <allow_python_table_function><const/></allow_python_table_function>
                <result_overflow_mode><const/></result_overflow_mode>
                <max_execution_time><max>%d</max></max_execution_time>
                <max_memory_usage><max>%d</max></max_memory_usage>
                <max_result_rows><max>%d</max></max_result_rows>
                <max_result_bytes><max>%d</max></max_result_bytes>
            </constraints>
        </%s>
        <%s>
            <allow_ddl>0</allow_ddl>
            <allow_introspection_functions>0</allow_introspection_functions>
            <allow_python_table_function>0</allow_python_table_function>
            <http_receive_timeout>0</http_receive_timeout>
            <http_max_tries>1</http_max_tries>
            <max_memory_usage>%d</max_memory_usage>
            <max_result_rows>%d</max_result_rows>
            <max_result_bytes>%d</max_result_bytes>
            <result_overflow_mode>throw</result_overflow_mode>
            <constraints>
                <allow_ddl><const/></allow_ddl>
                <allow_introspection_functions><const/></allow_introspection_functions>
                <allow_python_table_function><const/></allow_python_table_function>
                <result_overflow_mode><const/></result_overflow_mode>
                <max_memory_usage><max>%d</max></max_memory_usage>
                <max_result_rows><max>%d</max></max_result_rows>
                <max_result_bytes><max>%d</max></max_result_bytes>
            </constraints>
        </%s>
    </profiles>
    <roles>
        <%s>
            <grants>
                <query>GRANT ALL ON *.*</query>
            </grants>
        </%s>
        <%s>
            <grants>
                <query>GRANT SELECT ON %s.*</query>
            </grants>
        </%s>
    </roles>
    <users>
        <default>
            <http_authentication>
                <server>%s</server>
                <scheme>basic</scheme>
            </http_authentication>
            <networks><ip>127.0.0.1</ip></networks>
            <profile>%s</profile>
            <quota>default</quota>
            <grants>
                <query>GRANT SYSTEM START LISTEN ON *.*</query>
                <query>GRANT CREATE TEMPORARY TABLE ON *.*</query>
                <query>GRANT READ ON URL('%s')</query>
            </grants>
        </default>
        <%s>
            <password_sha256_hex>%s</password_sha256_hex>
            <networks><ip>127.0.0.1</ip></networks>
            <profile>default</profile>
            <quota>default</quota>
            <grants>
                <query>GRANT %s</query>
            </grants>
        </%s>
        <%s>
            <password_sha256_hex>%s</password_sha256_hex>
            <networks><ip>127.0.0.1</ip></networks>
            <profile>%s</profile>
            <quota>default</quota>
            <grants>
                <query>GRANT %s</query>
            </grants>
        </%s>
    </users>
    <quotas>
        <default/>
    </quotas>
</clickhouse>
`,
		escProfile,
		limits.ReadOnly,
		limits.MaxExecutionTimeSec,
		limits.MaxMemoryUsageBytes,
		limits.MaxResultRows,
		limits.MaxResultBytes,
		limits.MaxExecutionTimeSec,
		limits.MaxMemoryUsageBytes,
		limits.MaxResultRows,
		limits.MaxResultBytes,
		escProfile,
		escDefaultProfile,
		limits.MaxMemoryUsageBytes,
		limits.MaxResultRows,
		limits.MaxResultBytes,
		limits.MaxMemoryUsageBytes,
		limits.MaxResultRows,
		limits.MaxResultBytes,
		escDefaultProfile,
		escWriterRole, escWriterRole,
		escRoRole, escDB, escRoRole,
		escBootAuthServer, escDefaultProfile, escHoldURL,
		escAdminUser, escAdminPass, escWriterRole, escAdminUser,
		escRoUser, escRoPass, escProfile, escRoRole, escRoUser,
	), nil
}

func renderConfigXML(dbPath, dataDir, usersXMLPath, bootAuthURL string) (string, error) {
	escDBPath, err := xmlEscape(dbPath)
	if err != nil {
		return "", err
	}
	escTmpPath, err := xmlEscape(filepath.Join(dataDir, "tmp") + "/")
	if err != nil {
		return "", err
	}
	escUserFilesPath, err := xmlEscape(filepath.Join(dataDir, "user_files") + "/")
	if err != nil {
		return "", err
	}
	escUsersXMLPath, err := xmlEscape(usersXMLPath)
	if err != nil {
		return "", err
	}
	escBootAuthServer, err := xmlEscape(chdbBootAuthServer)
	if err != nil {
		return "", err
	}
	escBootAuthURL, err := xmlEscape(bootAuthURL)
	if err != nil {
		return "", err
	}
	escUserAllowRegex, err := xmlEscape(fmt.Sprintf("regex:^(%s|%s)$", chdbAdminUser, tracedb.DefaultRestrictedUser))
	if err != nil {
		return "", err
	}
	return fmt.Sprintf(`<?xml version="1.0"?>
<clickhouse>
    <default_session_user></default_session_user>
    <path>%s</path>
    <tmp_path>%s</tmp_path>
    <user_files_path>%s</user_files_path>
    <access_control_improvements>
        <select_from_system_db_requires_grant>true</select_from_system_db_requires_grant>
        <select_from_information_schema_requires_grant>true</select_from_information_schema_requires_grant>
        <readonly_restricts_set_role>true</readonly_restricts_set_role>
        <table_engines_require_grant>true</table_engines_require_grant>
        <enable_read_write_grants>true</enable_read_write_grants>
    </access_control_improvements>
    <http_authentication_servers>
        <%s>
            <uri>%s</uri>
            <connection_timeout_ms>1000</connection_timeout_ms>
            <receive_timeout_ms>1000</receive_timeout_ms>
            <send_timeout_ms>1000</send_timeout_ms>
            <max_tries>1</max_tries>
        </%s>
    </http_authentication_servers>
    <http_handlers>
        <rule>
            <methods>GET</methods>
            <url>/ping</url>
            <handler>
                <type>static</type>
                <status>200</status>
                <response_content>Ok.
</response_content>
            </handler>
        </rule>
        <rule>
            <headers>
                <Authorization>regex:^.+$</Authorization>
            </headers>
            <handler>
                <type>static</type>
                <status>403</status>
                <response_content>Code: 516. DB::Exception: Authentication failed: HTTP access is restricted to authenticated tracedb users; Authorization header is forbidden. (AUTHENTICATION_FAILED)
</response_content>
            </handler>
        </rule>
        <rule>
            <methods>POST</methods>
            <url>/</url>
            <headers>
                <Authorization>regex:^$</Authorization>
                <X-ClickHouse-User>%s</X-ClickHouse-User>
                <X-ClickHouse-Key>regex:^.+$</X-ClickHouse-Key>
            </headers>
            <handler>
                <type>dynamic_query_handler</type>
            </handler>
        </rule>
        <rule>
            <url>regex:.*</url>
            <handler>
                <type>static</type>
                <status>403</status>
                <response_content>Code: 516. DB::Exception: Authentication failed: HTTP access is restricted to authenticated tracedb users. (AUTHENTICATION_FAILED)
</response_content>
            </handler>
        </rule>
    </http_handlers>
    <user_directories>
        <users_xml>
            <path>%s</path>
        </users_xml>
    </user_directories>
</clickhouse>
`, escDBPath, escTmpPath, escUserFilesPath, escBootAuthServer, escBootAuthURL, escBootAuthServer, escUserAllowRegex, escUsersXMLPath), nil
}

func quoteIdent(ident string) string {
	return "`" + strings.ReplaceAll(ident, "`", "``") + "`"
}

func toCString(s string) ([]byte, *byte) {
	b := append([]byte(s), 0)
	return b, &b[0]
}

func cStringToGo(p *byte) string {
	if p == nil {
		return ""
	}
	var b []byte
	for i := uintptr(0); ; i++ {
		c := *(*byte)(unsafe.Add(unsafe.Pointer(p), i))
		if c == 0 {
			break
		}
		b = append(b, c)
	}
	return string(b)
}

// rewriteAgentsRootForClickHouse quotes bare `AGENTS.ROOT` identifiers outside
// string literals/comments as “ `AGENTS.ROOT` “ so real ClickHouse resolves
// the table named `AGENTS.ROOT` inside the session database rather than looking
// for database `AGENTS`, table `ROOT`.
func rewriteAgentsRootForClickHouse(sql string) string {
	var out strings.Builder
	out.Grow(len(sql) + 16)
	n := len(sql)
	i := 0
	for i < n {
		ch := sql[i]
		if ch == '\'' {
			start := i
			i++
			for i < n {
				if sql[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if sql[i] == '\'' {
					if i+1 < n && sql[i+1] == '\'' {
						i += 2
						continue
					}
					i++
					break
				}
				i++
			}
			out.WriteString(sql[start:i])
			continue
		}
		if ch == '`' || ch == '"' {
			q := ch
			start := i
			i++
			for i < n {
				if sql[i] == q {
					if i+1 < n && sql[i+1] == q {
						i += 2
						continue
					}
					i++
					break
				}
				i++
			}
			out.WriteString(sql[start:i])
			continue
		}
		if ch == '-' && i+1 < n && sql[i+1] == '-' {
			start := i
			i += 2
			for i < n && sql[i] != '\n' {
				i++
			}
			out.WriteString(sql[start:i])
			continue
		}
		if ch == '/' && i+1 < n && sql[i+1] == '*' {
			start := i
			i += 2
			depth := 1
			for i < n && depth > 0 {
				if sql[i] == '/' && i+1 < n && sql[i+1] == '*' {
					depth++
					i += 2
					continue
				}
				if sql[i] == '*' && i+1 < n && sql[i+1] == '/' {
					depth--
					i += 2
					continue
				}
				i++
			}
			out.WriteString(sql[start:i])
			continue
		}
		if (ch == 'A' || ch == 'a') && i+len("AGENTS.ROOT") <= n &&
			strings.EqualFold(sql[i:i+len("AGENTS.ROOT")], "AGENTS.ROOT") {
			prevIdent := i > 0 && isIdentChar(sql[i-1])
			nextIdent := i+len("AGENTS.ROOT") < n && isIdentChar(sql[i+len("AGENTS.ROOT")])
			if !prevIdent && !nextIdent {
				out.WriteString("`AGENTS.ROOT`")
				i += len("AGENTS.ROOT")
				continue
			}
		}
		out.WriteByte(ch)
		i++
	}
	return out.String()
}

func isIdentChar(b byte) bool {
	return unicode.IsLetter(rune(b)) || unicode.IsDigit(rune(b)) || b == '_'
}

func decodeClickHouseJSONCompactResult(raw []byte) (*tracedb.Result, error) {
	if len(raw) == 0 {
		return &tracedb.Result{
			Columns: []tracedb.Column{},
			Rows:    [][]any{},
		}, nil
	}
	var parsed struct {
		Meta []struct {
			Name string `json:"name"`
			Type string `json:"type"`
		} `json:"meta"`
		Data [][]any `json:"data"`
	}
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	if err := dec.Decode(&parsed); err != nil {
		return nil, fmt.Errorf("chdbengine: decode JSONCompact output: %w", err)
	}
	cols := make([]tracedb.Column, len(parsed.Meta))
	for i, m := range parsed.Meta {
		cols[i] = tracedb.Column{Name: m.Name, Type: m.Type}
	}
	rows := make([][]any, len(parsed.Data))
	for i, r := range parsed.Data {
		row := make([]any, len(r))
		for j, cell := range r {
			colType := ""
			if j < len(cols) {
				colType = cols[j].Type
			}
			row[j] = normalizeClickHouseCell(cell, colType)
		}
		rows[i] = row
	}
	return &tracedb.Result{
		Columns: cols,
		Rows:    rows,
	}, nil
}

func normalizeClickHouseCell(v any, colType string) any {
	base := unwrapClickHouseType(colType)
	switch x := v.(type) {
	case string:
		// ClickHouse quotes Int64/UInt64 in JSON output by default; convert back
		// to typed int64/uint64 so Go callers see native integers and
		// RunQueryResponse.MarshalJSON preserves ±(2^53-1) safe JSON rules.
		switch base {
		case "Int8", "Int16", "Int32", "Int64":
			if n, err := strconv.ParseInt(x, 10, 64); err == nil {
				return n
			}
		case "UInt8", "UInt16", "UInt32", "UInt64":
			if u, err := strconv.ParseUint(x, 10, 64); err == nil {
				return u
			}
		}
		return x
	case json.Number:
		s := x.String()
		if !strings.ContainsAny(s, ".eE") {
			if strings.HasPrefix(base, "UInt") {
				if u, err := strconv.ParseUint(s, 10, 64); err == nil {
					return u
				}
			}
			if n, err := strconv.ParseInt(s, 10, 64); err == nil {
				return n
			}
			if u, err := strconv.ParseUint(s, 10, 64); err == nil {
				return u
			}
			return s
		}
		if f, err := strconv.ParseFloat(s, 64); err == nil {
			return f
		}
		return s
	case []any:
		out := make([]any, len(x))
		for i, elem := range x {
			out[i] = normalizeClickHouseCell(elem, "")
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = normalizeClickHouseCell(val, "")
		}
		return out
	default:
		return v
	}
}

func unwrapClickHouseType(t string) string {
	s := strings.TrimSpace(t)
	for {
		switch {
		case strings.HasPrefix(s, "Nullable(") && strings.HasSuffix(s, ")"):
			s = strings.TrimSpace(s[len("Nullable(") : len(s)-1])
		case strings.HasPrefix(s, "LowCardinality(") && strings.HasSuffix(s, ")"):
			s = strings.TrimSpace(s[len("LowCardinality(") : len(s)-1])
		default:
			return s
		}
	}
}
