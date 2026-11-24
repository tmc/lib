package traysup

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newTestSupervisor(t *testing.T, cfg Config) *Supervisor {
	t.Helper()
	if cfg.ListenAddr == "" {
		cfg.ListenAddr = "127.0.0.1:0"
	}
	if cfg.Profiles == nil {
		cfg.Profiles = map[string]LaunchProfile{
			"default": {
				Argv:         []string{"sh", "-c", "sleep 30"},
				AllowedFlags: []string{"--tp-size", "--max-num-seqs"},
			},
		}
		cfg.DefaultProfile = "default"
	}
	sup, err := New(cfg)
	if err != nil {
		t.Fatalf("New supervisor: %v", err)
	}
	t.Cleanup(sup.Shutdown)
	return sup
}

func authedReq(method, target, token string, body []byte) *http.Request {
	var r *http.Request
	if body != nil {
		r = httptest.NewRequest(method, target, bytes.NewReader(body))
		r.Header.Set("Content-Type", "application/json")
	} else {
		r = httptest.NewRequest(method, target, nil)
	}
	r.Host = "127.0.0.1:8080"
	if token != "" {
		r.Header.Set("Authorization", "Bearer "+token)
	}
	return r
}

// Test 1: Missing bearer token rejected (401) on read (/status) and write (/restart).
func TestSecurity01_MissingBearerTokenRejectedOnReadAndWrite(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	// Read endpoint without token.
	recRead := httptest.NewRecorder()
	h.ServeHTTP(recRead, authedReq(http.MethodGet, "/status", "", nil))
	if recRead.Code != http.StatusUnauthorized {
		t.Fatalf("GET /status without token: got %d, want 401", recRead.Code)
	}

	// Write endpoint without token.
	recWrite := httptest.NewRecorder()
	h.ServeHTTP(recWrite, authedReq(http.MethodPost, "/restart", "", []byte(`{}`)))
	if recWrite.Code != http.StatusUnauthorized {
		t.Fatalf("POST /restart without token: got %d, want 401", recWrite.Code)
	}
}

// Test 2: Wrong bearer token rejected (401) via constant-time compare.
func TestSecurity02_WrongBearerTokenRejectedConstantTime(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	wrong := strings.Repeat("a", len(sup.Token()))
	if wrong == sup.Token() {
		wrong = strings.Repeat("b", len(sup.Token()))
	}

	for _, tc := range []struct {
		name   string
		method string
		path   string
		body   []byte
	}{
		{"read", http.MethodGet, "/status", nil},
		{"write", http.MethodPost, "/restart", []byte(`{}`)},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, authedReq(tc.method, tc.path, wrong, tc.body))
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("%s with wrong token: got %d, want 401", tc.name, rec.Code)
		}
	}
}

// Test 3: Token never appears in HTTP responses, error messages, logs, or receipts.
func TestSecurity03_TokenNeverLeaksInResponsesErrorsLogsOrReceipts(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	tok := sup.Token()
	h := sup.Handler()

	// Append a log line containing the token and verify redaction via drain/logs.
	sup.logs.Append(Redact("worker accidentally printed "+tok, tok))

	// Trigger an error response that echoes user input containing the token.
	badBody, _ := json.Marshal(WorkerRequest{Profile: "missing-" + tok})
	recErr := httptest.NewRecorder()
	h.ServeHTTP(recErr, authedReq(http.MethodPost, "/start", tok, badBody))
	if strings.Contains(recErr.Body.String(), tok) {
		t.Fatalf("token leaked in error response: %s", recErr.Body.String())
	}

	// Check /status, /logs, /receipts, /provenance for any token leakage.
	for _, path := range []string{"/status", "/logs", "/receipts", "/provenance"} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, authedReq(http.MethodGet, path, tok, nil))
		if strings.Contains(rec.Body.String(), tok) {
			t.Fatalf("token leaked in %s response: %s", path, rec.Body.String())
		}
	}

	// Check receipts directly.
	rawReceipts, _ := json.Marshal(sup.Receipts())
	if strings.Contains(string(rawReceipts), tok) {
		t.Fatalf("token leaked in receipts: %s", rawReceipts)
	}
}

// Test 4: Non-loopback Host header rejected (403) (DNS rebinding defense).
func TestSecurity04_NonLoopbackHostHeaderRejected(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	badHosts := []string{
		"evil.com",
		"evil.com:8080",
		"127.0.0.1.evil.com:8080",
		"localhost.evil.com:8080",
		"10.0.0.5:8080",
		"0.0.0.0:8080",
		"",
	}
	for _, host := range badHosts {
		req := authedReq(http.MethodGet, "/status", sup.Token(), nil)
		req.Host = host
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("Host %q: got %d, want 403", host, rec.Code)
		}
	}

	// Valid loopback hosts must succeed.
	goodHosts := []string{
		"127.0.0.1",
		"127.0.0.1:8080",
		"localhost",
		"localhost:8080",
		"[::1]",
		"[::1]:8080",
	}
	for _, host := range goodHosts {
		req := authedReq(http.MethodGet, "/status", sup.Token(), nil)
		req.Host = host
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("loopback Host %q: got %d, want 200", host, rec.Code)
		}
	}
}

// Test 5: Origin header rejected (403).
func TestSecurity05_OriginHeaderRejected(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	for _, origin := range []string{"http://localhost:3000", "https://evil.example", "null", ""} {
		req := authedReq(http.MethodGet, "/status", sup.Token(), nil)
		req.Header.Set("Origin", origin)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("Origin %q: got %d, want 403", origin, rec.Code)
		}
	}
}

// Test 6: Cross-site Sec-Fetch-Site: cross-site rejected (403).
func TestSecurity06_CrossSiteSecFetchSiteRejected(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	for _, site := range []string{"cross-site", "same-site"} {
		req := authedReq(http.MethodGet, "/status", sup.Token(), nil)
		req.Header.Set("Sec-Fetch-Site", site)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("Sec-Fetch-Site %q: got %d, want 403", site, rec.Code)
		}
	}

	for _, okSite := range []string{"", "none", "same-origin"} {
		req := authedReq(http.MethodGet, "/status", sup.Token(), nil)
		if okSite != "" {
			req.Header.Set("Sec-Fetch-Site", okSite)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("Sec-Fetch-Site %q: got %d, want 200", okSite, rec.Code)
		}
	}
}

// Test 7: Mutating endpoint without Content-Type: application/json rejected (415).
func TestSecurity07_MutatingEndpointRequiresJSONContentType(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	for _, ct := range []string{"", "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"} {
		req := httptest.NewRequest(http.MethodPost, "/restart", strings.NewReader(`{}`))
		req.Host = "127.0.0.1:8080"
		req.Header.Set("Authorization", "Bearer "+sup.Token())
		if ct != "" {
			req.Header.Set("Content-Type", ct)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusUnsupportedMediaType {
			t.Fatalf("Content-Type %q: got %d, want 415", ct, rec.Code)
		}
	}
}

// Test 8: Tier escalation attempt via API rejected (403); tier immutable after startup.
func TestSecurity08_TierEscalationRejectedAndImmutable(t *testing.T) {
	sup := newTestSupervisor(t, Config{Tier: TierKernel})
	h := sup.Handler()

	// Attempt via /tier endpoint.
	rec1 := httptest.NewRecorder()
	h.ServeHTTP(rec1, authedReq(http.MethodPost, "/tier", sup.Token(), []byte(`{"tier":"code"}`)))
	if rec1.Code != http.StatusForbidden {
		t.Fatalf("POST /tier: got %d, want 403", rec1.Code)
	}

	// Attempt via "tier" field in /restart and /patch.
	for _, path := range []string{"/start", "/restart", "/patch", "/stop"} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, authedReq(http.MethodPost, path, sup.Token(), []byte(`{"tier":"code"}`)))
		if rec.Code != http.StatusForbidden {
			t.Fatalf("POST %s with tier field: got %d, want 403", path, rec.Code)
		}
	}

	if sup.Tier() != TierKernel {
		t.Fatalf("tier mutated: got %s, want kernel", sup.Tier())
	}
}

// Test 9: Free-form argv or env rejected below code tier (403).
func TestSecurity09_FreeFormArgvAndEnvRejectedBelowCodeTier(t *testing.T) {
	for _, tier := range []Tier{TierObserve, TierKernel, TierConfig} {
		sup := newTestSupervisor(t, Config{Tier: tier})
		h := sup.Handler()

		// Free-form argv.
		bodyArgv, _ := json.Marshal(WorkerRequest{Argv: []string{"/bin/echo", "hi"}})
		recArgv := httptest.NewRecorder()
		h.ServeHTTP(recArgv, authedReq(http.MethodPost, "/start", sup.Token(), bodyArgv))
		if recArgv.Code != http.StatusForbidden {
			t.Fatalf("tier=%s free-form argv: got %d, want 403", tier, recArgv.Code)
		}

		// Free-form env (even a benign key).
		bodyEnv, _ := json.Marshal(WorkerRequest{Env: map[string]string{"FOO": "bar"}})
		recEnv := httptest.NewRecorder()
		h.ServeHTTP(recEnv, authedReq(http.MethodPost, "/restart", sup.Token(), bodyEnv))
		if recEnv.Code != http.StatusForbidden {
			t.Fatalf("tier=%s free-form env: got %d, want 403", tier, recEnv.Code)
		}
	}
}

// Test 10: Dangerous env keys rejected below code tier (403).
func TestSecurity10_DangerousEnvKeysRejectedBelowCodeTier(t *testing.T) {
	dangerous := []string{
		"LD_PRELOAD",
		"LD_LIBRARY_PATH",
		"PYTHONPATH",
		"PYTHONSTARTUP",
		"PATH",
		"CUDA_INJECTION64_PATH",
		"FOO_PRELOAD",
		"GCONV_PATH",
		"HOSTALIASES",
		"LOCPATH",
	}
	sup := newTestSupervisor(t, Config{Tier: TierConfig})
	h := sup.Handler()

	for _, key := range dangerous {
		if !IsDangerousEnvKey(key) {
			t.Fatalf("IsDangerousEnvKey(%q) = false, want true", key)
		}
		err := ValidateEnv(TierConfig, map[string]string{key: "/tmp/evil"})
		if !errors.Is(err, ErrDangerousEnv) {
			t.Fatalf("ValidateEnv(%q): got %v, want ErrDangerousEnv", key, err)
		}

		body, _ := json.Marshal(WorkerRequest{Env: map[string]string{key: "/tmp/evil"}})
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, authedReq(http.MethodPost, "/restart", sup.Token(), body))
		if rec.Code != http.StatusForbidden {
			t.Fatalf("POST /restart with %s: got %d, want 403", key, rec.Code)
		}
	}
}

// Test 11: /pull path traversal (../) and symlink escape outside allowlist rejected (400/403).
func TestSecurity11_PullPathTraversalAndSymlinkEscapeRejected(t *testing.T) {
	allowDir := t.TempDir()
	outsideDir := t.TempDir()

	// Create a symlink inside allowDir pointing outside allowDir.
	symlinkDir := filepath.Join(allowDir, "escape-link")
	if err := os.Symlink(outsideDir, symlinkDir); err != nil {
		t.Fatal(err)
	}

	payload := []byte("kernel-artifact")
	srcFile := filepath.Join(t.TempDir(), "src.bin")
	if err := os.WriteFile(srcFile, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(payload)
	hexSum := hex.EncodeToString(sum[:])

	sup := newTestSupervisor(t, Config{
		Tier:          TierKernel,
		AllowPullDirs: []string{allowDir},
	})
	h := sup.Handler()

	cases := []struct {
		name string
		dest string
	}{
		{"dotdot", "../escape.bin"},
		{"nested-dotdot", "sub/../../escape.bin"},
		{"absolute", filepath.Join(outsideDir, "abs.bin")},
		{"symlink-escape", "escape-link/pwn.bin"},
	}
	for _, tc := range cases {
		body, _ := json.Marshal(PullRequest{
			URL:    srcFile,
			Dest:   tc.dest,
			SHA256: hexSum,
		})
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, authedReq(http.MethodPost, "/pull", sup.Token(), body))
		if rec.Code != http.StatusForbidden && rec.Code != http.StatusBadRequest {
			t.Fatalf("pull %s (%q): got %d, want 403/400 (body=%s)", tc.name, tc.dest, rec.Code, rec.Body.String())
		}
	}

	// Verify nothing was written into outsideDir.
	entries, err := os.ReadDir(outsideDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("outsideDir was modified: %v", entries)
	}
}

// Test 12: /pull SHA-256 mismatch and size-cap overflow rejected (422/413) with no partial file left behind.
func TestSecurity12_PullSHA256MismatchAndSizeCapRejectedNoPartialFile(t *testing.T) {
	allowDir := t.TempDir()
	sup := newTestSupervisor(t, Config{
		Tier:          TierKernel,
		AllowPullDirs: []string{allowDir},
		MaxPullBytes:  32,
	})
	h := sup.Handler()

	// Case A: SHA-256 mismatch -> 422, no file left behind.
	smallPayload := []byte("hello world")
	smallSrc := filepath.Join(t.TempDir(), "small.bin")
	if err := os.WriteFile(smallSrc, smallPayload, 0o644); err != nil {
		t.Fatal(err)
	}
	bodyBadHash, _ := json.Marshal(PullRequest{
		URL:    smallSrc,
		Dest:   "badhash.bin",
		SHA256: strings.Repeat("0", 64),
	})
	recHash := httptest.NewRecorder()
	h.ServeHTTP(recHash, authedReq(http.MethodPost, "/pull", sup.Token(), bodyBadHash))
	if recHash.Code != http.StatusUnprocessableEntity {
		t.Fatalf("sha256 mismatch: got %d, want 422 (body=%s)", recHash.Code, recHash.Body.String())
	}

	// Case B: Size cap overflow -> 413, no partial file left behind.
	bigPayload := bytes.Repeat([]byte("x"), 64)
	bigSrc := filepath.Join(t.TempDir(), "big.bin")
	if err := os.WriteFile(bigSrc, bigPayload, 0o644); err != nil {
		t.Fatal(err)
	}
	bigSum := sha256.Sum256(bigPayload)
	bodyBig, _ := json.Marshal(PullRequest{
		URL:    bigSrc,
		Dest:   "big.bin",
		SHA256: hex.EncodeToString(bigSum[:]),
	})
	recBig := httptest.NewRecorder()
	h.ServeHTTP(recBig, authedReq(http.MethodPost, "/pull", sup.Token(), bodyBig))
	if recBig.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("size cap overflow: got %d, want 413 (body=%s)", recBig.Code, recBig.Body.String())
	}

	// Confirm zero files (including temp files) left in allowDir.
	entries, err := os.ReadDir(allowDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("partial or temp files left in allowDir: %v", entries)
	}
}

// Test 13: Comparability & telemetry invariants:
// - mid-cell generation change, failed parity, or zero denominator sets eligible=false
// - missing stage timing is omitted in JSON (not 0)
// - generation_id monotonically increases across failed/rolled-back attempts
// - /proc/maps mismatch detected
func TestSecurity13_ComparabilityAndTelemetryInvariants(t *testing.T) {
	// 13a. Comparability invariants on ProbeCellEvent.
	cellCases := []struct {
		name       string
		ev         ProbeCellEvent
		wantElig   bool
		wantReason string
	}{
		{
			name: "valid-cell",
			ev: ProbeCellEvent{
				RunID: "r1", TestStep: "g000001-c1-r01",
				StartGenerationID: 1, EndGenerationID: 1,
				ParityOK: true, Denominator: 10.0, Warm: true, SampleCount: 100,
			},
			wantElig: true,
		},
		{
			name: "mid-cell-generation-change",
			ev: ProbeCellEvent{
				RunID: "r1", TestStep: "g000001-c1-r02",
				StartGenerationID: 1, EndGenerationID: 2,
				ParityOK: true, Denominator: 10.0,
			},
			wantElig:   false,
			wantReason: "generation_changed_mid_cell",
		},
		{
			name: "failed-parity",
			ev: ProbeCellEvent{
				RunID: "r1", TestStep: "g000001-c1-r03",
				StartGenerationID: 1, EndGenerationID: 1,
				ParityOK: false, Denominator: 10.0,
			},
			wantElig:   false,
			wantReason: "parity_failed",
		},
		{
			name: "zero-denominator",
			ev: ProbeCellEvent{
				RunID: "r1", TestStep: "g000001-c1-r04",
				StartGenerationID: 1, EndGenerationID: 1,
				ParityOK: true, Denominator: 0,
			},
			wantElig:   false,
			wantReason: "missing_denominator",
		},
	}
	for _, tc := range cellCases {
		ev := tc.ev
		ev.EvaluateComparability()
		if ev.Eligible != tc.wantElig {
			t.Fatalf("%s: eligible=%t, want %t (reason=%q)", tc.name, ev.Eligible, tc.wantElig, ev.IneligibleReason)
		}
		if tc.wantReason != "" && !strings.Contains(ev.IneligibleReason, tc.wantReason) {
			t.Fatalf("%s: ineligible_reason=%q, want substring %q", tc.name, ev.IneligibleReason, tc.wantReason)
		}
	}

	// 13b. Missing stage timings are omitted in JSON, never 0.
	st := NewStageTimings()
	st.StartMS = DurationMS(12 * time.Millisecond)
	rawTimings, err := json.Marshal(st)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(rawTimings, &m); err != nil {
		t.Fatal(err)
	}
	if _, ok := m["start_ms"]; !ok {
		t.Fatalf("expected start_ms in JSON: %s", rawTimings)
	}
	for _, omitted := range []string{"pull_ms", "patch_ms", "stop_ms", "ready_ms", "parity_ms", "rollback_ms", "total_ms"} {
		if _, present := m[omitted]; present {
			t.Fatalf("missing stage %q must be omitted in JSON, got: %s", omitted, rawTimings)
		}
	}

	// 13c. generation_id monotonically increases across failed/rolled-back attempts
	// while serving_generation_id stays at the restored good generation.
	failParity := false
	sup := newTestSupervisor(t, Config{
		Tier:            TierKernel,
		WatchdogTimeout: 2 * time.Second,
		StopGracePeriod: 500 * time.Millisecond,
		ParityCheck: func(_ context.Context, _ int64) error {
			if failParity {
				return errors.New("parity mismatch")
			}
			return nil
		},
	})

	rcpt1, err := sup.Start(context.Background(), WorkerRequest{})
	if err != nil {
		t.Fatalf("first start failed: %v", err)
	}
	if rcpt1.GenerationID != 1 || rcpt1.ServingGenerationID != 1 {
		t.Fatalf("gen1 receipt=%+v", rcpt1)
	}

	// Second attempt fails parity -> generation_id becomes 2, rolled back to serving_generation_id=1.
	failParity = true
	rcpt2, err := sup.Restart(context.Background(), WorkerRequest{})
	if err == nil {
		t.Fatal("expected second restart to fail parity")
	}
	if rcpt2.GenerationID != 2 || rcpt2.ServingGenerationID != 1 {
		t.Fatalf("failed gen2 receipt: gen=%d serving=%d, want 2/1", rcpt2.GenerationID, rcpt2.ServingGenerationID)
	}
	if rcpt2.Rollback == nil || !rcpt2.Rollback.Attempted || rcpt2.Rollback.Restored != 1 {
		t.Fatalf("expected rollback to gen 1, got %+v", rcpt2.Rollback)
	}

	// Third attempt succeeds -> generation_id is 3 (never recycled!).
	failParity = false
	rcpt3, err := sup.Restart(context.Background(), WorkerRequest{})
	if err != nil {
		t.Fatalf("third restart failed: %v", err)
	}
	if rcpt3.GenerationID != 3 || rcpt3.ServingGenerationID != 3 {
		t.Fatalf("gen3 receipt: gen=%d serving=%d, want 3/3", rcpt3.GenerationID, rcpt3.ServingGenerationID)
	}

	// 13d. /proc/maps mismatch detected.
	hostMaps := "7f000000-7f100000 r-xp 00000000 08:01 123 /usr/lib/aarch64-linux-gnu/libcuda.so.580.95.05\n"
	prov, err := CheckLoadedLibCUDAFromReader(strings.NewReader(hostMaps), CUDACompat134, "/opt/cuda-compat/13.4")
	if !errors.Is(err, ErrCUDACompatMismatch) || prov.Verified {
		t.Fatalf("expected ErrCUDACompatMismatch for host libcuda under 13.4, got prov=%+v err=%v", prov, err)
	}
	compatMaps := "7f000000-7f100000 r-xp 00000000 08:01 123 /opt/cuda-compat/13.4/libcuda.so.1\n"
	provBase, err := CheckLoadedLibCUDAFromReader(strings.NewReader(compatMaps), CUDACompatBase, "")
	if !errors.Is(err, ErrCUDACompatMismatch) || provBase.Verified {
		t.Fatalf("expected ErrCUDACompatMismatch for compat libcuda under base, got prov=%+v err=%v", provBase, err)
	}
}
