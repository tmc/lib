package devloop

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const baselineRMSNormCU = `#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" __global__ __launch_bounds__(256, 2) void rmsnorm_f32(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int rows,
    int cols,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = input[r * cols + c];
        sum += v * v;
    }
    output[r * cols + threadIdx.x] = sum * weight[threadIdx.x] + eps;
}
`

const optimizedRMSNormCU = `#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" __global__ __launch_bounds__(512) void rmsnorm_f32(
    float const* x,
    const float* w,
    float* y,
    int rows,
    int cols,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float sum = 0.0f;
    #pragma unroll 4
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = x[r * cols + c];
        sum = fmaf(v, v, sum);
    }
    y[r * cols + threadIdx.x] = sum * w[threadIdx.x] + eps;
}
`

const templateTileKernelCU = `#include <cuda_runtime.h>

template <int BLOCK_M, int BLOCK_N>
__tile_global__ void gemm_tile_bf16(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K
) {
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
}
`

func readTokenFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read token file: %v", err)
	}
	return strings.TrimSpace(string(b))
}

func TestSecurityLayerHTTPGuard(t *testing.T) {
	dir := t.TempDir()
	tokPath := filepath.Join(dir, "devloop.token")
	ts, err := NewTokenStore(tokPath)
	if err != nil {
		t.Fatalf("NewTokenStore: %v", err)
	}

	// Defense #14: Token file permissions must be 0600, and String()/GoString() must never leak token.
	info, err := os.Stat(tokPath)
	if err != nil {
		t.Fatalf("stat token file: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("token file perm = %04o, want 0600", perm)
	}
	token := readTokenFile(t, tokPath)
	if len(token) != 64 {
		t.Fatalf("expected 64 hex chars (32 random bytes), got %d", len(token))
	}
	if strings.Contains(ts.String(), token) || strings.Contains(ts.GoString(), token) {
		t.Fatalf("TokenStore String/GoString leaked token")
	}

	mux := http.NewServeMux()
	mux.Handle("/ui/", RequireTier(TierObserve)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ai, _ := AuthFromContext(r.Context())
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"tier":       ai.EffectiveTier,
			"transport":  ai.Transport,
			"via_cookie": ai.ViaCookie,
			"actor":      ai.Actor,
		})
	})))
	mux.Handle("/mcp", RequireTier(TierKernel)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})))
	mux.Handle("/api/config", RequireTier(TierConfig)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})))
	mux.Handle("/api/code", RequireTier(TierCode)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})))

	guard := HTTPGuard(GuardConfig{
		PodTier:   TierKernel,
		Transport: TransportLoopback,
		Port:      31000,
		Tokens:    ts,
	})(mux)

	doReq := func(method, target, host string, headers map[string]string, body string, cookie *http.Cookie) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, target, strings.NewReader(body))
		req.Host = host
		for k, v := range headers {
			req.Header.Set(k, v)
		}
		if cookie != nil {
			req.AddCookie(cookie)
		}
		rec := httptest.NewRecorder()
		guard.ServeHTTP(rec, req)
		return rec
	}

	// Defense #1: Missing or wrong token -> 401 Unauthorized on reads and mutations, never leaking token.
	for _, tc := range []struct {
		name   string
		method string
		path   string
		auth   string
	}{
		{"missing_token_read", http.MethodGet, "/ui/", ""},
		{"wrong_token_read", http.MethodGet, "/ui/", "Bearer deadbeef"},
		{"missing_token_mutation", http.MethodPost, "/mcp", ""},
		{"wrong_token_mutation", http.MethodPost, "/mcp", "Bearer " + strings.Repeat("0", 64)},
	} {
		hdrs := map[string]string{"Content-Type": "application/json"}
		if tc.auth != "" {
			hdrs["Authorization"] = tc.auth
		}
		rec := doReq(tc.method, tc.path, "127.0.0.1:31000", hdrs, `{}`, nil)
		if rec.Code != http.StatusUnauthorized {
			t.Errorf("%s: status = %d, want 401 (body=%s)", tc.name, rec.Code, rec.Body.String())
		}
		if strings.Contains(rec.Body.String(), token) {
			t.Errorf("%s: response leaked bearer token!", tc.name)
		}
	}

	// Defense #2: Wrong Host header (DNS rebinding) -> 403 Forbidden.
	for _, badHost := range []string{"evil.example:31000", "127.0.0.1.evil.com:31000", "127.0.0.1:9999", "localhost"} {
		rec := doReq(http.MethodGet, "/ui/", badHost, map[string]string{
			"Authorization": "Bearer " + token,
		}, "", nil)
		if rec.Code != http.StatusForbidden {
			t.Errorf("host %q: status = %d, want 403", badHost, rec.Code)
		}
	}

	// Defense #3: Cross-site Origin & Sec-Fetch-Site: cross-site / same-site on mutation -> 403 Forbidden.
	for _, tc := range []struct {
		name string
		hdrs map[string]string
		path string
	}{
		{
			name: "cross_site_origin_mutation",
			path: "/mcp",
			hdrs: map[string]string{
				"Authorization": "Bearer " + token,
				"Content-Type":  "application/json",
				"Origin":        "https://evil.example",
			},
		},
		{
			name: "sec_fetch_site_cross_site",
			path: "/mcp",
			hdrs: map[string]string{
				"Authorization":  "Bearer " + token,
				"Content-Type":   "application/json",
				"Sec-Fetch-Site": "cross-site",
			},
		},
		{
			name: "sec_fetch_site_same_site",
			path: "/mcp",
			hdrs: map[string]string{
				"Authorization":  "Bearer " + token,
				"Content-Type":   "application/json",
				"Sec-Fetch-Site": "same-site",
			},
		},
		{
			name: "browser_origin_on_mcp_mutation",
			path: "/mcp",
			hdrs: map[string]string{
				"Authorization": "Bearer " + token,
				"Content-Type":  "application/json",
				"Origin":        "http://127.0.0.1:31000",
			},
		},
	} {
		rec := doReq(http.MethodPost, tc.path, "127.0.0.1:31000", tc.hdrs, `{}`, nil)
		if rec.Code != http.StatusForbidden {
			t.Errorf("%s: status = %d, want 403 (body=%s)", tc.name, rec.Code, rec.Body.String())
		}
	}

	// Cross-site Origin on GET caps effective tier to observe.
	rec := doReq(http.MethodGet, "/ui/", "localhost:31000", map[string]string{
		"Authorization": "Bearer " + token,
		"Origin":        "https://evil.example",
	}, "", nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("cross-site GET /ui/: status = %d, want 200", rec.Code)
	}
	var uiResp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &uiResp); err != nil {
		t.Fatalf("decode uiResp: %v", err)
	}
	if uiResp["tier"] != string(TierObserve) {
		t.Fatalf("cross-site GET effective tier = %v, want observe", uiResp["tier"])
	}

	// Defense #4: text/plain mutation body -> 415 Unsupported Media Type; application/json; charset=utf-8 -> 200.
	rec = doReq(http.MethodPost, "/mcp", "127.0.0.1:31000", map[string]string{
		"Authorization": "Bearer " + token,
		"Content-Type":  "text/plain",
	}, `{"jsonrpc":"2.0"}`, nil)
	if rec.Code != http.StatusUnsupportedMediaType {
		t.Fatalf("text/plain mutation: status = %d, want 415", rec.Code)
	}

	rec = doReq(http.MethodPost, "/mcp", "localhost:31000", map[string]string{
		"Authorization": "Bearer " + token,
		"Content-Type":  "application/json; charset=utf-8",
	}, `{"jsonrpc":"2.0"}`, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("valid JSON mutation: status = %d, want 200 (body=%s)", rec.Code, rec.Body.String())
	}

	// Defense #5: Request above Pod tier or transport ceiling -> 403 Forbidden.
	rec = doReq(http.MethodPost, "/api/config", "127.0.0.1:31000", map[string]string{
		"Authorization": "Bearer " + token,
		"Content-Type":  "application/json",
	}, `{}`, nil)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("config endpoint on kernel-tier pod: status = %d, want 403", rec.Code)
	}

	// Tailnet transport caps a code-tier runtime down to kernel tier.
	tailnetGuard := HTTPGuard(GuardConfig{
		PodTier:   TierCode,
		Transport: TransportTailnet,
		Port:      31000,
		Tokens:    ts,
	})(mux)
	req := httptest.NewRequest(http.MethodPost, "/api/code", strings.NewReader(`{}`))
	req.Host = "127.0.0.1:31000"
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	tailnetGuard.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("code endpoint over tailnet: status = %d, want 403", rec.Code)
	}

	// Browser transport caps down to observe tier.
	browserGuard := HTTPGuard(GuardConfig{
		PodTier:   TierCode,
		Transport: TransportBrowser,
		Port:      31000,
		Tokens:    ts,
	})(mux)
	req = httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(`{}`))
	req.Host = "127.0.0.1:31000"
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	browserGuard.ServeHTTP(rec, req)
	if rec.Code != http.StatusForbidden {
		t.Fatalf("kernel endpoint over browser transport: status = %d, want 403", rec.Code)
	}

	// HMAC Session cookie: devloop_ui_session works for GET /ui/, rejected on /mcp or if tampered.
	cookie := ts.MintSessionCookie("human:alice", time.Hour)
	if cookie.Name != "devloop_ui_session" {
		t.Fatalf("session cookie name = %q, want devloop_ui_session", cookie.Name)
	}
	if !cookie.HttpOnly || cookie.SameSite != http.SameSiteStrictMode {
		t.Fatalf("session cookie must be HttpOnly + SameSite=Strict")
	}
	rec = doReq(http.MethodGet, "/ui/", "127.0.0.1:31000", nil, "", cookie)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /ui/ with valid session cookie: status = %d, want 200", rec.Code)
	}
	badCookie := *cookie
	badCookie.Value = cookie.Value[:len(cookie.Value)-2] + "ff"
	rec = doReq(http.MethodGet, "/ui/", "127.0.0.1:31000", nil, "", &badCookie)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("GET /ui/ with tampered cookie: status = %d, want 401", rec.Code)
	}
	rec = doReq(http.MethodPost, "/mcp", "127.0.0.1:31000", map[string]string{
		"Content-Type": "application/json",
	}, `{}`, cookie)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("POST /mcp with session cookie: status = %d, want 401", rec.Code)
	}
}

func TestSecurityLayerTierAndValidators(t *testing.T) {
	if got := EffectiveTier(TierCode, TransportLoopback); got != TierCode {
		t.Fatalf("loopback+code = %q, want code", got)
	}
	if got := EffectiveTier(TierCode, TransportTailnet); got != TierKernel {
		t.Fatalf("tailnet+code = %q, want kernel", got)
	}
	if got := EffectiveTier(TierKernel, TransportBrowser); got != TierObserve {
		t.Fatalf("browser+kernel = %q, want observe", got)
	}
	if got := EffectiveTier(TierObserve, TransportLoopback); got != TierObserve {
		t.Fatalf("loopback+observe = %q, want observe", got)
	}

	// Defense #6: Attempt to raise tier must always fail.
	policy, err := NewTierPolicy("")
	if err != nil || policy.Tier() != DefaultTier {
		t.Fatalf("default tier = %q (err=%v), want %q", policy.Tier(), err, DefaultTier)
	}
	if err := policy.TryRaiseTier(TierCode); !errors.Is(err, ErrTierRaiseForbidden) {
		t.Fatalf("TryRaiseTier(code) = %v, want ErrTierRaiseForbidden", err)
	}
	if err := policy.TryRaiseTier(Tier("root")); !errors.Is(err, ErrInvalidTier) {
		t.Fatalf("TryRaiseTier(invalid) = %v, want ErrInvalidTier", err)
	}

	// Defense #7: Forbidden env keys.
	for _, k := range []string{
		"LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
		"PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME",
		"CUDA_INJECTION64_PATH", "PATH", "MY_CUSTOM_PRELOAD",
		"DYLD_INSERT_LIBRARIES", "BASH_ENV",
	} {
		if err := ValidateEnvKey(k); !errors.Is(err, ErrForbiddenEnvKey) {
			t.Errorf("ValidateEnvKey(%q) = %v, want ErrForbiddenEnvKey", k, err)
		}
	}
	if err := ValidateEnvKey("DEVLOOP_FUSION_MODE"); err != nil {
		t.Errorf("ValidateEnvKey(safe) = %v, want nil", err)
	}

	// Defense #8: Unknown config setting & schema validation.
	schema := DefaultConfigSchema()
	if err := ValidateConfigSetting("cuda_compat", "13.5", schema); err != nil {
		t.Errorf("valid cuda_compat failed: %v", err)
	}
	if err := ValidateConfigSetting("cuda_compat", "99.0", schema); !errors.Is(err, ErrInvalidConfigValue) {
		t.Errorf("invalid enum cuda_compat = %v, want ErrInvalidConfigValue", err)
	}
	if err := ValidateConfigSetting("unknown_flag", "1", schema); !errors.Is(err, ErrUnknownConfigSetting) {
		t.Errorf("unknown setting = %v, want ErrUnknownConfigSetting", err)
	}
	if err := ValidateConfigSetting("LD_PRELOAD", "/tmp/evil.so", schema); !errors.Is(err, ErrForbiddenEnvKey) {
		t.Errorf("LD_PRELOAD config = %v, want ErrForbiddenEnvKey", err)
	}

	// Defense #9: URL off allowlist (http://, file://, untrusted host/bucket/prefix/traversal).
	allowlist := PullAllowlist{
		Schemes:  []string{"https", "s3"},
		Hosts:    []string{"registry.internal.example"},
		Buckets:  []string{"model-weights"},
		Prefixes: []string{"checkpoints/", "models/"},
	}
	if err := ValidatePullURL("https://registry.internal.example/models/v1/weights.safetensors", allowlist); err != nil {
		t.Errorf("valid https URL rejected: %v", err)
	}
	if err := ValidatePullURL("s3://model-weights/checkpoints/v1.bin", allowlist); err != nil {
		t.Errorf("valid s3 URL rejected: %v", err)
	}
	for _, badURL := range []string{
		"http://registry.internal.example/models/a.bin",
		"file:///etc/passwd",
		"https://evil.example/models/a.bin",
		"s3://other-bucket/checkpoints/v1.bin",
		"https://registry.internal.example/secrets/token.txt",
		"https://registry.internal.example/models/../secrets/token.txt",
		"https://user:pass@registry.internal.example/models/a.bin",
	} {
		if err := ValidatePullURL(badURL, allowlist); !errors.Is(err, ErrForbiddenPullURL) {
			t.Errorf("ValidatePullURL(%q) = %v, want ErrForbiddenPullURL", badURL, err)
		}
	}

	// Defense #10: Path traversal.
	for _, badPath := range []string{
		"../etc/passwd",
		"/etc/passwd",
		"kernels/../../etc/shadow",
		`kernels\rmsnorm.cu`,
		"kernels/rmsnorm\x00.cu",
		"",
	} {
		if err := ValidateSafeRelPath(badPath); !errors.Is(err, ErrUnsafePath) {
			t.Errorf("ValidateSafeRelPath(%q) = %v, want ErrUnsafePath", badPath, err)
		}
	}
	if err := ValidateSafeRelPath("kernels/rmsnorm.cu"); err != nil {
		t.Errorf("ValidateSafeRelPath(valid) = %v", err)
	}

	// Defense #11: Absolute, "..", off-allowlist, macro, or oversized #include in CUDA source.
	for _, tc := range []struct {
		name string
		src  string
	}{
		{"abs_include", "#include \"/etc/passwd\"\n__global__ void f() {}"},
		{"traversal_include", "#include \"../secret.h\"\n__global__ void f() {}"},
		{"angle_traversal", "#include <../../usr/include/unistd.h>\n__global__ void f() {}"},
		{"unlisted_header", "#include <unistd.h>\n__global__ void f() {}"},
		{"macro_include", "#define H \"cuda_runtime.h\"\n#include H\n__global__ void f() {}"},
		{"include_next", "#include_next <math.h>\n__global__ void f() {}"},
		{"null_byte", "__global__ void f() {}\x00"},
	} {
		if err := ValidateKernelSource("rmsnorm.cu", tc.src, DefaultAllowedIncludes, 0); !errors.Is(err, ErrInvalidKernelSource) {
			t.Errorf("%s: ValidateKernelSource = %v, want ErrInvalidKernelSource", tc.name, err)
		}
	}
	oversized := strings.Repeat("a", 1025)
	if err := ValidateKernelSource("rmsnorm.cu", oversized, DefaultAllowedIncludes, 1024); !errors.Is(err, ErrInvalidKernelSource) {
		t.Errorf("oversized source: got %v, want ErrInvalidKernelSource", err)
	}
	if err := ValidateKernelSource("rmsnorm.cu", baselineRMSNormCU, DefaultAllowedIncludes, 0); err != nil {
		t.Errorf("valid source rejected: %v", err)
	}

	// Defense #12: Caller-supplied compiler flags rejected at kernel tier.
	for _, flags := range [][]string{
		{"-DFOO=1"},
		{"-I/etc"},
		{"--use_fast_math"},
		{"-Xptxas=-v"},
	} {
		if err := ValidateCompilerFlags(flags); !errors.Is(err, ErrForbiddenFlags) {
			t.Errorf("ValidateCompilerFlags(%v) = %v, want ErrForbiddenFlags", flags, err)
		}
	}
	if err := ValidateCompilerFlags(nil); err != nil {
		t.Errorf("ValidateCompilerFlags(nil) = %v", err)
	}

	// Defense #13: CUDA signature lock.
	if err := VerifySignatureLock(baselineRMSNormCU, optimizedRMSNormCU); err != nil {
		t.Fatalf("valid optimization broke signature lock: %v", err)
	}
	sigs, err := ExtractCUDASignatures(templateTileKernelCU)
	if err != nil || len(sigs) != 1 || sigs[0].Qualifier != "__tile_global__" || sigs[0].Name != "gemm_tile_bf16" {
		t.Fatalf("ExtractCUDASignatures(__tile_global__) = %+v, err=%v", sigs, err)
	}

	for _, tc := range []struct {
		name string
		cand string
	}{
		{
			name: "changed_param_type",
			cand: strings.Replace(baselineRMSNormCU, "float eps", "double eps", 1),
		},
		{
			name: "dropped_const_on_weights",
			cand: strings.Replace(baselineRMSNormCU, "const float* __restrict__ weight", "float* __restrict__ weight", 1),
		},
		{
			name: "changed_param_count",
			cand: strings.Replace(baselineRMSNormCU, "float eps", "float eps, int extra", 1),
		},
		{
			name: "missing_kernel_entry",
			cand: `#include <cuda_runtime.h>` + "\n__device__ float helper(float x) { return x; }\n",
		},
		{
			name: "extra_kernel_entry",
			cand: baselineRMSNormCU + "\n__global__ void rogue_kernel(int n) {}\n",
		},
	} {
		if err := VerifySignatureLock(baselineRMSNormCU, tc.cand); !errors.Is(err, ErrSignatureMismatch) {
			t.Errorf("signature lock %s: got %v, want ErrSignatureMismatch", tc.name, err)
		}
	}

	// Log sanitization & redaction (including devloop_ui_session cookie).
	secret := "super-secret-bearer-token-9876543210"
	rawLog := "Authorization: Bearer " + secret + "\nCookie: devloop_ui_session=abc.123.deadbeef\nerror: syntax error at line 42 token=" + secret + "\n" + strings.Repeat("x", 500)
	sanitized := SanitizeLog(rawLog, 220, secret)
	if len(sanitized) > 220 {
		t.Fatalf("SanitizeLog length = %d, want <= 220", len(sanitized))
	}
	if strings.Contains(sanitized, secret) || strings.Contains(sanitized, "abc.123.deadbeef") {
		t.Fatalf("SanitizeLog leaked secret or cookie: %q", sanitized)
	}
	if !strings.Contains(sanitized, "[REDACTED]") {
		t.Fatalf("SanitizeLog missing [REDACTED] marker: %q", sanitized)
	}
}

func TestStoreCASConcurrencyLifecycleAndReceipts(t *testing.T) {
	watchDir := t.TempDir()
	stateDir := t.TempDir()
	tokPath := filepath.Join(stateDir, "pod.token")
	ts, err := NewTokenStore(tokPath)
	if err != nil {
		t.Fatalf("NewTokenStore: %v", err)
	}
	secretToken := readTokenFile(t, tokPath)

	if err := os.WriteFile(filepath.Join(watchDir, "rmsnorm.cu"), []byte(baselineRMSNormCU), 0o644); err != nil {
		t.Fatalf("seed watchDir: %v", err)
	}

	store, err := NewStore(StoreConfig{
		WatchDir: watchDir,
		StateDir: stateDir,
		PodTier:  TierKernel,
		Tokens:   ts,
	})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	slots := store.ListSlots()
	if len(slots) != 1 || slots[0].Name != "rmsnorm.cu" {
		t.Fatalf("scanned slots = %+v, want [rmsnorm.cu]", slots)
	}

	// Track agents on SSE bus.
	store.Bus().ConnectAgent("agent:a1", TransportLoopback, map[string]any{"client": "agent-a"})
	store.Bus().ConnectAgent("agent:b2", TransportLoopback, map[string]any{"client": "agent-b"})
	if agents := store.Bus().ActiveAgents(); len(agents) != 2 {
		t.Fatalf("ActiveAgents = %d, want 2", len(agents))
	}

	// First baseline edit establishes generation 1.
	gen1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:      "rmsnorm.cu",
		Source:    optimizedRMSNormCU,
		Actor:     "agent:a1",
		Transport: TransportLoopback,
		Intent:    "unroll inner loop",
	})
	if err != nil {
		t.Fatalf("gen1 SubmitEdit: %v", err)
	}
	if gen1.GenerationID != 1 {
		t.Fatalf("gen1 id = %d, want 1", gen1.GenerationID)
	}
	if _, err := store.RecordCompileResult(gen1.GenerationID, true, "ptxas info: 32 regs token="+secretToken, "+fma.rn.f32", "+FFMA", 18); err != nil {
		t.Fatalf("RecordCompileResult: %v", err)
	}
	if _, err := store.RecordPatched(gen1.GenerationID, 5); err != nil {
		t.Fatalf("RecordPatched: %v", err)
	}
	if _, err := store.RecordParity(gen1.GenerationID, ParityResult{Passed: true, MaxError: 1e-6, Matched: 26, Attempted: 26}, 40); err != nil {
		t.Fatalf("RecordParity: %v", err)
	}
	if _, err := store.RecordProfile(gen1.GenerationID, ProfileResult{P50MS: 0.42, GBS: 3200, Regs: 32}, 15); err != nil {
		t.Fatalf("RecordProfile: %v", err)
	}

	_, evCh, cancel := store.Bus().Subscribe(0)
	defer cancel()

	// Concurrent CAS race: both agents submit against ExpectedGeneration=1.
	var (
		wg       sync.WaitGroup
		startCh  = make(chan struct{})
		mu       sync.Mutex
		winners  []*GenerationRecord
		conflict []*ConflictError
	)

	submitRace := func(actor, bodyChange string) {
		defer wg.Done()
		<-startCh
		src := strings.Replace(optimizedRMSNormCU, "unroll 4", bodyChange, 1)
		rec, err := store.SubmitEdit(context.Background(), SubmitRequest{
			Slot:               "rmsnorm.cu",
			Source:             src,
			ExpectedGeneration: gen1.GenerationID,
			Actor:              actor,
			Transport:          TransportLoopback,
		})
		mu.Lock()
		defer mu.Unlock()
		if err != nil {
			var ce *ConflictError
			if errors.As(err, &ce) {
				conflict = append(conflict, ce)
				return
			}
			t.Errorf("actor %s unexpected error: %v", actor, err)
			return
		}
		winners = append(winners, rec)
	}

	wg.Add(2)
	go submitRace("agent:a1", "unroll 8")
	go submitRace("agent:b2", "unroll 2")
	close(startCh)
	wg.Wait()

	if len(winners) != 1 || len(conflict) != 1 {
		t.Fatalf("CAS race results: winners=%d conflicts=%d, want 1 and 1", len(winners), len(conflict))
	}
	if conflict[0].ExpectedGeneration != 1 || conflict[0].CurrentGeneration != winners[0].GenerationID {
		t.Fatalf("unexpected ConflictError fields: %+v (winner=%d)", conflict[0], winners[0].GenerationID)
	}

	// Verify SSE bus received both edit_submitted and conflict events.
	seenEdit := false
	seenConflict := false
	timeout := time.After(2 * time.Second)
	for !(seenEdit && seenConflict) {
		select {
		case ev := <-evCh:
			if ev.Type == EventEditSubmitted && ev.GenerationID == winners[0].GenerationID {
				seenEdit = true
			}
			if ev.Type == EventConflict && ev.Actor == conflict[0].Actor {
				seenConflict = true
			}
		case <-timeout:
			t.Fatalf("timed out waiting for SSE events (seenEdit=%v seenConflict=%v)", seenEdit, seenConflict)
		}
	}

	// Compile failure on winning edit MUST NOT alter serving_generation_id (still gen 1).
	if _, err := store.RecordCompileResult(winners[0].GenerationID, false, "nvrtc error: undefined symbol", "", "", 12); err != nil {
		t.Fatalf("RecordCompileResult(fail): %v", err)
	}
	slotSnap, _ := store.GetSlot("rmsnorm.cu")
	if slotSnap.ServingGeneration != gen1.GenerationID {
		t.Fatalf("serving_generation after compile_error = %d, want %d", slotSnap.ServingGeneration, gen1.GenerationID)
	}

	// Revert back to gen1 and verify restored_generation_id + watchDir file content.
	revGen, err := store.Revert(context.Background(), RevertRequest{
		Slot:               "rmsnorm.cu",
		TargetGeneration:   gen1.GenerationID,
		ExpectedGeneration: winners[0].GenerationID,
		Actor:              "agent:a1",
		Transport:          TransportLoopback,
	})
	if err != nil {
		t.Fatalf("Revert: %v", err)
	}
	if revGen.RestoredGeneration != gen1.GenerationID || revGen.Status != StatusReverted {
		t.Fatalf("unexpected revert record: %+v", revGen)
	}
	diskBytes, err := os.ReadFile(filepath.Join(watchDir, "rmsnorm.cu"))
	if err != nil || string(diskBytes) != optimizedRMSNormCU {
		t.Fatalf("watchDir file after revert did not match gen1 source")
	}

	// Record second profile and verify automatic diff_prev_ms calculation.
	profRec, err := store.RecordProfile(revGen.GenerationID, ProfileResult{P50MS: 0.35, GBS: 3600, Regs: 30}, 10)
	if err != nil {
		t.Fatalf("RecordProfile(revGen): %v", err)
	}
	if profRec.Profile == nil || profRec.Profile.DiffPrevMS == nil {
		t.Fatalf("expected auto diff_prev_ms on second profile")
	}
	if diff := *profRec.Profile.DiffPrevMS; diff > -0.06 || diff < -0.08 {
		t.Fatalf("diff_prev_ms = %v, want ~-0.07", diff)
	}

	// Verify receipts.jsonl exists, has monotonic generation_ids, and ZERO token leakage.
	receiptBytes, err := os.ReadFile(filepath.Join(stateDir, "receipts.jsonl"))
	if err != nil {
		t.Fatalf("read receipts.jsonl: %v", err)
	}
	if strings.Contains(string(receiptBytes), secretToken) {
		t.Fatalf("receipts.jsonl leaked bearer token!")
	}
	gotGen1, _ := store.GetGeneration(gen1.GenerationID)
	if strings.Contains(gotGen1.CompilerLog, secretToken) || !strings.Contains(gotGen1.CompilerLog, "[REDACTED]") {
		t.Fatalf("compiler log did not redact token: %q", gotGen1.CompilerLog)
	}

	store.Bus().DisconnectAgent("agent:b2")
	if agents := store.Bus().ActiveAgents(); len(agents) != 1 || agents[0].Actor != "agent:a1" {
		t.Fatalf("ActiveAgents after disconnect = %+v", agents)
	}
}

func TestSessionTxtarNotebookProfilesAndReplay(t *testing.T) {
	stateDir := t.TempDir()
	tokPath := filepath.Join(stateDir, "pod.token")
	ts, err := NewTokenStore(tokPath)
	if err != nil {
		t.Fatalf("NewTokenStore: %v", err)
	}
	secretToken := readTokenFile(t, tokPath)

	store, err := NewStore(StoreConfig{
		StateDir: stateDir,
		PodTier:  TierKernel,
		Tokens:   ts,
	})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if _, err := store.RegisterSlot("rmsnorm.cu", "", baselineRMSNormCU); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}

	// Cannot start a session above PodTier.
	if _, err := store.SessionStart("agent:a1", "escalate", SessionBase{}, TierCode); !errors.Is(err, ErrTierRaiseForbidden) {
		t.Fatalf("SessionStart above pod tier = %v, want ErrTierRaiseForbidden", err)
	}

	_, evCh, cancel := store.Bus().Subscribe(0)
	defer cancel()

	sid, err := store.SessionStart("agent:a1", "cut rmsnorm latency below 0.35ms", SessionBase{
		RepoCommit:  "8311f0f",
		ImageDigest: "sha256:abc123",
		Profile:     "gpu-dev",
		CUDACompat:  "base",
	}, TierKernel)
	if err != nil {
		t.Fatalf("SessionStart: %v", err)
	}

	// Add hypothesis and append two revisions (verify append-only history!).
	hid, err := store.HypothesisAdd(sid, "agent:a1",
		"FMA + loop unrolling cuts instruction stall",
		"p50 drops from 0.45ms to < 0.35ms",
		"if p50 stays >= 0.43ms with equal regs, H1 is wrong",
	)
	if err != nil || hid != "H1" {
		t.Fatalf("HypothesisAdd = (%q, %v), want H1", hid, err)
	}
	if err := store.HypothesisUpdate(sid, "agent:a1", hid, HypothesisRefuted, []string{"001"}, "attempt 001 failed compile"); err != nil {
		t.Fatalf("HypothesisUpdate 1: %v", err)
	}
	if err := store.HypothesisUpdate(sid, "agent:a1", hid, HypothesisSupported, []string{"002"}, "fixed typo, p50=0.33ms"); err != nil {
		t.Fatalf("HypothesisUpdate 2: %v", err)
	}

	// Attempt 001: intentional compile failure (MUST be preserved in notebook!).
	att1, err := store.AttemptBegin(sid, "agent:a1", hid, "Test H1 with aggressive unroll")
	if err != nil || att1 != "001" {
		t.Fatalf("AttemptBegin 1 = (%q, %v), want 001", att1, err)
	}
	if err := store.AttachQueryEvidence(sid, "agent:a1", QueryRecord{
		QuerySHA256: "e3b0c44298fc1c149afbf4c8996fb924",
		Engine:      "duckdb",
		Database:    "trace.duckdb",
		Rows:        14,
		Bytes:       2048,
		DurationMS:  3.4,
	}); err != nil {
		t.Fatalf("AttachQueryEvidence: %v", err)
	}
	badBodyCU := strings.Replace(baselineRMSNormCU, "sum += v * v;", "sum += v * v_typo;", 1)
	g1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:      "rmsnorm.cu",
		Source:    badBodyCU,
		Actor:     "agent:a1",
		Transport: TransportLoopback,
	})
	if err != nil {
		t.Fatalf("attempt 001 SubmitEdit: %v", err)
	}
	if _, err := store.RecordCompileResult(g1.GenerationID, false, "error: identifier v_typo is undefined token="+secretToken, "", "", 9); err != nil {
		t.Fatalf("attempt 001 RecordCompileResult: %v", err)
	}
	if err := store.AttemptEnd(sid, "agent:a1", att1, "compile error preserved"); err != nil {
		t.Fatalf("AttemptEnd 1: %v", err)
	}

	// Attempt 002: clean optimization + parity + content-addressed pprof & cudaprof profiles + acts_on findings.
	att2, err := store.AttemptBegin(sid, "agent:a1", hid, "Fix typo and use fmaf + unroll 4", "find-uncoalesced-01", "find-fma-02")
	if err != nil || att2 != "002" {
		t.Fatalf("AttemptBegin 2 = (%q, %v), want 002", att2, err)
	}
	g2, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "rmsnorm.cu",
		Source:             optimizedRMSNormCU,
		ExpectedGeneration: g1.GenerationID,
		Actor:              "agent:a1",
		Transport:          TransportLoopback,
	})
	if err != nil {
		t.Fatalf("attempt 002 SubmitEdit: %v", err)
	}
	if _, err := store.RecordCompileResult(g2.GenerationID, true, "ptxas: 0 spills", "", "", 11); err != nil {
		t.Fatalf("attempt 002 compile: %v", err)
	}
	if _, err := store.RecordPatched(g2.GenerationID, 3); err != nil {
		t.Fatalf("attempt 002 patch: %v", err)
	}
	if _, err := store.RecordParity(g2.GenerationID, ParityResult{Passed: true, MaxError: 2e-7, Matched: 8, Attempted: 8}, 25); err != nil {
		t.Fatalf("attempt 002 parity: %v", err)
	}

	pprofPayload := []byte("fake-gzip-pprof-binary-payload-0123456789")
	pprofSum := sha256.Sum256(pprofPayload)
	pprofSHA := hex.EncodeToString(pprofSum[:])
	pprofRef, err := store.AttachProfile(sid, att2, "pprof-cpu", pprofPayload, "top: rmsnorm_f32 0.33ms")
	if err != nil {
		t.Fatalf("AttachProfile pprof: %v", err)
	}
	wantPprofRel := fmt.Sprintf("profiles/%s/%s.pb.gz", pprofSHA[:2], pprofSHA)
	if pprofRef.Path != wantPprofRel || pprofRef.SHA256 != pprofSHA || pprofRef.Bytes != int64(len(pprofPayload)) {
		t.Fatalf("pprofRef = %+v, want path=%s", pprofRef, wantPprofRel)
	}
	if diskPprof, err := os.ReadFile(filepath.Join(stateDir, filepath.FromSlash(wantPprofRel))); err != nil || !bytes.Equal(diskPprof, pprofPayload) {
		t.Fatalf("content-addressed pprof missing/mismatch on disk: err=%v", err)
	}

	cudaPayload := []byte("fake-cudaprof-capture-binary")
	cudaSum := sha256.Sum256(cudaPayload)
	cudaSHA := hex.EncodeToString(cudaSum[:])
	cudaRef, err := store.AttachProfile(sid, att2, "cudaprof-capture", cudaPayload, "cudaprof: 3600 GB/s")
	if err != nil {
		t.Fatalf("AttachProfile cudaprof: %v", err)
	}
	wantCudaRel := fmt.Sprintf("captures/%s/capture.bin", cudaSHA)
	if cudaRef.Path != wantCudaRel {
		t.Fatalf("cudaRef.Path = %q, want %q", cudaRef.Path, wantCudaRel)
	}
	if diskCuda, err := os.ReadFile(filepath.Join(stateDir, filepath.FromSlash(wantCudaRel))); err != nil || !bytes.Equal(diskCuda, cudaPayload) {
		t.Fatalf("content-addressed cudaprof capture missing/mismatch on disk: err=%v", err)
	}

	if err := store.AttemptEnd(sid, "agent:a1", att2, "verified 0.33ms and 8/8 parity"); err != nil {
		t.Fatalf("AttemptEnd 2: %v", err)
	}
	if err := store.SendFeedback(sid, "agent:a1", "FMA unroll worked", "keep gen2", g2.ReceiptID); err != nil {
		t.Fatalf("SendFeedback: %v", err)
	}
	if err := store.SendAdviseFeedback(sid, "agent:a1", "find-uncoalesced-01", FeedbackCorrection, "false positive", "", g2.ReceiptID); !errors.Is(err, ErrInvalidFeedback) {
		t.Fatalf("correction without evidence = %v, want ErrInvalidFeedback", err)
	}
	if err := store.SendAdviseFeedback(sid, "agent:a1", "find-uncoalesced-01", FeedbackCorrection, "threshold fired on healthy kernel", "attempt:002 capture:"+cudaSHA, g2.ReceiptID); err != nil {
		t.Fatalf("SendAdviseFeedback(correction): %v", err)
	}
	if err := store.SendAdviseFeedback(sid, "agent:a1", "find-fma-02", FeedbackSuggestion, "suggest fmaf fusion earlier", "", g2.ReceiptID); err != nil {
		t.Fatalf("SendAdviseFeedback(suggestion): %v", err)
	}
	if err := store.SessionConclude(sid, "agent:a1", "Kept attempt 002: p50 0.45ms -> 0.33ms, parity 8/8."); err != nil {
		t.Fatalf("SessionConclude: %v", err)
	}

	list := store.SessionList()
	if len(list) != 1 || list[0].AttemptCount != 2 || !list[0].Concluded {
		t.Fatalf("SessionList = %+v", list)
	}
	snap, ok := store.SessionRead(sid)
	if !ok {
		t.Fatalf("SessionRead returned not found")
	}
	if len(snap.Meta.Queries) != 1 || snap.Meta.Queries[0].Engine != "duckdb" || snap.Meta.Queries[0].QuerySHA256 != "e3b0c44298fc1c149afbf4c8996fb924" {
		t.Fatalf("SessionMeta.Queries = %+v", snap.Meta.Queries)
	}
	if len(snap.Hypotheses) != 1 || len(snap.Hypotheses[0].Revisions) != 3 {
		t.Fatalf("expected 3 append-only hypothesis revisions (open, refuted, supported), got %+v", snap.Hypotheses)
	}
	if snap.Hypotheses[0].Revisions[0].Status != HypothesisOpen ||
		snap.Hypotheses[0].Revisions[1].Status != HypothesisRefuted ||
		snap.Hypotheses[0].Revisions[2].Status != HypothesisSupported {
		t.Fatalf("append-only revision history corrupted: %+v", snap.Hypotheses[0].Revisions)
	}

	// Export txtar and verify layout, query provenance, binary omission, and secret redaction.
	txtarPath, txtarBytes, err := store.SessionExportTxtar(sid)
	if err != nil {
		t.Fatalf("SessionExportTxtar: %v", err)
	}
	if txtarPath == "" {
		t.Fatalf("expected non-empty txtar path on disk")
	}
	txtarStr := string(txtarBytes)
	for _, wantSection := range []string{
		"-- session.json --",
		"-- hypotheses.md --",
		"-- attempts/001/intent.md --",
		"-- attempts/001/patch.diff --",
		"-- attempts/001/result.json --",
		"-- attempts/001/log.txt --",
		"-- attempts/002/intent.md --",
		"-- attempts/002/patch.diff --",
		"-- attempts/002/result.json --",
		"-- attempts/002/profile-summary.txt --",
		"-- attempts/002/profiles.json --",
		"-- feedback.jsonl --",
		"-- conclusion.md --",
	} {
		if !strings.Contains(txtarStr, wantSection) {
			t.Errorf("exported txtar missing section %q", wantSection)
		}
	}
	for _, wantText := range []string{
		`"engine": "duckdb"`,
		`"query_sha256": "e3b0c44298fc1c149afbf4c8996fb924"`,
		"Acts-On: find-uncoalesced-01, find-fma-02",
		`"acts_on"`,
		`"finding_id":"find-uncoalesced-01"`,
		`"kind":"correction"`,
		`"evidence":"attempt:002 capture:`,
	} {
		if !strings.Contains(txtarStr, wantText) {
			t.Errorf("exported txtar missing text %q", wantText)
		}
	}
	if strings.Contains(txtarStr, secretToken) {
		t.Fatalf("exported txtar leaked bearer token!")
	}
	if strings.Contains(txtarStr, string(pprofPayload)) || strings.Contains(txtarStr, string(cudaPayload)) {
		t.Fatalf("exported txtar embedded raw profile binary bytes instead of content-addressed refs!")
	}

	sessionEvents := 0
drain:
	for {
		select {
		case ev := <-evCh:
			if ev.Type == EventSessionEvent {
				sessionEvents++
			}
		default:
			break drain
		}
	}
	if sessionEvents < 9 {
		t.Fatalf("expected >= 9 session_event SSE events, got %d", sessionEvents)
	}

	// ReplaySession: re-apply each attempt's patch.diff sequentially onto baseline and verify!
	curSrc := baselineRMSNormCU
	report, err := ReplaySession(context.Background(), txtarBytes, ReplayRunnerFunc(func(ctx context.Context, base SessionBase, att ReplayAttemptInput) (ReplayAttemptOutcome, error) {
		if base.RepoCommit != "8311f0f" {
			return ReplayAttemptOutcome{}, fmt.Errorf("unexpected base commit %q", base.RepoCommit)
		}
		patched, err := ApplyUnifiedDiff(curSrc, att.PatchDiff)
		if err != nil {
			return ReplayAttemptOutcome{AttemptID: att.AttemptID, Passed: false, Status: StatusCompileError, Error: err.Error()}, nil
		}
		curSrc = patched
		if strings.Contains(patched, "v_typo") {
			return ReplayAttemptOutcome{AttemptID: att.AttemptID, Passed: false, Status: StatusCompileError, Details: "reproduced compile error"}, nil
		}
		if err := VerifySignatureLock(baselineRMSNormCU, patched); err != nil {
			return ReplayAttemptOutcome{AttemptID: att.AttemptID, Passed: false, Status: StatusCompileError, Error: err.Error()}, nil
		}
		return ReplayAttemptOutcome{AttemptID: att.AttemptID, Passed: true, Status: StatusOK, Details: "patched & verified"}, nil
	}))
	if err != nil {
		t.Fatalf("ReplaySession: %v", err)
	}
	if len(report.Attempts) != 2 {
		t.Fatalf("ReplayReport attempts = %d, want 2", len(report.Attempts))
	}
	if report.Attempts[0].AttemptID != "001" || report.Attempts[0].Passed {
		t.Fatalf("attempt 001 replay = %+v, want failed compile", report.Attempts[0])
	}
	if report.Attempts[1].AttemptID != "002" || !report.Attempts[1].Passed {
		t.Fatalf("attempt 002 replay = %+v, want passed", report.Attempts[1])
	}
	if curSrc != optimizedRMSNormCU {
		t.Fatalf("replayed source did not match final optimized source!\ngot:\n%s\nwant:\n%s", curSrc, optimizedRMSNormCU)
	}
}

func TestEventBusReplayAndRevertConflict(t *testing.T) {
	bus := NewEventBus(4)
	for i := 0; i < 6; i++ {
		bus.Publish(Event{Type: EventEditSubmitted, GenerationID: int64(i + 1)})
	}
	replay, ch, cancel := bus.Subscribe(4)
	defer cancel()
	if len(replay) != 2 || replay[0].Seq != 5 || replay[1].Seq != 6 {
		t.Fatalf("Subscribe(4) replay = %+v, want seqs [5, 6]", replay)
	}
	bus.Publish(Event{Type: EventPatched, GenerationID: 7})
	select {
	case ev := <-ch:
		if ev.Seq != 7 || ev.Type != EventPatched {
			t.Fatalf("live event = %+v, want seq=7 patched", ev)
		}
	case <-time.After(time.Second):
		t.Fatalf("timed out waiting for live event")
	}

	store, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if _, err := store.RegisterSlot("rmsnorm.cu", "", baselineRMSNormCU); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}
	g1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:      "rmsnorm.cu",
		Source:    optimizedRMSNormCU,
		Actor:     "agent:a1",
		Transport: TransportLoopback,
	})
	if err != nil {
		t.Fatalf("SubmitEdit: %v", err)
	}
	_, err = store.Revert(context.Background(), RevertRequest{
		Slot:               "rmsnorm.cu",
		TargetGeneration:   0,
		ExpectedGeneration: g1.GenerationID + 99,
		Actor:              "agent:b2",
		Transport:          TransportLoopback,
	})
	var ce *ConflictError
	if !errors.As(err, &ce) || ce.CurrentGeneration != g1.GenerationID {
		t.Fatalf("Revert with stale ExpectedGeneration = %v, want ConflictError(current=%d)", err, g1.GenerationID)
	}
}

func TestExtractCUDASignaturesSkipsMacrosAndScanWatchDirAllowsSiblingCUH(t *testing.T) {
	macroSrc := `
#define KERNEL_A(NAME, T) \
    extern "C" __global__ void NAME(const T* x, float* out, int n) { \
        out[0] = (float)x[0]; \
    }
#define KERNEL_B(NAME) \
    extern "C" __global__ void NAME(const unsigned short* w, float* out, int n, int r) { \
        out[0] = (float)w[0]; \
    }

extern "C" __global__ void real_kernel(const float* in, float* out, int n) {
    if (threadIdx.x < n) out[threadIdx.x] = in[threadIdx.x];
}
`
	sigs, err := ExtractCUDASignatures(macroSrc)
	if err != nil {
		t.Fatalf("ExtractCUDASignatures(macroSrc): %v", err)
	}
	if len(sigs) != 1 || sigs[0].Name != "real_kernel" {
		t.Fatalf("ExtractCUDASignatures(macroSrc) = %+v, want [real_kernel]", sigs)
	}

	watchDir := t.TempDir()
	commonCUH := `#pragma once
#define MAKE_HELPER_KERNEL(NAME) \
    extern "C" __global__ void NAME(float* p) { p[0] = 0.0f; }
__device__ __forceinline__ float clamp_eps(float v, float eps) { return v + eps; }
`
	kernelCU := `#include <cuda_runtime.h>
#include "common.cuh"

extern "C" __global__ void scaled_copy(const float* in, float* out, int n, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = clamp_eps(in[i], eps);
}
`
	if err := os.WriteFile(filepath.Join(watchDir, "common.cuh"), []byte(commonCUH), 0o644); err != nil {
		t.Fatalf("write common.cuh: %v", err)
	}
	if err := os.WriteFile(filepath.Join(watchDir, "scaled_copy.cu"), []byte(kernelCU), 0o644); err != nil {
		t.Fatalf("write scaled_copy.cu: %v", err)
	}

	store, err := NewStore(StoreConfig{
		WatchDir: watchDir,
		PodTier:  TierKernel,
	})
	if err != nil {
		t.Fatalf("NewStore(WatchDir) failed: %v", err)
	}
	if len(store.ListSlots()) != 2 {
		t.Fatalf("registered %d slots, want 2 (common.cuh + scaled_copy.cu)", len(store.ListSlots()))
	}

	// Submitting an edit that includes sibling common.cuh must succeed.
	edited := strings.Replace(kernelCU, "clamp_eps(in[i], eps)", "clamp_eps(in[i] * 1.0f, eps)", 1)
	if _, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:      "scaled_copy.cu",
		Source:    edited,
		Actor:     "agent:a1",
		Transport: TransportLoopback,
	}); err != nil {
		t.Fatalf("SubmitEdit with sibling .cuh include failed: %v", err)
	}

	// Including a non-sibling header must still be rejected.
	badInc := strings.Replace(kernelCU, `"common.cuh"`, `"unlisted.cuh"`, 1)
	if _, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:      "scaled_copy.cu",
		Source:    badInc,
		Actor:     "agent:a1",
		Transport: TransportLoopback,
	}); !errors.Is(err, ErrInvalidKernelSource) {
		t.Fatalf("SubmitEdit with unlisted .cuh = %v, want ErrInvalidKernelSource", err)
	}
}

func TestAttemptActsOnPreEditLockEnforcement(t *testing.T) {
	store, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if _, err := store.RegisterSlot("rmsnorm.cu", "", baselineRMSNormCU); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}

	sid, err := store.SessionStart("agent:a1", "enforce pre-edit acts_on lock", SessionBase{}, TierKernel)
	if err != nil {
		t.Fatalf("SessionStart: %v", err)
	}

	// Attempt 001: declare acts_on BEFORE edit (including updating via SetAttemptActsOn
	// after query evidence, still prior to SubmitEdit).
	att1, err := store.AttemptBegin(sid, "agent:a1", "explore", "pre-edit declaration", "find-initial")
	if err != nil {
		t.Fatalf("AttemptBegin 1: %v", err)
	}
	if err := store.AttachQueryEvidence(sid, "agent:a1", QueryRecord{
		QuerySHA256: "sha256:preedit",
		Engine:      "local_fallback",
		Rows:        3,
		DurationMS:  1.2,
	}); err != nil {
		t.Fatalf("AttachQueryEvidence: %v", err)
	}

	snap, ok := store.SessionRead(sid)
	if !ok || len(snap.Attempts) != 1 || snap.Attempts[0].EditAttached() {
		t.Fatalf("expected EditAttached()=false before SubmitEdit, got %+v", snap)
	}

	// Updating acts_on BEFORE edit attaches is permitted.
	if err := store.SetAttemptActsOn(sid, "agent:a1", att1, "find-uncoalesced-01", "find-pdl-02"); err != nil {
		t.Fatalf("SetAttemptActsOn before edit failed: %v", err)
	}

	// Now attach an edit via SubmitEdit.
	g1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:      "rmsnorm.cu",
		Source:    optimizedRMSNormCU,
		Actor:     "agent:a1",
		Transport: TransportLoopback,
		Intent:    "unroll rmsnorm",
	})
	if err != nil {
		t.Fatalf("SubmitEdit: %v", err)
	}

	snap, _ = store.SessionRead(sid)
	if !snap.Attempts[0].EditAttached() {
		t.Fatalf("expected EditAttached()=true after SubmitEdit")
	}

	// Post-hoc mutation of acts_on AFTER edit attaches MUST return ErrActsOnAfterEdit.
	if err := store.SetAttemptActsOn(sid, "agent:a1", att1, "find-post-hoc-99"); !errors.Is(err, ErrActsOnAfterEdit) {
		t.Fatalf("SetAttemptActsOn after SubmitEdit = %v, want ErrActsOnAfterEdit", err)
	}

	snap, _ = store.SessionRead(sid)
	gotActs := strings.Join(snap.Attempts[0].ActsOn, ",")
	if gotActs != "find-uncoalesced-01,find-pdl-02" {
		t.Fatalf("ActsOn mutated after edit: got %q, want %q", gotActs, "find-uncoalesced-01,find-pdl-02")
	}
	if snap.Attempts[0].Result == nil || strings.Join(snap.Attempts[0].Result.ActsOn, ",") != "find-uncoalesced-01,find-pdl-02" {
		t.Fatalf("AttemptResult.ActsOn mismatch: %+v", snap.Attempts[0].Result)
	}
	if err := store.AttemptEnd(sid, "agent:a1", att1, "done"); err != nil {
		t.Fatalf("AttemptEnd 1: %v", err)
	}

	// Attempt 002: opened WITHOUT acts_on, then edited -> post-hoc claim MUST fail with ErrActsOnAfterEdit.
	att2, err := store.AttemptBegin(sid, "agent:a1", "explore", "edit without declaring acts_on")
	if err != nil {
		t.Fatalf("AttemptBegin 2: %v", err)
	}
	if _, err := store.Revert(context.Background(), RevertRequest{
		Slot:               "rmsnorm.cu",
		TargetGeneration:   g1.GenerationID,
		ExpectedGeneration: g1.GenerationID,
		Actor:              "agent:a1",
		Transport:          TransportLoopback,
	}); err != nil {
		t.Fatalf("Revert: %v", err)
	}
	if err := store.SetAttemptActsOn(sid, "agent:a1", att2, "find-retroactive-claim"); !errors.Is(err, ErrActsOnAfterEdit) {
		t.Fatalf("SetAttemptActsOn after Revert = %v, want ErrActsOnAfterEdit", err)
	}
	snap, _ = store.SessionRead(sid)
	if len(snap.Attempts[1].ActsOn) != 0 {
		t.Fatalf("retroactive acts_on leaked onto attempt 002: %+v", snap.Attempts[1].ActsOn)
	}
}
