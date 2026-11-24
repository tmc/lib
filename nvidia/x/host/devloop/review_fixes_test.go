package devloop

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// HIGH #1: #include bypass via backslash line continuations + #import/#embed rejection.
func TestValidateKernelSourcePreprocessorBypass(t *testing.T) {
	cases := []struct {
		name string
		src  string
	}{
		{
			name: "backslash_lf_split_include",
			src:  "#inc\\\nlude \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "backslash_lf_after_hash",
			src:  "#\\\ninclude <secret.h>\n__global__ void f() {}\n",
		},
		{
			name: "backslash_crlf_split_include",
			src:  "#inc\\\r\nlude \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "backslash_crlf_header_split",
			src:  "#include \\\r\n\"../secret.h\"\n__global__ void f() {}\n",
		},
		{
			name: "hash_import",
			src:  "#import \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "hash_import_angle",
			src:  "#import <stdio.h>\n__global__ void f() {}\n",
		},
		{
			name: "hash_embed",
			src:  "#embed \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "backslash_split_import",
			src:  "#imp\\\nort \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "backslash_split_embed",
			src:  "#emb\\\ned \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "backslash_split_include_next",
			src:  "#include_\\\nnext <math.h>\n__global__ void f() {}\n",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateKernelSource("rmsnorm.cu", tc.src, DefaultAllowedIncludes, 0)
			if !errors.Is(err, ErrInvalidKernelSource) {
				t.Fatalf("ValidateKernelSource(%s) = %v, want ErrInvalidKernelSource", tc.name, err)
			}
		})
	}
}

// HIGH #2: #define stripping bypasses signature lock + VerifySignatureLock omits ExternC.
func TestVerifySignatureLockDefineBypassAndExternC(t *testing.T) {
	nonExternBase := `#include <cuda_runtime.h>
__global__ void plain_kernel(const float* x, float* y, int n) {
    if (threadIdx.x < n) y[threadIdx.x] = x[threadIdx.x];
}
`
	cases := []struct {
		name string
		base string
		cand string
	}{
		{
			name: "define_redefines_float_to_double",
			base: baselineRMSNormCU,
			cand: "#define float double\n" + baselineRMSNormCU,
		},
		{
			name: "define_redefines_kernel_name",
			base: baselineRMSNormCU,
			cand: "#define rmsnorm_f32 other_kernel\n" + baselineRMSNormCU,
		},
		{
			name: "define_strips_global_qualifier",
			base: baselineRMSNormCU,
			cand: "#define __global__\n" + baselineRMSNormCU,
		},
		{
			name: "define_strips_const_qualifier",
			base: baselineRMSNormCU,
			cand: "#define const\n" + baselineRMSNormCU,
		},
		{
			name: "define_hides_extra_global_kernel",
			base: baselineRMSNormCU,
			cand: "#define HIDDEN __global__\n" + baselineRMSNormCU + "\nHIDDEN void rogue_kernel(int n) {}\n",
		},
		{
			name: "define_token_paste_bypass",
			base: baselineRMSNormCU,
			cand: "#define PASTE(a, b) a##b\n" + baselineRMSNormCU + "\nPASTE(__glo, bal__) void rogue_kernel(int n) {}\n",
		},
		{
			name: "define_with_line_continuation",
			base: baselineRMSNormCU,
			cand: "#def\\\nine float double\n" + baselineRMSNormCU,
		},
		{
			name: "remove_extern_c",
			base: baselineRMSNormCU,
			cand: strings.Replace(baselineRMSNormCU, `extern "C" `, "", 1),
		},
		{
			name: "add_extern_c",
			base: nonExternBase,
			cand: strings.Replace(nonExternBase, "__global__", `extern "C" __global__`, 1),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := VerifySignatureLock(tc.base, tc.cand)
			if !errors.Is(err, ErrSignatureMismatch) {
				t.Fatalf("VerifySignatureLock(%s) = %v, want ErrSignatureMismatch", tc.name, err)
			}
		})
	}

	// Legitimate numeric constant #define must still pass.
	legitCand := "#define BLOCK_SIZE 256\n" + optimizedRMSNormCU
	if err := VerifySignatureLock(baselineRMSNormCU, legitCand); err != nil {
		t.Fatalf("legitimate #define BLOCK_SIZE 256 rejected: %v", err)
	}
}

// Round-2 HIGH: stripCComments must not emit newlines inside /* */ block comments,
// and digraphs (%:, %:%:) must be handled identically to # / ## across both
// ValidateKernelSource and VerifySignatureLock.
func TestRound2BlockCommentAndDigraphPreprocessorBypass(t *testing.T) {
	includeBypassCases := []struct {
		name string
		src  string
	}{
		{
			name: "hash_multiline_block_comment_include",
			src:  "#/*\n*/include \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "digraph_multiline_block_comment_include",
			src:  "%:/*\n*/include \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "digraph_include",
			src:  "%:include \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "digraph_multiline_block_comment_import",
			src:  "%:/*\n*/import \"/etc/passwd\"\n__global__ void f() {}\n",
		},
		{
			name: "digraph_multiline_block_comment_embed",
			src:  "%:/*\n*/embed \"/etc/passwd\"\n__global__ void f() {}\n",
		},
	}

	for _, tc := range includeBypassCases {
		t.Run("validate/"+tc.name, func(t *testing.T) {
			err := ValidateKernelSource("rmsnorm.cu", tc.src, DefaultAllowedIncludes, 0)
			if !errors.Is(err, ErrInvalidKernelSource) {
				t.Fatalf("ValidateKernelSource(%s) = %v, want ErrInvalidKernelSource", tc.name, err)
			}
		})
	}

	sigLockBypassCases := []struct {
		name string
		cand string
	}{
		{
			name: "hash_multiline_block_comment_define",
			cand: "#/*\n*/define float double\n" + baselineRMSNormCU,
		},
		{
			name: "digraph_multiline_block_comment_define",
			cand: "%:/*\n*/define float double\n" + baselineRMSNormCU,
		},
		{
			name: "digraph_token_paste_in_define",
			cand: "#define FOO(a, b) a %:%: b\n" + baselineRMSNormCU,
		},
		{
			name: "digraph_directive_and_token_paste",
			cand: "%:define FOO(a, b) a %:%: b\n" + baselineRMSNormCU,
		},
		{
			name: "digraph_stringize_in_define",
			cand: "#define STR(x) %:x\n" + baselineRMSNormCU,
		},
		{
			name: "multiline_comment_before_forbidden_body_token",
			cand: "#define HIDDEN /*\n*/ __global__\n" + baselineRMSNormCU,
		},
		{
			name: "hash_multiline_block_comment_undef",
			cand: "#/*\n*/undef rmsnorm_f32\n" + baselineRMSNormCU,
		},
		{
			name: "digraph_multiline_block_comment_undef",
			cand: "%:/*\n*/undef rmsnorm_f32\n" + baselineRMSNormCU,
		},
	}

	for _, tc := range sigLockBypassCases {
		t.Run("siglock/"+tc.name, func(t *testing.T) {
			err := VerifySignatureLock(baselineRMSNormCU, tc.cand)
			if !errors.Is(err, ErrSignatureMismatch) {
				t.Fatalf("VerifySignatureLock(%s) = %v, want ErrSignatureMismatch", tc.name, err)
			}
		})
	}

	// Positive regression: multi-line block comment and // line comment before valid code still pass.
	legitWithComments := "/* multi-line\n * header comment\n */\n// line comment\n" + optimizedRMSNormCU
	if err := ValidateKernelSource("rmsnorm.cu", legitWithComments, DefaultAllowedIncludes, 0); err != nil {
		t.Fatalf("ValidateKernelSource rejected valid source with comments: %v", err)
	}
	if err := VerifySignatureLock(baselineRMSNormCU, legitWithComments); err != nil {
		t.Fatalf("VerifySignatureLock rejected valid source with comments: %v", err)
	}
}

// HIGH #3: HTTPGuard path traversal, default Origin rejection on mutations, tailnet https://, MaxBytesReader, security headers.
func TestHTTPGuardPathTraversalOriginDefaultsTailnetAndHeaders(t *testing.T) {
	ts, err := NewTokenStore("")
	if err != nil {
		t.Fatalf("NewTokenStore: %v", err)
	}
	token := string(ts.token)
	cookie := ts.MintSessionCookie("human:bob", time.Hour)

	mux := http.NewServeMux()
	mux.Handle("/ui/", RequireTier(TierObserve)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ai, _ := AuthFromContext(r.Context())
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"tier":           ai.EffectiveTier,
			"transport":      ai.Transport,
			"browser_origin": ai.BrowserOrigin,
		})
	})))
	mux.Handle("/api/status", RequireTier(TierObserve)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"secret":"api-status"}`))
	})))
	mux.Handle("/api/code", RequireTier(TierCode)(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})))

	guard := HTTPGuard(GuardConfig{
		PodTier:   TierCode,
		Transport: TransportLoopback,
		Port:      31000,
		Tokens:    ts,
	})(mux)

	// 1. Cookie auth on /ui/../api/status MUST be rejected (400 or 401/403, never 200!).
	req := httptest.NewRequest(http.MethodGet, "/ui/../api/status", nil)
	req.Host = "127.0.0.1:31000"
	req.AddCookie(cookie)
	rec := httptest.NewRecorder()
	guard.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("cookie auth on /ui/../api/status: status = %d, want 400 (body=%s)", rec.Code, rec.Body.String())
	}

	// 2. Default GuardConfig MUST reject browser POST with Origin (both cross-site AND same-origin) on non-/mcp mutations.
	for _, origin := range []string{"https://evil.example", "http://127.0.0.1:31000"} {
		req := httptest.NewRequest(http.MethodPost, "/api/code", strings.NewReader(`{}`))
		req.Host = "127.0.0.1:31000"
		req.Header.Set("Authorization", "Bearer "+token)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Origin", origin)
		rec := httptest.NewRecorder()
		guard.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("default guard POST /api/code with Origin=%q: status = %d, want 403", origin, rec.Code)
		}
	}

	// 3. Tailnet addHost must allow https:// origin for tailnet hostnames (not misclassify as cross-site).
	tailnetGuard := HTTPGuard(GuardConfig{
		PodTier:      TierCode,
		Transport:    TransportTailnet,
		AllowedHosts: []string{"gpu-node.tailnet.ts.net"},
		Tokens:       ts,
	})(mux)
	req = httptest.NewRequest(http.MethodGet, "/ui/", nil)
	req.Host = "gpu-node.tailnet.ts.net"
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Origin", "https://gpu-node.tailnet.ts.net")
	rec = httptest.NewRecorder()
	tailnetGuard.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("tailnet GET /ui/ with https origin: status = %d, want 200", rec.Code)
	}
	var tailnetResp map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &tailnetResp); err != nil {
		t.Fatalf("decode tailnetResp: %v", err)
	}
	if tailnetResp["transport"] != string(TransportTailnet) {
		t.Fatalf("tailnet https origin misclassified transport = %v, want tailnet", tailnetResp["transport"])
	}

	// 4. Oversized mutation body must be rejected (both Content-Length and streaming MaxBytesReader).
	bigBody := `{"data":"` + strings.Repeat("a", 5*1024*1024) + `"}`
	req = httptest.NewRequest(http.MethodPost, "/api/code", strings.NewReader(bigBody))
	req.Host = "127.0.0.1:31000"
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	guard.ServeHTTP(rec, req)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("oversized mutation body: status = %d, want 413", rec.Code)
	}

	var maxBytesErr *http.MaxBytesError
	streamGuard := HTTPGuard(GuardConfig{
		PodTier:              TierCode,
		Transport:            TransportLoopback,
		Port:                 31000,
		Tokens:               ts,
		MaxMutationBodyBytes: 64,
	})(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, err := io.ReadAll(r.Body)
		if errors.As(err, &maxBytesErr) {
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	streamReq := httptest.NewRequest(http.MethodPost, "/api/code", io.NopCloser(strings.NewReader(strings.Repeat("x", 128))))
	streamReq.ContentLength = -1
	streamReq.Host = "127.0.0.1:31000"
	streamReq.Header.Set("Authorization", "Bearer "+token)
	streamReq.Header.Set("Content-Type", "application/json")
	streamRec := httptest.NewRecorder()
	streamGuard.ServeHTTP(streamRec, streamReq)
	if streamRec.Code != http.StatusRequestEntityTooLarge || maxBytesErr == nil {
		t.Fatalf("streaming oversized body not capped by MaxBytesReader: status=%d err=%v", streamRec.Code, maxBytesErr)
	}

	// 5. Security response headers must be set on guarded responses.
	req = httptest.NewRequest(http.MethodGet, "/ui/", nil)
	req.Host = "127.0.0.1:31000"
	req.AddCookie(cookie)
	rec = httptest.NewRecorder()
	guard.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /ui/: status = %d, want 200", rec.Code)
	}
	if got := rec.Header().Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q, want no-store", got)
	}
	if got := rec.Header().Get("X-Content-Type-Options"); got != "nosniff" {
		t.Fatalf("X-Content-Type-Options = %q, want nosniff", got)
	}
	if got := rec.Header().Get("Content-Security-Policy"); got == "" || !strings.Contains(got, "default-src 'none'") {
		t.Fatalf("Content-Security-Policy = %q, want strict CSP with default-src 'none'", got)
	}
}

// HIGH #4: ParseTxtar skips ValidateSafeRelPath; FormatTxtar does not escape -- name -- lines.
func TestTxtarPathTraversalAndMarkerInjection(t *testing.T) {
	// 1. ParseTxtar must reject unsafe / traversal / absolute filenames.
	for _, badArchive := range []string{
		"-- ../../etc/passwd --\nroot:x:0:0\n",
		"-- /etc/passwd --\nroot:x:0:0\n",
		"-- sub\\evil.txt --\nbad\n",
	} {
		if _, err := ParseTxtar([]byte(badArchive)); !errors.Is(err, ErrUnsafePath) {
			t.Fatalf("ParseTxtar(%q) = %v, want ErrUnsafePath", badArchive, err)
		}
	}

	// 2. FormatTxtar -> ParseTxtar must prevent marker injection and round-trip losslessly.
	injectedContent := "line1\n-- injected.txt --\nmalicious payload\n\\-- already-escaped.txt --\nline2\n"
	orig := []TxtarFile{
		{Name: "notes.md", Data: []byte(injectedContent)},
		{Name: "real.txt", Data: []byte("ok\n")},
	}
	encoded := FormatTxtar(orig)
	parsed, err := ParseTxtar(encoded)
	if err != nil {
		t.Fatalf("ParseTxtar(FormatTxtar): %v", err)
	}
	if len(parsed) != len(orig) {
		t.Fatalf("marker injection! ParseTxtar produced %d files, want %d: %+v", len(parsed), len(orig), parsed)
	}
	if parsed[0].Name != "notes.md" || string(parsed[0].Data) != injectedContent {
		t.Fatalf("notes.md round-trip mismatch:\ngot:  %q\nwant: %q", string(parsed[0].Data), injectedContent)
	}
	if parsed[1].Name != "real.txt" || string(parsed[1].Data) != "ok\n" {
		t.Fatalf("real.txt round-trip mismatch: %+v", parsed[1])
	}
}

// HIGH #5: CAS skipped at gen 0, compileCache poisoned while StatusPending, Store vs SlotRegistry split-brain.
func TestCASZeroGenerationCompileCachePendingAndSplitBrain(t *testing.T) {
	store, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if _, err := store.RegisterSlot("rmsnorm.cu", "", baselineRMSNormCU); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}

	// Advance rmsnorm.cu to generation 1, then generation 2.
	g1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "rmsnorm.cu",
		Source:             optimizedRMSNormCU,
		ExpectedGeneration: 0,
		Actor:              "agent:a1",
	})
	if err != nil {
		t.Fatalf("gen1 SubmitEdit: %v", err)
	}
	srcV2 := strings.Replace(optimizedRMSNormCU, "unroll 4", "unroll 8", 1)
	g2, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "rmsnorm.cu",
		Source:             srcV2,
		ExpectedGeneration: g1.GenerationID,
		Actor:              "agent:a1",
	})
	if err != nil {
		t.Fatalf("gen2 SubmitEdit: %v", err)
	}

	// 1. SubmitEdit with ExpectedGeneration==0 when current generation is 2 MUST fail CAS!
	if _, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "rmsnorm.cu",
		Source:             baselineRMSNormCU,
		ExpectedGeneration: 0,
		Actor:              "agent:stale",
	}); !errors.Is(err, ErrConflict) {
		t.Fatalf("Store.SubmitEdit with ExpectedGeneration=0 at gen %d: got %v, want ErrConflict", g2.GenerationID, err)
	}

	// 2. Revert with ExpectedGeneration==0 when current generation is 2 MUST fail CAS!
	if _, err := store.Revert(context.Background(), RevertRequest{
		Slot:               "rmsnorm.cu",
		TargetGeneration:   0,
		ExpectedGeneration: 0,
		Actor:              "agent:stale",
	}); !errors.Is(err, ErrConflict) {
		t.Fatalf("Store.Revert with ExpectedGeneration=0 at gen %d: got %v, want ErrConflict", g2.GenerationID, err)
	}

	// 3. SlotRegistry: CAS at 0, compileCache NOT poisoned while StatusPending, and Store/SlotRegistry unified!
	store2, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore2: %v", err)
	}
	reg, err := NewSlotRegistry(SlotRegistryConfig{Store: store2})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	registerSampleSlots(t, reg)

	// Split-brain check: slot registered via SlotRegistry MUST be visible in Store!
	if _, ok := store2.GetSlot("gather_topk"); !ok {
		t.Fatalf("split-brain: slot registered in SlotRegistry is missing from Store")
	}

	gslot, _ := reg.GetSlot("gather_topk")
	newSrc := strings.Replace(gslot.BaselineSource, "float val = __bfloat162float(src[col]) * weight;", "float val = __bfloat162float(src[col]) * weight + 0.0f;", 1)
	edit1, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		Source:             newSrc,
		ExpectedGeneration: 0,
		Actor:              "agent:opt",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit 1: %v", err)
	}
	if edit1.RecompileSkipped {
		t.Fatalf("new uncompiled source had RecompileSkipped=true")
	}

	// Split-brain check: Store must see the updated CurrentGeneration!
	storeSlot, ok := store2.GetSlot("gather_topk")
	if !ok || storeSlot.CurrentGeneration != edit1.GenerationID {
		t.Fatalf("split-brain: store CurrentGeneration=%v, want %d", storeSlot, edit1.GenerationID)
	}

	// compileCache check: while edit1 is still StatusPending (NOT compiled), a launch tweak MUST NOT skip recompile!
	cfg2 := gslot.LaunchConfig
	cfg2.MaxRegs = 48
	edit2, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		LaunchConfig:       &cfg2,
		ExpectedGeneration: edit1.GenerationID,
		Actor:              "agent:opt",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit 2: %v", err)
	}
	if edit2.RecompileSkipped {
		t.Fatalf("compileCache poisoned while StatusPending: edit2 unexpectedly skipped recompile!")
	}

	// SlotRegistry CAS with ExpectedGeneration==0 when current gen is edit2.GenerationID MUST fail!
	if _, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		LaunchConfig:       &gslot.LaunchConfig,
		ExpectedGeneration: 0,
		Actor:              "agent:stale",
	}); !errors.Is(err, ErrConflict) {
		t.Fatalf("SlotRegistry.SubmitSlotEdit with ExpectedGeneration=0 at gen %d: got %v, want ErrConflict", edit2.GenerationID, err)
	}

	// Mark edit2 as compiled OK and patched via Store -> SlotRegistry must see ServingGeneration AND warm compileCache!
	if _, err := store2.RecordCompileResult(edit2.GenerationID, true, "ok", "", "", 5); err != nil {
		t.Fatalf("RecordCompileResult: %v", err)
	}
	if _, err := store2.RecordPatched(edit2.GenerationID, 2); err != nil {
		t.Fatalf("RecordPatched: %v", err)
	}
	regAfterPatch, _ := reg.GetSlot("gather_topk")
	if regAfterPatch.ServingGeneration != edit2.GenerationID {
		t.Fatalf("split-brain: SlotRegistry ServingGeneration=%d after store.RecordPatched, want %d", regAfterPatch.ServingGeneration, edit2.GenerationID)
	}
	// Now that newSrc compiled successfully, a launch-config-only edit SHOULD skip recompile!
	cfg3 := cfg2
	cfg3.MaxRegs = 32
	edit3, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		LaunchConfig:       &cfg3,
		ExpectedGeneration: edit2.GenerationID,
		Actor:              "agent:opt",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit 3: %v", err)
	}
	if !edit3.RecompileSkipped {
		t.Fatalf("expected RecompileSkipped=true after successful compile of newSrc")
	}
}

// MED tests: closed attempt immutability, EventBus data race, receipt I/O errors.
func TestMedClosedAttemptImmutableEventRaceAndReceiptIOError(t *testing.T) {
	// 1. Closed attempts must be immutable.
	store, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	if _, err := store.RegisterSlot("rmsnorm.cu", "", baselineRMSNormCU); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}
	sid, err := store.SessionStart("agent:a1", "test immutability", SessionBase{}, TierKernel)
	if err != nil {
		t.Fatalf("SessionStart: %v", err)
	}
	attID, err := store.AttemptBegin(sid, "agent:a1", "explore", "first attempt")
	if err != nil {
		t.Fatalf("AttemptBegin: %v", err)
	}
	g1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "rmsnorm.cu",
		Source:             optimizedRMSNormCU,
		ExpectedGeneration: 0,
		Actor:              "agent:a1",
	})
	if err != nil {
		t.Fatalf("SubmitEdit: %v", err)
	}
	if err := store.AttemptEnd(sid, "agent:a1", attID, "final note"); err != nil {
		t.Fatalf("AttemptEnd: %v", err)
	}
	// Second AttemptEnd on already-closed attempt must fail with ErrAttemptClosed.
	if err := store.AttemptEnd(sid, "agent:a1", attID, "tampered note"); !errors.Is(err, ErrAttemptClosed) {
		t.Fatalf("AttemptEnd on closed attempt = %v, want ErrAttemptClosed", err)
	}
	// AttachProfile on closed attempt must fail with ErrAttemptClosed.
	if _, err := store.AttachProfile(sid, attID, "pprof-cpu", []byte("payload"), "late summary"); !errors.Is(err, ErrAttemptClosed) {
		t.Fatalf("AttachProfile on closed attempt = %v, want ErrAttemptClosed", err)
	}
	// SetAttemptActsOn on closed attempt must fail with ErrAttemptClosed.
	if err := store.SetAttemptActsOn(sid, "agent:a1", attID, "late-finding"); !errors.Is(err, ErrAttemptClosed) {
		t.Fatalf("SetAttemptActsOn on closed attempt = %v, want ErrAttemptClosed", err)
	}
	// Late RecordCompileResult must NOT mutate closed attempt's log/status.
	if _, err := store.RecordCompileResult(g1.GenerationID, false, "late error log", "", "", 5); err != nil {
		t.Fatalf("RecordCompileResult: %v", err)
	}
	snap, _ := store.SessionRead(sid)
	if snap.Attempts[0].Log != "" || snap.Attempts[0].EndNote != "final note" || len(snap.Attempts[0].Profiles) != 0 {
		t.Fatalf("closed attempt was mutated: %+v", snap.Attempts[0])
	}

	// 2. EventBus shared Event.Data map race check.
	bus := NewEventBus(16)
	_, ch1, cancel1 := bus.Subscribe(0)
	defer cancel1()
	_, ch2, cancel2 := bus.Subscribe(0)
	defer cancel2()

	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		ev := <-ch1
		ev.Data["mutated_by"] = "sub1"
		if nested, ok := ev.Data["nested"].(map[string]any); ok {
			nested["k"] = "sub1"
		}
	}()
	go func() {
		defer wg.Done()
		ev := <-ch2
		ev.Data["mutated_by"] = "sub2"
		if nested, ok := ev.Data["nested"].(map[string]any); ok {
			nested["k"] = "sub2"
		}
	}()
	pubData := map[string]any{
		"key":    "orig",
		"nested": map[string]any{"k": "orig"},
	}
	pubEv := bus.Publish(Event{Type: EventSessionEvent, Data: pubData})
	pubData["key"] = "caller_mutated"
	pubEv.Data["key"] = "ret_mutated"
	wg.Wait()

	recent := bus.Recent(1)
	if recent[0].Data["key"] != "orig" {
		t.Fatalf("ring Event.Data mutated by caller/subscribers: %+v", recent[0].Data)
	}

	// 3. Audit receipt I/O errors must be propagated, not discarded.
	badStateDir := t.TempDir()
	// Create a directory at receipts.jsonl so OpenFile fails with EISDIR!
	if err := os.Mkdir(filepath.Join(badStateDir, "receipts.jsonl"), 0o700); err != nil {
		t.Fatalf("mkdir receipts.jsonl: %v", err)
	}
	badStore, err := NewStore(StoreConfig{
		StateDir: badStateDir,
		PodTier:  TierKernel,
	})
	if err != nil {
		t.Fatalf("NewStore(badStateDir): %v", err)
	}
	if _, err := badStore.RegisterSlot("rmsnorm.cu", "", baselineRMSNormCU); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}
	if _, err := badStore.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "rmsnorm.cu",
		Source:             optimizedRMSNormCU,
		ExpectedGeneration: 0,
		Actor:              "agent:a1",
	}); err == nil {
		t.Fatalf("SubmitEdit with unwritable receipts.jsonl succeeded, want I/O error")
	}

	// 4. SlotRegistry receipt I/O errors must also be propagated.
	badSlotState := t.TempDir()
	if err := os.Mkdir(filepath.Join(badSlotState, "slot_receipts.jsonl"), 0o700); err != nil {
		t.Fatalf("mkdir slot_receipts.jsonl: %v", err)
	}
	badReg, err := NewSlotRegistry(SlotRegistryConfig{
		StateDir: badSlotState,
		PodTier:  TierKernel,
	})
	if err != nil {
		t.Fatalf("NewSlotRegistry(badSlotState): %v", err)
	}
	registerSampleSlots(t, badReg)
	gslot, _ := badReg.GetSlot("gather_topk")
	if _, err := badReg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		LaunchConfig:       &gslot.LaunchConfig,
		ExpectedGeneration: 0,
		Actor:              "agent:a1",
	}); err == nil {
		t.Fatalf("SubmitSlotEdit with unwritable slot_receipts.jsonl succeeded, want I/O error")
	}

	// 5. NewTokenStore must NOT use a predictable fixed path+".tmp" file.
	tokDir := t.TempDir()
	tokPath := filepath.Join(tokDir, "pod.token")
	decoyTmp := tokPath + ".tmp"
	if err := os.Mkdir(decoyTmp, 0o700); err != nil {
		t.Fatalf("mkdir decoy .tmp: %v", err)
	}
	ts, err := NewTokenStore(tokPath)
	if err != nil {
		t.Fatalf("NewTokenStore failed when predictable .tmp existed: %v", err)
	}
	if ts.Path() != tokPath {
		t.Fatalf("TokenStore.Path() = %q, want %q", ts.Path(), tokPath)
	}
	info, err := os.Stat(tokPath)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("token file stat=%v err=%v, want perm 0600", info, err)
	}
}

// CANONICAL OWNERSHIP: AgentView() redacts held-out shapes and scorer-only oracle paths/digests.
func TestKernelSlotAndRegistryAgentView(t *testing.T) {
	store, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	reg, err := NewSlotRegistry(SlotRegistryConfig{Store: store})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	spec := sampleGatherTopKSpec()
	spec.Reference.GoldenSHA256 = "deadbeefcafebabe0123456789abcdef"
	if err := reg.RegisterSlot(spec); err != nil {
		t.Fatalf("RegisterSlot: %v", err)
	}
	if err := reg.RegisterSlot(sampleMoERouterSpec()); err != nil {
		t.Fatalf("RegisterSlot(moe_router): %v", err)
	}

	// Verify KernelSlot alias and SlotSpec.AgentView().
	var ks KernelSlot = spec
	view := ks.AgentView()
	if len(view.HeldOutShapes()) != 0 {
		t.Fatalf("AgentView leaked %d held-out shapes: %+v", len(view.HeldOutShapes()), view.HeldOutShapes())
	}
	if len(view.Shapes) != len(spec.DevShapes()) {
		t.Fatalf("AgentView dev shape count = %d, want %d", len(view.Shapes), len(spec.DevShapes()))
	}
	if view.Reference.Script != "" || view.Reference.GoldenPath != "" || view.Reference.GoldenSHA256 != "" {
		t.Fatalf("AgentView leaked scorer reference secrets: %+v", view.Reference)
	}
	if view.Reference.OpName != spec.Reference.OpName || view.Reference.MaxAbsTol != spec.Reference.MaxAbsTol || !view.Reference.ExactIndices {
		t.Fatalf("AgentView stripped public reference tolerances: %+v", view.Reference)
	}

	// Verify serialized JSON contains ZERO held-out names or oracle paths.
	rawJSON, err := json.Marshal(view)
	if err != nil {
		t.Fatalf("json.Marshal(AgentView): %v", err)
	}
	jsonStr := string(rawJSON)
	for _, secret := range []string{"heldout_b16_k4", "heldout_b4_s256_k4", "gather_topk_ref.py", "goldens/gather_topk.json", "deadbeefcafebabe"} {
		if strings.Contains(jsonStr, secret) {
			t.Fatalf("AgentView JSON leaked %q: %s", secret, jsonStr)
		}
	}

	// Verify SlotRegistry.AgentView() and GetSlotAgentView().
	regViews := reg.AgentView("model_alpha")
	if len(regViews) != 1 || regViews[0].Name != "gather_topk" || len(regViews[0].HeldOutShapes()) != 0 || regViews[0].Reference.GoldenPath != "" {
		t.Fatalf("SlotRegistry.AgentView(model_alpha) = %+v", regViews)
	}
	oneView, ok := reg.GetSlotAgentView("gather_topk")
	if !ok || len(oneView.HeldOutShapes()) != 0 || oneView.Reference.Script != "" {
		t.Fatalf("SlotRegistry.GetSlotAgentView = %+v, ok=%v", oneView, ok)
	}

	// Verify SlotInfo.AgentView() strips internal host filesystem path.
	si := SlotInfo{
		Name:           "rmsnorm.cu",
		Path:           "/var/lib/devloop/internal/rmsnorm.cu",
		BaselineSource: baselineRMSNormCU,
		CurrentSource:  baselineRMSNormCU,
	}
	siView := si.AgentView()
	if siView.Path != "" {
		t.Fatalf("SlotInfo.AgentView leaked host Path %q", siView.Path)
	}
	if siView.Name != si.Name || siView.CurrentSource != si.CurrentSource {
		t.Fatalf("SlotInfo.AgentView altered public fields: %+v", siView)
	}
}

// Verify explicit NoCAS opt-out and bidirectional Store <-> SlotRegistry sync.
func TestNoCASAndBidirectionalStoreSlotRegistrySync(t *testing.T) {
	store, err := NewStore(StoreConfig{PodTier: TierKernel})
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	reg, err := NewSlotRegistry(SlotRegistryConfig{Store: store})
	if err != nil {
		t.Fatalf("NewSlotRegistry: %v", err)
	}
	registerSampleSlots(t, reg)

	gslot, _ := reg.GetSlot("gather_topk")
	srcV2 := strings.Replace(gslot.BaselineSource, "float val = __bfloat162float(src[col]) * weight;", "float val = __bfloat162float(src[col]) * weight + 0.0f;", 1)

	// Submit via Store -> SlotRegistry must see updated CurrentGeneration!
	g1, err := store.SubmitEdit(context.Background(), SubmitRequest{
		Slot:               "gather_topk",
		Source:             srcV2,
		ExpectedGeneration: 0,
		Actor:              "agent:store",
	})
	if err != nil {
		t.Fatalf("store.SubmitEdit: %v", err)
	}
	regSnap, _ := reg.GetSlot("gather_topk")
	if regSnap.CurrentGeneration != g1.GenerationID || regSnap.CurrentSource != srcV2 {
		t.Fatalf("SlotRegistry did not sync from Store.SubmitEdit: gen=%d want %d", regSnap.CurrentGeneration, g1.GenerationID)
	}

	// Explicit NoCAS succeeds regardless of current generation.
	cfg := gslot.LaunchConfig
	cfg.MaxRegs = 48
	resNoCAS, err := reg.SubmitSlotEdit(context.Background(), SlotEditRequest{
		Slot:               "gather_topk",
		LaunchConfig:       &cfg,
		ExpectedGeneration: NoCAS,
		Actor:              "agent:force",
	})
	if err != nil {
		t.Fatalf("SubmitSlotEdit(NoCAS): %v", err)
	}
	// Store.Revert with NoCAS succeeds and syncs back to SlotRegistry!
	rev, err := store.Revert(context.Background(), RevertRequest{
		Slot:               "gather_topk",
		TargetGeneration:   0,
		ExpectedGeneration: NoCAS,
		Actor:              "agent:revert",
	})
	if err != nil {
		t.Fatalf("store.Revert(NoCAS): %v", err)
	}
	regAfterRev, _ := reg.GetSlot("gather_topk")
	if regAfterRev.CurrentGeneration != rev.GenerationID || regAfterRev.ServingGeneration != rev.GenerationID || regAfterRev.CurrentSource != gslot.BaselineSource {
		t.Fatalf("SlotRegistry out of sync after store.Revert: got gen=%d serving=%d (prev=%d, want=%d)",
			regAfterRev.CurrentGeneration, regAfterRev.ServingGeneration, resNoCAS.GenerationID, rev.GenerationID)
	}
}
