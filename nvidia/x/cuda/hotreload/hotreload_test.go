package hotreload_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

func TestValidateSource(t *testing.T) {
	tests := []struct {
		name    string
		src     string
		opts    hotreload.CompileOptions
		wantErr string
	}{
		{
			name: "clean kernel",
			src:  `extern "C" __global__ void k(float* out) { out[0] = 1.0f; }`,
			opts: hotreload.CompileOptions{
				Flags: []string{"--std=c++20", "--gpu-architecture=sm_103a", "-DWIDTH=4", "--use_fast_math"},
			},
		},
		{
			name: "allowed quoted include",
			src:  "#include \"cuda_tile.h\"\nextern \"C\" __global__ void k() {}\n",
			opts: hotreload.CompileOptions{
				AllowedIncludes:   []string{"cuda_tile.h"},
				BundledIncludeDir: "/opt/bundled/include",
				Flags:             []string{"-I/opt/bundled/include", "--std=c++20"},
			},
		},
		{
			name: "allowed angled include",
			src:  "#include <cuda_fp16.h>\n",
			opts: hotreload.CompileOptions{
				AllowedIncludes: []string{"cuda_fp16.h"},
			},
		},
		{
			name:    "reject absolute include",
			src:     "#include \"/etc/passwd\"\n",
			wantErr: "absolute path",
		},
		{
			name:    "reject absolute angled include",
			src:     "#include </etc/shadow>\n",
			wantErr: "absolute path",
		},
		{
			name:    "reject parent traversal quoted",
			src:     "#include \"../secret.h\"\n",
			wantErr: "parent traversal",
		},
		{
			name:    "reject parent traversal nested",
			src:     "  #  include \"sub/../../secret.h\"\n",
			wantErr: "parent traversal",
		},
		{
			name:    "reject angled include outside allowlist",
			src:     "#include <stdio.h>\n",
			opts:    hotreload.CompileOptions{AllowedIncludes: []string{"cuda_tile.h"}},
			wantErr: "not in allowlist",
		},
		{
			name:    "reject computed include",
			src:     "#include FOO_HEADER\n",
			wantErr: "computed #include",
		},
		{
			name: "reject options-file flag",
			src:  "void k() {}",
			opts: hotreload.CompileOptions{
				Flags: []string{"--options-file=/etc/passwd"},
			},
			wantErr: "not allowed",
		},
		{
			name: "reject include path outside bundled dir",
			src:  "void k() {}",
			opts: hotreload.CompileOptions{
				BundledIncludeDir: "/opt/bundled",
				Flags:             []string{"-I/etc"},
			},
			wantErr: "outside bundled directory",
		},
		{
			name: "reject include path when no bundled dir",
			src:  "void k() {}",
			opts: hotreload.CompileOptions{
				Flags: []string{"-I", "/tmp"},
			},
			wantErr: "no bundled include directory",
		},
		{
			name: "reject shell metacharacters",
			src:  "void k() {}",
			opts: hotreload.CompileOptions{
				Flags: []string{"-DFOO=1;rm -rf /"},
			},
			wantErr: "disallowed characters",
		},
		{
			name: "reject unknown flag",
			src:  "void k() {}",
			opts: hotreload.CompileOptions{
				Flags: []string{"--unknown-flag"},
			},
			wantErr: "not in allowlist",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			digest, err := hotreload.ValidateSource(tt.src, tt.opts)
			if tt.wantErr != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, got nil", tt.wantErr)
				}
				if !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %q, want substring %q", err.Error(), tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(digest) != 64 {
				t.Errorf("digest len = %d, want 64 hex chars", len(digest))
			}
			if digest != hotreload.SourceSHA256(tt.src) {
				t.Errorf("digest mismatch: %q != %q", digest, hotreload.SourceSHA256(tt.src))
			}
		})
	}
}

func TestSanitizeLog(t *testing.T) {
	raw := "\x1b[31merror:\x1b[0m bad\x00token\x07\r\n\tline 2\n"
	got := hotreload.SanitizeLog(raw, 1024)
	want := "error: badtoken\n\tline 2\n"
	if got != want {
		t.Fatalf("SanitizeLog = %q, want %q", got, want)
	}

	big := strings.Repeat("a", 500)
	capped := hotreload.SanitizeLog(big, 64)
	if len(capped) > 64 {
		t.Fatalf("capped len = %d, want <= 64", len(capped))
	}
	if !strings.HasSuffix(capped, "... (truncated)") {
		t.Fatalf("capped = %q, want truncation suffix", capped)
	}
}

func TestSessionMonotonicRollbackAndJSON(t *testing.T) {
	sess := hotreload.NewSessionWithRunID("run-42", "GB300 (sm_103a)", 1<<20)
	if sess.RunID() != "run-42" {
		t.Fatalf("RunID = %q, want run-42", sess.RunID())
	}

	// Generation 1: succeeds and passes parity gate.
	g1 := sess.BeginAttempt("sha-gen1")
	g1.Status = hotreload.StatusOK
	g1.Swap = "capture"
	g1.ParityPassed = true
	g1.MaxErr = hotreload.Float64Ptr(0)
	g1.P50US = hotreload.Float64Ptr(100)
	g1.P95US = hotreload.Float64Ptr(110)
	g1.GBs = hotreload.Float64Ptr(1000)
	g1.Timings.CompileNS = hotreload.DurationPtr(15 * time.Millisecond)
	g1.Timings.BenchNS = hotreload.DurationPtr(25 * time.Millisecond)

	s1 := sess.Record(g1, []hotreload.Pane{{Name: "C++", Text: "v1\n"}})
	if s1.ServingGenerationID != 1 || s1.Current.ID != 1 || !s1.Current.Eligible {
		t.Fatalf("gen1 snapshot unexpected: serving=%d cur=%+v", s1.ServingGenerationID, s1.Current)
	}
	if s1.Delta != nil {
		t.Fatalf("gen1 delta = %+v, want nil", s1.Delta)
	}
	if _, err := time.Parse(time.RFC3339Nano, s1.Current.WallAnchor); err != nil {
		t.Fatalf("invalid wall_anchor %q: %v", s1.Current.WallAnchor, err)
	}

	// Verify unexecuted stage timings (patch_ns, parity_ns) are omitted from JSON, never 0.
	rawG1, err := json.Marshal(s1.Current)
	if err != nil {
		t.Fatal(err)
	}
	var m1 map[string]any
	if err := json.Unmarshal(rawG1, &m1); err != nil {
		t.Fatal(err)
	}
	timings1 := m1["timings"].(map[string]any)
	if _, ok := timings1["compile_ns"]; !ok {
		t.Errorf("compile_ns missing from JSON: %s", rawG1)
	}
	if _, ok := timings1["patch_ns"]; ok {
		t.Errorf("unexecuted patch_ns must be omitted from JSON, got: %s", rawG1)
	}
	if _, ok := timings1["parity_ns"]; ok {
		t.Errorf("unexecuted parity_ns must be omitted from JSON, got: %s", rawG1)
	}

	// Generation 2: fails parity check -> rolls back to gen 1, never recycled ID.
	g2 := sess.BeginAttempt("sha-gen2")
	g2.Status = hotreload.StatusTestFailed
	g2.Swap = "patch+revert"
	g2.ParityPassed = false
	g2.Err = "max error 1.5 exceeds tolerance"
	g2.Timings.CompileNS = hotreload.DurationPtr(10 * time.Millisecond)

	s2 := sess.Record(g2, []hotreload.Pane{{Name: "C++", Text: "v2\n"}})
	if s2.Current.ID != 2 {
		t.Fatalf("gen2 ID = %d, want 2", s2.Current.ID)
	}
	if s2.ServingGenerationID != 1 {
		t.Fatalf("ServingGenerationID = %d after failed parity, want 1", s2.ServingGenerationID)
	}
	if s2.Current.Eligible {
		t.Fatalf("failed gen2 must not be eligible")
	}
	if s2.Current.Rollback == nil {
		t.Fatalf("gen2 missing rollback record")
	}
	if s2.Current.Rollback.Attempted != 2 || s2.Current.Rollback.Restored != 1 || s2.Current.Rollback.Digest != "sha-gen1" {
		t.Fatalf("rollback = %+v, want attempted=2 restored=1 digest=sha-gen1", s2.Current.Rollback)
	}

	// Verify missing bench_ns and p50_us are omitted in JSON for failed gen2.
	rawG2, err := json.Marshal(s2.Current)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(rawG2), `"bench_ns"`) || strings.Contains(string(rawG2), `"p50_us"`) {
		t.Fatalf("failed gen2 should omit unexecuted bench_ns/p50_us: %s", rawG2)
	}

	// Generation 3: passes parity and benchmarks -> monotonic ID=3, delta compares against gen 1.
	g3 := sess.BeginAttempt("sha-gen3")
	g3.Status = hotreload.StatusOK
	g3.Swap = "patch"
	g3.ParityPassed = true
	g3.P50US = hotreload.Float64Ptr(80)
	g3.GBs = hotreload.Float64Ptr(1250)

	s3 := sess.Record(g3, []hotreload.Pane{{Name: "C++", Text: "v3\n"}})
	if s3.Current.ID != 3 || s3.ServingGenerationID != 3 {
		t.Fatalf("gen3 ID=%d serving=%d, want 3/3", s3.Current.ID, s3.ServingGenerationID)
	}
	if s3.Delta == nil || s3.Delta.Against != 1 || s3.Delta.P50Pct != -20 || s3.Delta.GBsPct != 25 {
		t.Fatalf("gen3 delta = %+v, want against=1 p50=-20 gbs=+25", s3.Delta)
	}
	if s3.Panes[0].Diff != "- v2\n+ v3\n" {
		t.Fatalf("gen3 pane diff = %q, want %q", s3.Panes[0].Diff, "- v2\n+ v3\n")
	}
}

func TestNeedsRecapture(t *testing.T) {
	base := hotreload.LaunchConfig{
		GridDim:    [3]uint32{64, 1, 1},
		BlockDim:   [3]uint32{256, 1, 1},
		SharedMem:  0,
		ParamSizes: []uint{8, 8, 8, 4, 4},
	}

	tests := []struct {
		name       string
		mutate     func(*hotreload.LaunchConfig)
		wantRecap  bool
		wantReason string
	}{
		{"identical", func(c *hotreload.LaunchConfig) {}, false, ""},
		{"grid dim", func(c *hotreload.LaunchConfig) { c.GridDim[0] = 16 }, true, "grid dim changed"},
		{"block dim", func(c *hotreload.LaunchConfig) { c.BlockDim[0] = 128 }, true, "block dim changed"},
		{"shared mem", func(c *hotreload.LaunchConfig) { c.SharedMem = 4096 }, true, "shared memory changed"},
		{"signature", func(c *hotreload.LaunchConfig) { c.ParamSizes = []uint{8, 8, 4} }, true, "signature changed"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			next := base
			next.ParamSizes = append([]uint(nil), base.ParamSizes...)
			tt.mutate(&next)
			got, reason := hotreload.NeedsRecapture(base, next)
			if got != tt.wantRecap {
				t.Fatalf("NeedsRecapture = %v (%q), want %v", got, reason, tt.wantRecap)
			}
			if tt.wantReason != "" && !strings.Contains(reason, tt.wantReason) {
				t.Fatalf("reason = %q, want substring %q", reason, tt.wantReason)
			}
		})
	}
}

func TestComputeLineDiffAndPercentile(t *testing.T) {
	if got := hotreload.ComputeLineDiff("x\ny\n", "x\ny\n"); got != "" {
		t.Errorf("equal diff = %q, want empty", got)
	}
	if got := hotreload.ComputeLineDiff("", "a\n"); got != "+ a\n" {
		t.Errorf("from empty = %q, want + a\\n", got)
	}
	big := strings.Repeat("x\n", hotreload.MaxDiffLines+1)
	if got := hotreload.ComputeLineDiff(big, "y\n"); !strings.HasPrefix(got, "(diff skipped") {
		t.Errorf("big diff not skipped: %.40q", got)
	}

	var d []time.Duration
	for i := 100; i >= 1; i-- {
		d = append(d, time.Duration(i))
	}
	if got := hotreload.Percentile(d, 50); got != 50 {
		t.Errorf("p50 = %v, want 50", got)
	}
	if got := hotreload.Percentile(d, 95); got != 95 {
		t.Errorf("p95 = %v, want 95", got)
	}
}

func TestWriteSSEEvent(t *testing.T) {
	var b bytes.Buffer
	if err := hotreload.WriteSSEEvent(&b, "gen", 3, []byte(`{"n":3}`)); err != nil {
		t.Fatal(err)
	}
	if want := "event: gen\nid: 3\ndata: {\"n\":3}\n\n"; b.String() != want {
		t.Errorf("got %q, want %q", b.String(), want)
	}
	if err := hotreload.WriteSSEEvent(&b, "gen", 4, []byte("a\nb")); err == nil {
		t.Error("newline in SSE data accepted")
	}
}

func TestLiveViewSecurityAndSSE(t *testing.T) {
	lv := hotreload.NewLiveView(hotreload.LiveViewConfig{
		AllowQueryToken: true,
	})
	tok := lv.Token()
	if len(tok) != 64 {
		t.Fatalf("generated token len = %d, want 64", len(tok))
	}

	sess := hotreload.NewSessionWithRunID("sec-run", "GB300 (sm_103a)", 1024)
	g := sess.BeginAttempt("abcdef123456")
	g.Status = hotreload.StatusOK
	g.Swap = "capture"
	g.ParityPassed = true
	g.P50US = hotreload.Float64Ptr(10)
	g.GBs = hotreload.Float64Ptr(2000)
	snap := sess.Record(g, []hotreload.Pane{{Name: "C++", Text: "int main(){}\n"}})
	if err := lv.Publish(snap); err != nil {
		t.Fatal(err)
	}
	lv.SetProfileHTML("<h1>overview</h1>", "<h1>compare</h1>")

	req := func(method, target, host string) *http.Request {
		r := httptest.NewRequest(method, target, nil)
		r.Host = host
		return r
	}

	t.Run("auth required", func(t *testing.T) {
		rr := httptest.NewRecorder()
		lv.ServeHTTP(rr, req(http.MethodGet, "/api/state", "127.0.0.1:8090"))
		if rr.Code != http.StatusUnauthorized {
			t.Fatalf("missing token status = %d, want 401", rr.Code)
		}

		rr2 := httptest.NewRecorder()
		r2 := req(http.MethodGet, "/api/state", "127.0.0.1:8090")
		r2.Header.Set("Authorization", "Bearer wrong-token")
		lv.ServeHTTP(rr2, r2)
		if rr2.Code != http.StatusUnauthorized {
			t.Fatalf("wrong token status = %d, want 401", rr2.Code)
		}
	})

	t.Run("bad host rejected", func(t *testing.T) {
		for _, badHost := range []string{"evil.com", "127.0.0.1.evil.com:8090", "0.0.0.0:8090", ""} {
			rr := httptest.NewRecorder()
			r := req(http.MethodGet, "/api/state", badHost)
			r.Header.Set("Authorization", "Bearer "+tok)
			lv.ServeHTTP(rr, r)
			if rr.Code != http.StatusForbidden {
				t.Errorf("host %q status = %d, want 403", badHost, rr.Code)
			}
		}
	})

	t.Run("loopback hosts accepted", func(t *testing.T) {
		for _, okHost := range []string{"127.0.0.1:8090", "localhost:8090", "[::1]:8090", "localhost"} {
			rr := httptest.NewRecorder()
			r := req(http.MethodGet, "/api/state", okHost)
			r.Header.Set("Authorization", "Bearer "+tok)
			lv.ServeHTTP(rr, r)
			if rr.Code != http.StatusOK {
				t.Errorf("host %q status = %d, want 200", okHost, rr.Code)
			}
		}
	})

	t.Run("origin rejected", func(t *testing.T) {
		rr := httptest.NewRecorder()
		r := req(http.MethodGet, "/api/state", "127.0.0.1:8090")
		r.Header.Set("Authorization", "Bearer "+tok)
		r.Header.Set("Origin", "http://127.0.0.1:8090")
		lv.ServeHTTP(rr, r)
		if rr.Code != http.StatusForbidden {
			t.Fatalf("Origin header status = %d, want 403", rr.Code)
		}
	})

	t.Run("cross-site Sec-Fetch-Site rejected", func(t *testing.T) {
		rr := httptest.NewRecorder()
		r := req(http.MethodGet, "/api/state", "127.0.0.1:8090")
		r.Header.Set("Authorization", "Bearer "+tok)
		r.Header.Set("Sec-Fetch-Site", "cross-site")
		lv.ServeHTTP(rr, r)
		if rr.Code != http.StatusForbidden {
			t.Fatalf("cross-site status = %d, want 403", rr.Code)
		}
	})

	t.Run("read-only methods", func(t *testing.T) {
		rr := httptest.NewRecorder()
		r := req(http.MethodPost, "/api/state", "127.0.0.1:8090")
		r.Header.Set("Authorization", "Bearer "+tok)
		lv.ServeHTTP(rr, r)
		if rr.Code != http.StatusMethodNotAllowed {
			t.Fatalf("POST status = %d, want 405", rr.Code)
		}
	})

	t.Run("headers and zero external URLs in HTML", func(t *testing.T) {
		rr := httptest.NewRecorder()
		r := req(http.MethodGet, "/", "127.0.0.1:8090")
		r.Header.Set("Authorization", "Bearer "+tok)
		lv.ServeHTTP(rr, r)
		if rr.Code != http.StatusOK {
			t.Fatalf("GET / status = %d, want 200", rr.Code)
		}
		if got := rr.Header().Get("Content-Security-Policy"); got != hotreload.StrictCSP {
			t.Errorf("CSP = %q, want %q", got, hotreload.StrictCSP)
		}
		if got := rr.Header().Get("X-Content-Type-Options"); got != "nosniff" {
			t.Errorf("X-Content-Type-Options = %q, want nosniff", got)
		}
		if got := rr.Header().Get("Referrer-Policy"); got != "no-referrer" {
			t.Errorf("Referrer-Policy = %q, want no-referrer", got)
		}
		body := rr.Body.String()
		for _, forbidden := range []string{"http://", "https://", "cdn."} {
			if strings.Contains(body, forbidden) {
				t.Errorf("rendered HTML contains external URL reference %q", forbidden)
			}
		}
	})

	t.Run("profile artifact slots", func(t *testing.T) {
		for _, tc := range []struct {
			path string
			want string
		}{
			{"/artifacts/overview.html", "<h1>overview</h1>"},
			{"/artifacts/compare.html", "<h1>compare</h1>"},
		} {
			rr := httptest.NewRecorder()
			r := req(http.MethodGet, tc.path, "127.0.0.1:8090")
			r.Header.Set("Authorization", "Bearer "+tok)
			lv.ServeHTTP(rr, r)
			if rr.Code != http.StatusOK || rr.Body.String() != tc.want {
				t.Errorf("GET %s = %d %q, want 200 %q", tc.path, rr.Code, rr.Body.String(), tc.want)
			}
		}
	})

	t.Run("SSE broadcast", func(t *testing.T) {
		srv := httptest.NewServer(lv)
		defer srv.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/events?token="+tok, nil)
		if err != nil {
			t.Fatal(err)
		}
		resp, err := srv.Client().Do(httpReq)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Fatalf("SSE status = %d, want 200", resp.StatusCode)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
			t.Fatalf("SSE Content-Type = %q, want text/event-stream", ct)
		}

		sc := bufio.NewScanner(resp.Body)
		var dataLine string
		for sc.Scan() {
			line := sc.Text()
			if strings.HasPrefix(line, "data: ") {
				dataLine = strings.TrimPrefix(line, "data: ")
				break
			}
		}
		if dataLine == "" {
			t.Fatalf("did not receive SSE data frame (err=%v)", sc.Err())
		}
		var got hotreload.Snapshot
		if err := json.Unmarshal([]byte(dataLine), &got); err != nil {
			t.Fatalf("unmarshal SSE payload: %v", err)
		}
		if got.RunID != "sec-run" || got.ServingGenerationID != 1 || !got.HasOverview || !got.HasCompare {
			t.Fatalf("unexpected SSE snapshot: %+v", got)
		}
	})
}
