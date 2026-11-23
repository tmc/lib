package main

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func assertPerfettoCORS(t *testing.T, h http.Header, wantOrigin string) {
	t.Helper()
	checks := map[string]string{
		"Access-Control-Allow-Origin":   wantOrigin,
		"Access-Control-Allow-Methods":  "GET, HEAD, OPTIONS",
		"Access-Control-Allow-Headers":  "Range, Content-Type",
		"Access-Control-Expose-Headers": "Content-Length, Content-Range, Accept-Ranges",
		"Cache-Control":                 "no-store",
	}
	for k, want := range checks {
		if got := h.Get(k); got != want {
			t.Errorf("header %s = %q, want %q", k, got, want)
		}
	}
}

func TestPerfettoServeHandlerCORSAndRange(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "sample.pftrace")
	payload := []byte("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
	if err := os.WriteFile(tracePath, payload, 0644); err != nil {
		t.Fatal(err)
	}

	origin := "https://ui.perfetto.dev"
	perfettoURL := perfettoDeepLinkURL(origin, "http://127.0.0.1:41234/trace.pftrace", "sample.pftrace")
	var logBuf bytes.Buffer
	handler := newPerfettoServeHandler(tracePath, origin, perfettoURL, "41234", &logBuf)

	// OPTIONS preflight
	req := httptest.NewRequest(http.MethodOptions, perfettoTraceEndpoint, nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusNoContent {
		t.Fatalf("OPTIONS status = %d, want %d", rec.Code, http.StatusNoContent)
	}
	assertPerfettoCORS(t, rec.Header(), origin)

	// HEAD
	req = httptest.NewRequest(http.MethodHead, perfettoTraceEndpoint, nil)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("HEAD status = %d, want %d", rec.Code, http.StatusOK)
	}
	assertPerfettoCORS(t, rec.Header(), origin)
	if got := rec.Header().Get("Accept-Ranges"); got != "bytes" {
		t.Errorf("HEAD Accept-Ranges = %q, want bytes", got)
	}
	if rec.Body.Len() != 0 {
		t.Errorf("HEAD returned %d body bytes, want 0", rec.Body.Len())
	}

	// GET full
	req = httptest.NewRequest(http.MethodGet, perfettoTraceEndpoint, nil)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET status = %d, want %d", rec.Code, http.StatusOK)
	}
	assertPerfettoCORS(t, rec.Header(), origin)
	if !bytes.Equal(rec.Body.Bytes(), payload) {
		t.Errorf("GET body = %q, want %q", rec.Body.Bytes(), payload)
	}

	// GET Range
	req = httptest.NewRequest(http.MethodGet, perfettoTraceEndpoint, nil)
	req.Header.Set("Range", "bytes=10-19")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusPartialContent {
		t.Fatalf("Range GET status = %d, want %d", rec.Code, http.StatusPartialContent)
	}
	assertPerfettoCORS(t, rec.Header(), origin)
	if got := rec.Header().Get("Content-Range"); got != "bytes 10-19/62" {
		t.Errorf("Content-Range = %q, want %q", got, "bytes 10-19/62")
	}
	if got := rec.Body.String(); got != "abcdefghij" {
		t.Errorf("Range body = %q, want %q", got, "abcdefghij")
	}

	// POST rejected
	req = httptest.NewRequest(http.MethodPost, perfettoTraceEndpoint, nil)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST status = %d, want %d", rec.Code, http.StatusMethodNotAllowed)
	}

	// Fetch log recorded GET and Range GET
	logText := logBuf.String()
	if !strings.Contains(logText, "fetched /trace.pftrace") || !strings.Contains(logText, "bytes=10-19") {
		t.Errorf("fetch log = %q, want GET and Range entries", logText)
	}
}

func TestPerfettoLandingPageEscapingAndLinks(t *testing.T) {
	dir := t.TempDir()
	// Include HTML-significant characters in the filename to verify escaping.
	trickyName := `run_<script>&"1".pftrace`
	tracePath := filepath.Join(dir, trickyName)
	if err := os.WriteFile(tracePath, []byte("trace-bytes"), 0644); err != nil {
		t.Fatal(err)
	}

	origin := "https://perfetto.internal:8443"
	perfettoURL := perfettoDeepLinkURL(origin, "http://127.0.0.1:5050/trace.pftrace", trickyName)
	handler := newPerfettoServeHandler(tracePath, origin, perfettoURL, "5050", nil)

	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET / status = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/html") {
		t.Errorf("Content-Type = %q, want text/html", ct)
	}
	body := rec.Body.String()
	if strings.Contains(body, "<script>") {
		t.Fatalf("landing page contains unescaped <script>: %s", body)
	}
	if !strings.Contains(body, "&lt;script&gt;") {
		t.Errorf("landing page missing escaped filename: %s", body)
	}
	if !strings.Contains(body, "Open in Perfetto UI") {
		t.Errorf("landing page missing Open in Perfetto UI link")
	}
	if !strings.Contains(body, `href="/trace.pftrace"`) {
		t.Errorf("landing page missing /trace.pftrace download link")
	}
	if !strings.Contains(body, "https://perfetto.internal:8443/#!/?url=http://127.0.0.1:5050/trace.pftrace") {
		t.Errorf("landing page missing custom origin deep-link URL: %s", body)
	}

	if !strings.Contains(body, `rel="icon"`) {
		t.Errorf("landing page missing inline favicon link")
	}
	if !strings.Contains(body, `target="_blank" rel="noopener"`) {
		t.Errorf("landing page missing target=_blank rel=noopener on Perfetto CTA")
	}
	if !strings.Contains(body, `prefers-color-scheme: dark`) {
		t.Errorf("landing page missing dark-mode media query")
	}

	// /favicon.ico returns 204 (no console 404)
	req = httptest.NewRequest(http.MethodGet, "/favicon.ico", nil)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusNoContent {
		t.Errorf("GET /favicon.ico status = %d, want 204", rec.Code)
	}

	// Unknown paths return 404
	req = httptest.NewRequest(http.MethodGet, "/unknown", nil)
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusNotFound {
		t.Errorf("GET /unknown status = %d, want 404", rec.Code)
	}
}

func TestPerfettoDeepLinkAndOrigin(t *testing.T) {
	got := perfettoDeepLinkURL("https://ui.perfetto.dev/", "http://127.0.0.1:12345/trace.pftrace", "my trace.pftrace")
	want := "https://ui.perfetto.dev/#!/?url=http://127.0.0.1:12345/trace.pftrace&hideSidebar=false&title=my+trace.pftrace"
	if got != want {
		t.Errorf("perfettoDeepLinkURL = %q, want %q", got, want)
	}

	valid := []struct {
		in   string
		want string
	}{
		{"", "https://ui.perfetto.dev"},
		{"https://ui.perfetto.dev/", "https://ui.perfetto.dev"},
		{"http://localhost:10000", "http://localhost:10000"},
		{"https://perfetto.corp.example:8443/", "https://perfetto.corp.example:8443"},
	}
	for _, tt := range valid {
		got, err := normalizePerfettoOrigin(tt.in)
		if err != nil {
			t.Errorf("normalizePerfettoOrigin(%q) error = %v", tt.in, err)
		}
		if got != tt.want {
			t.Errorf("normalizePerfettoOrigin(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}

	invalid := []string{
		"ftp://ui.perfetto.dev",
		"ui.perfetto.dev",
		"https://",
		"https://ui.perfetto.dev/subpath",
	}
	for _, in := range invalid {
		if _, err := normalizePerfettoOrigin(in); err == nil {
			t.Errorf("normalizePerfettoOrigin(%q) succeeded, want error", in)
		}
	}
}

func TestServePerfettoTraceLoopbackDirectPFTrace(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "direct.pftrace")
	wantBytes := []byte("perfetto-protobuf-stub-payload")
	if err := os.WriteFile(tracePath, wantBytes, 0644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	readyCh := make(chan perfettoServerInfo, 1)
	var browserOpened bool
	var outBuf bytes.Buffer

	errCh := make(chan error, 1)
	go func() {
		errCh <- servePerfettoTrace(ctx, perfettoServeOptions{
			tracePath:      tracePath,
			httpAddr:       "127.0.0.1:0",
			perfettoOrigin: "https://custom.perfetto.test",
			noBrowser:      true,
			out:            &outBuf,
			errOut:         &outBuf,
			openBrowser: func(string) error {
				browserOpened = true
				return nil
			},
			onReady: func(info perfettoServerInfo) {
				readyCh <- info
			},
		})
	}()

	var info perfettoServerInfo
	select {
	case info = <-readyCh:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for perfetto server")
	}

	if browserOpened {
		t.Error("browser opened despite noBrowser=true")
	}
	if !strings.HasPrefix(info.PerfettoURL, "https://custom.perfetto.test/#!/?url=http://127.0.0.1:") {
		t.Errorf("PerfettoURL = %q, want custom origin + loopback trace URL", info.PerfettoURL)
	}

	// Verify real HTTP GET on /trace.pftrace
	resp, err := http.Get(info.TraceURL)
	if err != nil {
		t.Fatalf("GET %s: %v", info.TraceURL, err)
	}
	body, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	assertPerfettoCORS(t, resp.Header, "https://custom.perfetto.test")
	if !bytes.Equal(body, wantBytes) {
		t.Errorf("served bytes = %q, want %q", body, wantBytes)
	}

	// Verify landing page /
	resp, err = http.Get(info.BaseURL + "/")
	if err != nil {
		t.Fatalf("GET %s/: %v", info.BaseURL, err)
	}
	landing, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(landing), "Open in Perfetto UI") {
		t.Errorf("landing page status=%d body=%q", resp.StatusCode, string(landing))
	}

	cancel()
	select {
	case err := <-errCh:
		if err != nil {
			t.Fatalf("servePerfettoTrace returned error on cancel: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for server shutdown")
	}
}

func TestRunExportOpenPProfAndDirectPFTrace(t *testing.T) {
	// Build a minimal valid capture .pprof file.
	b := newJournalBuilder()
	b.traceActivity("kernel", "gemm_kernel", 0, 1, 1_000, 4_000, 1)
	cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, completeStatus())

	dir := t.TempDir()
	capPath := filepath.Join(dir, "run.pprof")
	outPath := filepath.Join(dir, "run.pftrace")
	writeCaptureToFile(t, capPath, cap)

	// 1. Export .pprof and serve with -open -no-browser.
	readyCh := make(chan perfettoServerInfo, 1)
	prevHook := perfettoServeReadyHook
	perfettoServeReadyHook = func(info perfettoServerInfo) {
		readyCh <- info
	}
	t.Cleanup(func() { perfettoServeReadyHook = prevHook })

	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		errCh <- runExport(ctx, []string{"-open", "-no-browser", "-http=127.0.0.1:0", "-o", outPath, capPath})
	}()

	var info perfettoServerInfo
	select {
	case info = <-readyCh:
	case err := <-errCh:
		t.Fatalf("runExport exited before serving: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for runExport -open server")
	}

	exported, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read exported %s: %v", outPath, err)
	}
	if len(exported) == 0 {
		t.Fatal("exported .pftrace is empty")
	}

	resp, err := http.Get(info.TraceURL)
	if err != nil {
		t.Fatalf("GET %s: %v", info.TraceURL, err)
	}
	served, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatal(err)
	}
	assertPerfettoCORS(t, resp.Header, defaultPerfettoOrigin)
	if !bytes.Equal(served, exported) {
		t.Errorf("served trace (%d bytes) differs from exported file (%d bytes)", len(served), len(exported))
	}

	cancel()
	if err := <-errCh; err != nil {
		t.Fatalf("runExport -open error: %v", err)
	}

	// 2. Serve the existing .pftrace directly via runPerfetto (no re-export).
	ctx2, cancel2 := context.WithCancel(context.Background())
	errCh2 := make(chan error, 1)
	go func() {
		errCh2 <- runPerfetto(ctx2, []string{"-no-browser", "-http=127.0.0.1:0", outPath})
	}()

	select {
	case info = <-readyCh:
	case err := <-errCh2:
		t.Fatalf("runPerfetto exited before serving: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for runPerfetto server")
	}

	resp, err = http.Get(info.TraceURL)
	if err != nil {
		t.Fatalf("GET %s: %v", info.TraceURL, err)
	}
	served2, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(served2, exported) {
		t.Errorf("direct .pftrace serve (%d bytes) differs from file (%d bytes)", len(served2), len(exported))
	}

	cancel2()
	if err := <-errCh2; err != nil {
		t.Fatalf("runPerfetto error: %v", err)
	}
}

func TestPerfettoCommandLookupAndFlags(t *testing.T) {
	for _, name := range []string{"perfetto", "timeline"} {
		c, ok := lookupCommand(name)
		if !ok || c.name != "perfetto" {
			t.Errorf("lookupCommand(%q) = %q, %v; want perfetto, true", name, c.name, ok)
		}
	}

	opts, err := parseExportArgs([]string{
		"-open", "-no-browser",
		"-http=127.0.0.1:9191",
		"-perfetto-origin=https://perfetto.example.com/",
		"trace.pftrace",
	})
	if err != nil {
		t.Fatalf("parseExportArgs: %v", err)
	}
	if !opts.openPerfetto || !opts.noBrowser {
		t.Errorf("openPerfetto=%v noBrowser=%v, want true true", opts.openPerfetto, opts.noBrowser)
	}
	if opts.httpAddr != "127.0.0.1:9191" {
		t.Errorf("httpAddr = %q, want 127.0.0.1:9191", opts.httpAddr)
	}
	if opts.perfettoOrigin != "https://perfetto.example.com" {
		t.Errorf("perfettoOrigin = %q, want https://perfetto.example.com", opts.perfettoOrigin)
	}
	if opts.outPath != "trace.pftrace" {
		t.Errorf("outPath = %q, want trace.pftrace", opts.outPath)
	}
}

// TestPerfettoDefaultListenerLoopbackOnly checks that, with no listen
// address given, the server binds loopback only. It inspects the address
// the server reports, not the configured default string.
func TestPerfettoDefaultListenerLoopbackOnly(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "default.pftrace")
	if err := os.WriteFile(tracePath, []byte("stub"), 0644); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name  string
		serve func(ctx context.Context, ready func(perfettoServerInfo)) error
	}{
		{"empty option", func(ctx context.Context, ready func(perfettoServerInfo)) error {
			return servePerfettoTrace(ctx, perfettoServeOptions{
				tracePath: tracePath,
				noBrowser: true,
				out:       io.Discard,
				errOut:    io.Discard,
				onReady:   ready,
			})
		}},
		{"runPerfetto without -http", func(ctx context.Context, ready func(perfettoServerInfo)) error {
			prev := perfettoServeReadyHook
			perfettoServeReadyHook = ready
			defer func() { perfettoServeReadyHook = prev }()
			return runPerfetto(ctx, []string{"-no-browser", tracePath})
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			readyCh := make(chan perfettoServerInfo, 1)
			errCh := make(chan error, 1)
			go func() { errCh <- tt.serve(ctx, func(i perfettoServerInfo) { readyCh <- i }) }()

			var info perfettoServerInfo
			select {
			case info = <-readyCh:
			case err := <-errCh:
				t.Fatalf("server exited before ready: %v", err)
			case <-time.After(5 * time.Second):
				t.Fatal("timed out waiting for perfetto server")
			}

			host, _, err := net.SplitHostPort(info.Addr)
			if err != nil {
				t.Fatalf("bound address %q: %v", info.Addr, err)
			}
			ip := net.ParseIP(host)
			if ip == nil {
				t.Fatalf("bound host %q is not an IP address", host)
			}
			if ip.IsUnspecified() {
				t.Errorf("bound address %q is unspecified (wildcard)", info.Addr)
			}
			if !ip.IsLoopback() {
				t.Errorf("bound address %q is not loopback", info.Addr)
			}

			cancel()
			select {
			case err := <-errCh:
				if err != nil {
					t.Errorf("shutdown: %v", err)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("timed out waiting for server shutdown")
			}
		})
	}
}
