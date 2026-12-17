package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"html/template"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultPerfettoHTTPAddr = "127.0.0.1:0"
	defaultPerfettoOrigin   = "https://ui.perfetto.dev"
	perfettoTraceEndpoint   = "/trace.pftrace"
)

// perfettoServeReadyHook is an optional test hook invoked once the local
// Perfetto HTTP server is listening.
var perfettoServeReadyHook func(perfettoServerInfo)

type perfettoServeOptions struct {
	tracePath      string
	httpAddr       string
	perfettoOrigin string
	noBrowser      bool
	out            io.Writer
	errOut         io.Writer
	openBrowser    func(string) error
	onReady        func(perfettoServerInfo)
}

type perfettoServerInfo struct {
	Addr        string
	BaseURL     string
	TraceURL    string
	PerfettoURL string
}

type perfettoLandingData struct {
	FileName    string
	FileSize    string
	PerfettoURL string
	TracePath   string
	Port        string
}

var perfettoLandingTmpl = template.Must(template.New("perfetto-landing").Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><rect width='16' height='16' rx='3' fill='%230969da'/><path d='M3 11L6 6l3 3 4-5' stroke='white' stroke-width='1.75' fill='none' stroke-linecap='round' stroke-linejoin='round'/></svg>">
<title>cudaprof Perfetto trace — {{.FileName}}</title>
<style>
body { overflow-wrap: anywhere; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 42rem; margin: 3rem auto; padding: 0 1.25rem; color: #1f2328; background: #ffffff; line-height: 1.5; }
h1 { font-size: 1.25rem; margin: 0 0 0.5rem; }
p { margin: 0.5rem 0 1rem; color: #57606a; }
.actions { display: flex; gap: 0.75rem; flex-wrap: wrap; margin: 1.25rem 0; }
a.btn { display: inline-block; padding: 0.5rem 1rem; border-radius: 6px; text-decoration: none; font-weight: 600; }
a.primary { background: #0969da; color: #fff; }
a.secondary { background: #f6f8fa; color: #24292f; border: 1px solid #d0d7de; }
code { background: #f6f8fa; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.9em; }
@media (prefers-color-scheme: dark) {
  body { color: #e6edf3; background: #0d1117; }
  p { color: #8b949e; }
  a.primary { background: #2f81f7; color: #fff; }
  a.secondary { background: #21262d; color: #e6edf3; border-color: #30363d; }
  code { background: #161b22; color: #e6edf3; }
}
` + reportCSS + `</style>
</head>
<body>
<div class="report-head"><strong>cudaprof</strong><span>Perfetto</span></div>
<h1>{{.FileName}}</h1>
<p>Size: {{.FileSize}}</p>
<div class="actions">
  <a class="btn primary" href="{{.PerfettoURL}}" target="_blank" rel="noopener">Open in Perfetto UI</a>
  <a class="btn secondary" href="{{.TracePath}}" download="{{.FileName}}">Download {{.FileName}}</a>
</div>
<p>Over SSH, forward port {{.Port}} with <code>ssh -L {{.Port}}:127.0.0.1:{{.Port}} &lt;host&gt;</code> and open this page locally.</p>
</body>
</html>
`))

func isPerfettoTracePath(path string) bool {
	return strings.EqualFold(filepath.Ext(path), ".pftrace")
}

func normalizePerfettoOrigin(raw string) (string, error) {
	if raw == "" {
		raw = defaultPerfettoOrigin
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("invalid perfetto origin %q: %w", raw, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", fmt.Errorf("invalid perfetto origin %q: scheme must be http or https", raw)
	}
	if u.Host == "" {
		return "", fmt.Errorf("invalid perfetto origin %q: missing host", raw)
	}
	if u.Path != "" && u.Path != "/" {
		return "", fmt.Errorf("invalid perfetto origin %q: origin must not include path", raw)
	}
	return u.Scheme + "://" + u.Host, nil
}

func perfettoDeepLinkURL(origin, traceURL, title string) string {
	origin = strings.TrimRight(origin, "/")
	link := origin + "/#!/?url=" + traceURL + "&hideSidebar=false"
	if title != "" {
		link += "&title=" + url.QueryEscape(title)
	}
	return link
}

func formatBrowserBaseURL(addr string) (baseURL, port string) {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return "http://" + addr, ""
	}
	switch host {
	case "", "0.0.0.0", "::":
		host = "127.0.0.1"
	}
	return "http://" + net.JoinHostPort(host, port), port
}

func formatPerfettoByteSize(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.2f GiB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.2f MiB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KiB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}

func setPerfettoCORSHeaders(w http.ResponseWriter, origin string) {
	h := w.Header()
	h.Set("Access-Control-Allow-Origin", origin)
	h.Set("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
	h.Set("Access-Control-Allow-Headers", "Range, Content-Type")
	h.Set("Access-Control-Expose-Headers", "Content-Length, Content-Range, Accept-Ranges")
	h.Set("Vary", "Origin")
	h.Set("Cache-Control", "no-store")
}

func newPerfettoServeHandler(tracePath, origin, perfettoURL, port string, logOut io.Writer) http.Handler {
	var logMu sync.Mutex
	logf := func(format string, args ...any) {
		if logOut == nil {
			return
		}
		logMu.Lock()
		fmt.Fprintf(logOut, format, args...)
		logMu.Unlock()
	}

	mux := http.NewServeMux()
	mux.HandleFunc(perfettoTraceEndpoint, func(w http.ResponseWriter, r *http.Request) {
		setPerfettoCORSHeaders(w, origin)
		switch r.Method {
		case http.MethodOptions:
			w.WriteHeader(http.StatusNoContent)
			return
		case http.MethodGet, http.MethodHead:
		default:
			w.Header().Set("Allow", "GET, HEAD, OPTIONS")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		f, err := os.Open(tracePath)
		if err != nil {
			http.Error(w, "trace unavailable", http.StatusNotFound)
			return
		}
		defer f.Close()

		info, err := f.Stat()
		if err != nil || info.IsDir() {
			http.Error(w, "trace unavailable", http.StatusNotFound)
			return
		}

		w.Header().Set("Content-Type", "application/octet-stream")
		http.ServeContent(w, r, filepath.Base(tracePath), info.ModTime(), f)

		if r.Method == http.MethodGet {
			if rng := r.Header.Get("Range"); rng != "" {
				logf("perfetto: fetched %s (%s, %s)\n", perfettoTraceEndpoint, rng, formatPerfettoByteSize(info.Size()))
			} else {
				logf("perfetto: fetched %s (%s)\n", perfettoTraceEndpoint, formatPerfettoByteSize(info.Size()))
			}
		}
	})

	mux.HandleFunc("/favicon.ico", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNoContent)
	})

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var sizeStr string
		if info, err := os.Stat(tracePath); err == nil {
			sizeStr = formatPerfettoByteSize(info.Size())
		} else {
			sizeStr = "unknown"
		}
		var buf bytes.Buffer
		data := perfettoLandingData{
			FileName:    filepath.Base(tracePath),
			FileSize:    sizeStr,
			PerfettoURL: perfettoURL,
			TracePath:   perfettoTraceEndpoint,
			Port:        port,
		}
		if err := perfettoLandingTmpl.Execute(&buf, data); err != nil {
			http.Error(w, "render error", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusOK)
			return
		}
		_, _ = w.Write(buf.Bytes())
	})

	return mux
}

func launchPerfettoBrowser(targetURL string) error {
	var cmd *exec.Cmd
	if browser := strings.TrimSpace(os.Getenv("BROWSER")); browser != "" {
		fields := strings.Fields(browser)
		cmd = exec.Command(fields[0], append(fields[1:], targetURL)...)
	} else {
		switch runtime.GOOS {
		case "darwin":
			cmd = exec.Command("open", targetURL)
		case "windows":
			cmd = exec.Command("cmd", "/c", "start", "", targetURL)
		default:
			cmd = exec.Command("xdg-open", targetURL)
		}
	}
	return cmd.Start()
}

func servePerfettoTrace(ctx context.Context, opts perfettoServeOptions) error {
	info, err := os.Stat(opts.tracePath)
	if err != nil {
		return fmt.Errorf("perfetto: stat %s: %w", opts.tracePath, err)
	}
	if info.IsDir() {
		return fmt.Errorf("perfetto: %s is a directory", opts.tracePath)
	}

	origin, err := normalizePerfettoOrigin(opts.perfettoOrigin)
	if err != nil {
		return err
	}

	httpAddr := opts.httpAddr
	if httpAddr == "" {
		httpAddr = defaultPerfettoHTTPAddr
	}
	out := opts.out
	if out == nil {
		out = os.Stdout
	}
	errOut := opts.errOut
	if errOut == nil {
		errOut = os.Stderr
	}
	openFn := opts.openBrowser
	if openFn == nil {
		openFn = launchPerfettoBrowser
	}

	ln, err := net.Listen("tcp", httpAddr)
	if err != nil {
		return fmt.Errorf("perfetto: listen %s: %w", httpAddr, err)
	}
	defer ln.Close()

	baseURL, port := formatBrowserBaseURL(ln.Addr().String())
	traceURL := baseURL + perfettoTraceEndpoint
	perfettoURL := perfettoDeepLinkURL(origin, traceURL, filepath.Base(opts.tracePath))

	srvInfo := perfettoServerInfo{
		Addr:        ln.Addr().String(),
		BaseURL:     baseURL,
		TraceURL:    traceURL,
		PerfettoURL: perfettoURL,
	}

	handler := newPerfettoServeHandler(opts.tracePath, origin, perfettoURL, port, out)
	server := &http.Server{
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	fmt.Fprintf(out, "perfetto: serving %s at %s (local: %s; press Ctrl-C to stop)\n",
		filepath.Base(opts.tracePath), perfettoURL, baseURL)

	if opts.onReady != nil {
		opts.onReady(srvInfo)
	} else if perfettoServeReadyHook != nil {
		perfettoServeReadyHook(srvInfo)
	}

	if !opts.noBrowser {
		if err := openFn(perfettoURL); err != nil {
			fmt.Fprintf(errOut, "perfetto: open browser: %v\n", err)
		}
	}

	serveErr := make(chan error, 1)
	go func() {
		err := server.Serve(ln)
		if errors.Is(err, http.ErrServerClosed) {
			err = nil
		}
		serveErr <- err
	}()

	select {
	case err := <-serveErr:
		return err
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = server.Shutdown(shutdownCtx)
		return <-serveErr
	}
}

func runPerfettoCommand(args []string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return runPerfetto(ctx, args)
}

func runPerfetto(ctx context.Context, args []string) error {
	if len(args) == 0 || (len(args) == 1 && isHelpFlag(args[0])) {
		printPerfettoHelp()
		return nil
	}
	return runExport(ctx, append([]string{"-open"}, args...))
}

func printPerfettoHelp() {
	fmt.Fprint(os.Stdout, `Usage: cudaprof perfetto [options] <capture.pprof|trace.pftrace>

Exports a capture to Perfetto (.pftrace) if needed, starts a local loopback
HTTP server with CORS headers for ui.perfetto.dev, and opens the trace in
Perfetto UI. Accepts an existing .pftrace file directly without re-exporting.

Alias: cudaprof timeline

Options:
  -no-browser              print the Perfetto URL without opening a browser
  -http=ADDR               listen address (default 127.0.0.1:0)
  -perfetto-origin=URL     Perfetto UI origin (default https://ui.perfetto.dev)
  -o <path>                output .pftrace path when exporting a .pprof capture

All cudaprof export options (-summary, -detail, -demangle, -steps, etc.) are
also accepted when the input is a .pprof capture.
`)
}
