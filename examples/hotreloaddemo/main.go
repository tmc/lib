// Hotreloaddemo watches a CUDA kernel source and, on every change,
// validates and compiles it with NVRTC, patches it into a live CUDA graph,
// checks it against a CPU reference, profiles it with CUDA events, and pushes
// the results to a self-contained web page over Server-Sent Events.
//
// Usage:
//
//	hotreloaddemo [-dir kernels] [-http 127.0.0.1:8090]
//
// The directory holds saxpy.cu, the kernel under edit, and optionally
// tile.cu, a CUDA Tile kernel that is only compiled and displayed.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

var (
	dir      = flag.String("dir", "kernels", "directory holding saxpy.cu and tile.cu")
	addr     = flag.String("http", "127.0.0.1:8090", "loopback address to serve on")
	elems    = flag.Int("n", 1<<24, "elements per vector")
	replays  = flag.Int("replays", 200, "graph replays to time per generation")
	poll     = flag.Duration("poll", 100*time.Millisecond, "poll interval")
	recap    = flag.Bool("recapture", false, "recapture the graph on every change instead of patching it")
	nvdisasm = flag.String("nvdisasm", "", "nvdisasm path for the SASS fallback (default: PATH, then /usr/local/cuda/bin)")
	noAuth   = flag.Bool("no-auth", true, "allow unauthenticated loopback access for interactive CLI demo")
)

func main() {
	log.SetFlags(log.Ltime | log.Lmicroseconds)
	flag.Parse()
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	host, _, err := net.SplitHostPort(*addr)
	if err != nil {
		return fmt.Errorf("parse -http: %w", err)
	}
	if ip := net.ParseIP(host); ip == nil || !ip.IsLoopback() {
		return fmt.Errorf("-http %s is not a loopback address", *addr)
	}
	e, err := newEngine(*elems, *replays, *recap)
	if err != nil {
		return err
	}
	sess := hotreload.NewSession(e.describe(), e.n)
	paneCache := hotreload.NewLazyPaneCache(64)
	lv := hotreload.NewLiveView(hotreload.LiveViewConfig{
		AllowUnauthenticatedLoopback: *noAuth,
		AllowQueryToken:              true,
		PaneCache:                    paneCache,
	})
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		return err
	}
	url := fmt.Sprintf("http://%s/", ln.Addr())
	if !*noAuth && lv.Token() != "" {
		url += "?token=" + lv.Token()
	}
	log.Printf("serving %s on %s (run_id=%s)", url, e.describe(), sess.RunID())
	go http.Serve(ln, lv)

	r := &renderer{dev: e.dev, nvdisasm: nvdisasmPath()}
	var seen, pending string
	var pendingAt time.Time
	for ; ; time.Sleep(*poll) {
		src, tileSrc, sum, err := readSources(*dir)
		if err != nil {
			log.Print(err)
			continue
		}
		// Reload once the same new content is seen on two polls,
		// so a partially copied file is not compiled.
		switch {
		case sum == seen:
			continue
		case sum != pending:
			pending, pendingAt = sum, time.Now()
			continue
		}
		seen = sum
		reload(e, r, sess, lv, paneCache, src, tileSrc, sum, pendingAt)
	}
}

// reload runs one generation and publishes it without blocking on expensive
// SASS/Tile pane rendering (which is served on demand via LazyPaneCache).
func reload(e *engine, r *renderer, sess *hotreload.Session, lv *hotreload.LiveView, paneCache *hotreload.LazyPaneCache, src, tileSrc, sum string, detected time.Time) {
	g := sess.BeginAttempt(sum)
	c := e.load(&g, src)
	tPanes := time.Now()
	panes := r.renderLazy(g.ID, src, tileSrc, c, paneCache)
	g.Timings.PanesNS = hotreload.DurationPtr(time.Since(tPanes))
	g.Timings.PublishNS = hotreload.DurationPtr(time.Since(detected))
	snap := sess.Record(g, panes)
	if err := lv.Publish(snap); err != nil {
		log.Print(err)
	}
	cur := snap.Current
	var p50, p95, gbs, maxErr float64
	if cur.P50US != nil {
		p50 = *cur.P50US
	}
	if cur.P95US != nil {
		p95 = *cur.P95US
	}
	if cur.GBs != nil {
		gbs = *cur.GBs
	}
	if cur.MaxErr != nil {
		maxErr = *cur.MaxErr
	}
	var compileMS, panesMS, pubMS float64
	if cur.Timings.CompileNS != nil {
		compileMS = float64(*cur.Timings.CompileNS) / 1e6
	}
	if cur.Timings.PanesNS != nil {
		panesMS = float64(*cur.Timings.PanesNS) / 1e6
	}
	if cur.Timings.PublishNS != nil {
		pubMS = float64(*cur.Timings.PublishNS) / 1e6
	}
	log.Printf("gen %d sha %s %s swap=%s serving=%d pass=%v maxerr=%.3g p50=%.2fus p95=%.2fus %.0fGB/s compile=%.0fms panes=%.0fms detect->publish=%.0fms %s",
		cur.ID, cur.Digest[:12], cur.Status, cur.Swap, snap.ServingGenerationID, cur.ParityPassed, maxErr, p50, p95, gbs, compileMS, panesMS, pubMS, cur.Err)
}

func readSources(dir string) (src, tileSrc, sum string, err error) {
	b, err := os.ReadFile(filepath.Join(dir, kernelName+".cu"))
	if err != nil {
		return "", "", "", err
	}
	t, _ := os.ReadFile(filepath.Join(dir, "tile.cu")) // optional
	h := sha256.New()
	h.Write(b)
	h.Write([]byte{0})
	h.Write(t)
	return string(b), string(t), hex.EncodeToString(h.Sum(nil)), nil
}

func nvdisasmPath() string {
	if *nvdisasm != "" {
		return *nvdisasm
	}
	if p, err := exec.LookPath("nvdisasm"); err == nil {
		return p
	}
	return "/usr/local/cuda/bin/nvdisasm"
}
