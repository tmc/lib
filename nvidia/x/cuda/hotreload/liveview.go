package hotreload

import (
	"crypto/rand"
	"crypto/subtle"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed liveview.html
var liveViewPage []byte

// StrictCSP is the Content-Security-Policy header set on LiveView responses.
const StrictCSP = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'"

// LiveViewConfig configures the security and authentication behavior of [LiveView].
type LiveViewConfig struct {
	// BearerToken is the per-session secret required in Authorization: Bearer <token>.
	// When empty and AllowUnauthenticatedLoopback is false, NewLiveView generates
	// a random 32-byte hex token accessible via LiveView.Token.
	BearerToken string

	// AllowQueryToken permits ?token=<token> as a fallback to Authorization: Bearer
	// for browser EventSource connections that cannot set custom request headers.
	AllowQueryToken bool

	// AllowUnauthenticatedLoopback disables bearer-token authentication for local
	// interactive CLI demos. Loopback Host, Origin, and Sec-Fetch-Site checks
	// remain enforced.
	AllowUnauthenticatedLoopback bool

	// PaneCache optionally serves on-demand panes at GET /api/pane?gen=N&name=X
	// so expensive PTX/SASS/Tile rendering does not block SSE publishing.
	PaneCache *LazyPaneCache
}

// LiveView is a read-only HTTP handler that serves a self-contained kernel
// hot-reload instrument page, JSON state snapshots, Server-Sent Events, and
// optional profile HTML artifacts.
type LiveView struct {
	cfg   LiveViewConfig
	token string

	mu           sync.Mutex
	hasSnap      bool
	lastSnap     Snapshot
	snapJSON     []byte
	overviewHTML string
	compareHTML  string
	paneCache    *LazyPaneCache
	subs         map[chan []byte]struct{}
	mux          *http.ServeMux
}

// NewLiveView constructs a LiveView with the given configuration.
func NewLiveView(cfg LiveViewConfig) *LiveView {
	tok := cfg.BearerToken
	if tok == "" && !cfg.AllowUnauthenticatedLoopback {
		var b [32]byte
		_, _ = rand.Read(b[:])
		tok = hex.EncodeToString(b[:])
	}
	v := &LiveView{
		cfg:       cfg,
		token:     tok,
		paneCache: cfg.PaneCache,
		subs:      make(map[chan []byte]struct{}),
		mux:       http.NewServeMux(),
	}
	v.mux.HandleFunc("GET /{$}", v.handleIndex)
	v.mux.HandleFunc("GET /api/state", v.handleState)
	v.mux.HandleFunc("GET /state", v.handleState)
	v.mux.HandleFunc("GET /api/pane", v.handlePane)
	v.mux.HandleFunc("GET /events", v.handleEvents)
	v.mux.HandleFunc("GET /artifacts/overview.html", v.handleOverview)
	v.mux.HandleFunc("GET /artifacts/compare.html", v.handleCompare)
	return v
}

// SetPaneCache attaches or replaces the [LazyPaneCache] used by GET /api/pane.
func (v *LiveView) SetPaneCache(cache *LazyPaneCache) {
	v.mu.Lock()
	v.paneCache = cache
	v.mu.Unlock()
}

// Token returns the configured or generated bearer token. It is empty when
// AllowUnauthenticatedLoopback is true and no BearerToken was supplied.
func (v *LiveView) Token() string {
	return v.token
}

// Publish stores snap and fans it out to all active SSE subscribers.
// Subscribers that fall behind drop the intermediate snapshot and receive the
// next one.
func (v *LiveView) Publish(snap Snapshot) error {
	v.mu.Lock()
	snap.HasOverview = v.overviewHTML != ""
	snap.HasCompare = v.compareHTML != ""
	b, err := json.Marshal(snap)
	if err != nil {
		v.mu.Unlock()
		return fmt.Errorf("hotreload: marshal snapshot: %w", err)
	}
	v.hasSnap = true
	v.lastSnap = snap
	v.snapJSON = b
	v.broadcastLocked(b)
	v.mu.Unlock()
	return nil
}

// SetProfileHTML updates the optional read-only profile artifact slots
// (e.g. cudaprof overview -html and compare -html outputs). If a snapshot has
// already been published, subscribers are notified of the updated artifact
// availability.
func (v *LiveView) SetProfileHTML(overviewHTML, compareHTML string) {
	v.mu.Lock()
	v.overviewHTML = overviewHTML
	v.compareHTML = compareHTML
	if v.hasSnap {
		snap := v.lastSnap
		snap.HasOverview = overviewHTML != ""
		snap.HasCompare = compareHTML != ""
		if b, err := json.Marshal(snap); err == nil {
			v.lastSnap = snap
			v.snapJSON = b
			v.broadcastLocked(b)
		}
	}
	v.mu.Unlock()
}

func (v *LiveView) broadcastLocked(b []byte) {
	for ch := range v.subs {
		select {
		case ch <- b:
		default:
		}
	}
}

// Subscribe returns a channel of marshaled Snapshot JSON payloads primed with
// the latest snapshot (if any), and a cancel function that unsubscribes.
func (v *LiveView) Subscribe() (<-chan []byte, func()) {
	ch := make(chan []byte, 4)
	v.mu.Lock()
	v.subs[ch] = struct{}{}
	if v.snapJSON != nil {
		ch <- v.snapJSON
	}
	v.mu.Unlock()
	return ch, func() {
		v.mu.Lock()
		delete(v.subs, ch)
		v.mu.Unlock()
	}
}

// ServeHTTP enforces loopback Host validation, Origin/Sec-Fetch-Site rejection,
// read-only HTTP methods, strict security headers, and bearer-token auth before
// dispatching to the read-only routes.
func (v *LiveView) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Security-Policy", StrictCSP)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")

	if !isLoopbackHost(r.Host) {
		http.Error(w, "forbidden: non-loopback host", http.StatusForbidden)
		return
	}
	if r.Header.Get("Origin") != "" {
		http.Error(w, "forbidden: cross-origin request", http.StatusForbidden)
		return
	}
	if sfs := r.Header.Get("Sec-Fetch-Site"); sfs != "" && sfs != "same-origin" && sfs != "none" {
		http.Error(w, "forbidden: cross-site request", http.StatusForbidden)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if !v.authorized(r) {
		w.Header().Set("WWW-Authenticate", `Bearer realm="hotreload"`)
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	v.mux.ServeHTTP(w, r)
}

func (v *LiveView) authorized(r *http.Request) bool {
	if v.cfg.AllowUnauthenticatedLoopback {
		return true
	}
	if v.token == "" {
		return false
	}
	if auth := r.Header.Get("Authorization"); strings.HasPrefix(auth, "Bearer ") {
		got := strings.TrimPrefix(auth, "Bearer ")
		if subtle.ConstantTimeCompare([]byte(got), []byte(v.token)) == 1 {
			return true
		}
		return false
	}
	if v.cfg.AllowQueryToken {
		if q := r.URL.Query().Get("token"); q != "" {
			return subtle.ConstantTimeCompare([]byte(q), []byte(v.token)) == 1
		}
	}
	return false
}

func isLoopbackHost(hostport string) bool {
	if hostport == "" {
		return false
	}
	host := hostport
	if strings.HasPrefix(hostport, "[") {
		if h, _, err := net.SplitHostPort(hostport); err == nil {
			host = h
		} else if strings.HasSuffix(hostport, "]") {
			host = hostport[1 : len(hostport)-1]
		} else {
			return false
		}
	} else if h, _, err := net.SplitHostPort(hostport); err == nil {
		host = h
	}
	switch strings.ToLower(host) {
	case "127.0.0.1", "localhost", "::1":
		return true
	default:
		return false
	}
}

func (v *LiveView) handleIndex(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(liveViewPage)
}

func (v *LiveView) handleState(w http.ResponseWriter, r *http.Request) {
	v.mu.Lock()
	b := v.snapJSON
	v.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if b == nil {
		_, _ = w.Write([]byte("{}"))
		return
	}
	_, _ = w.Write(b)
}

func (v *LiveView) handlePane(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	if name == "" {
		http.Error(w, "missing name query parameter", http.StatusBadRequest)
		return
	}
	v.mu.Lock()
	cache := v.paneCache
	latestGen := 0
	if v.hasSnap && v.lastSnap.Current != nil {
		latestGen = v.lastSnap.Current.ID
	}
	v.mu.Unlock()

	if cache == nil {
		http.NotFound(w, r)
		return
	}

	genID := latestGen
	if rawGen := r.URL.Query().Get("gen"); rawGen != "" {
		parsed, err := strconv.Atoi(rawGen)
		if err != nil || parsed <= 0 {
			http.Error(w, "invalid gen query parameter", http.StatusBadRequest)
			return
		}
		genID = parsed
	}
	if genID <= 0 {
		http.NotFound(w, r)
		return
	}

	pane, err := cache.Get(r.Context(), genID, name)
	if err != nil {
		if errors.Is(err, ErrPaneNotFound) {
			http.NotFound(w, r)
			return
		}
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	b, err := json.Marshal(pane)
	if err != nil {
		http.Error(w, "marshal pane failed", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(b)
}

func (v *LiveView) handleEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")

	ch, cancel := v.Subscribe()
	defer cancel()

	tick := time.NewTicker(15 * time.Second)
	defer tick.Stop()

	for id := 1; ; {
		select {
		case <-r.Context().Done():
			return
		case <-tick.C:
			_, _ = fmt.Fprint(w, ": keepalive\n\n")
		case b := <-ch:
			if err := WriteSSEEvent(w, "gen", id, b); err != nil {
				return
			}
			id++
		}
		flusher.Flush()
	}
}

func (v *LiveView) handleOverview(w http.ResponseWriter, r *http.Request) {
	v.mu.Lock()
	html := v.overviewHTML
	v.mu.Unlock()
	if html == "" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = io.WriteString(w, html)
}

func (v *LiveView) handleCompare(w http.ResponseWriter, r *http.Request) {
	v.mu.Lock()
	html := v.compareHTML
	v.mu.Unlock()
	if html == "" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = io.WriteString(w, html)
}

// WriteSSEEvent writes one Server-Sent Event frame. Data must not contain raw
// newlines (which holds for compact encoding/json output).
func WriteSSEEvent(w io.Writer, event string, id int, data []byte) error {
	if slices.Contains(data, '\n') {
		return fmt.Errorf("hotreload: sse data contains newline")
	}
	_, err := fmt.Fprintf(w, "event: %s\nid: %d\ndata: %s\n\n", event, id, data)
	return err
}
