package straggler

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

type gatherPayload struct {
	Node string   `json:"node"`
	Runs []GPURun `json:"runs"`
}

// GatherServer is a lightweight stdlib HTTP coordinator that collects [GPURun]
// batches from worker nodes without torchrun or MPI.
type GatherServer struct {
	ln            net.Listener
	srv           *http.Server
	token         string
	expectedNodes int

	mu       sync.Mutex
	byNode   map[string][]GPURun
	doneCh   chan struct{}
	doneOnce sync.Once
}

// NewGatherServer starts listening on addr (use "127.0.0.1:0" for an ephemeral
// port) and accepts submissions until expectedNodes distinct nodes have
// reported. If token is non-empty, callers must present "Authorization: Bearer <token>".
func NewGatherServer(addr, token string, expectedNodes int) (*GatherServer, error) {
	if expectedNodes <= 0 {
		return nil, fmt.Errorf("straggler: expectedNodes must be > 0, got %d", expectedNodes)
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, fmt.Errorf("straggler: listen gather %s: %w", addr, err)
	}
	gs := &GatherServer{
		ln:            ln,
		token:         token,
		expectedNodes: expectedNodes,
		byNode:        make(map[string][]GPURun, expectedNodes),
		doneCh:        make(chan struct{}),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/submit", gs.handleSubmit)
	gs.srv = &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 15 * time.Second,
	}
	go func() {
		_ = gs.srv.Serve(ln)
	}()
	return gs, nil
}

// Addr returns the listener's bound network address (host:port).
func (g *GatherServer) Addr() string {
	return g.ln.Addr().String()
}

// AddLocal records runs from the coordinator node itself without an HTTP hop.
func (g *GatherServer) AddLocal(node string, runs []GPURun) {
	if node == "" {
		node = "coordinator"
	}
	g.record(node, runs)
}

func (g *GatherServer) record(node string, runs []GPURun) {
	g.mu.Lock()
	defer g.mu.Unlock()
	cp := make([]GPURun, len(runs))
	copy(cp, runs)
	for i := range cp {
		if cp[i].Device.Node == "" {
			cp[i].Device.Node = node
		}
	}
	g.byNode[node] = cp
	if len(g.byNode) >= g.expectedNodes {
		g.doneOnce.Do(func() { close(g.doneCh) })
	}
}

func (g *GatherServer) handleSubmit(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	if g.token != "" {
		const prefix = "Bearer "
		auth := r.Header.Get("Authorization")
		if !strings.HasPrefix(auth, prefix) || subtle.ConstantTimeCompare([]byte(auth[len(prefix):]), []byte(g.token)) != 1 {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
	}
	var p gatherPayload
	if err := json.NewDecoder(io.LimitReader(r.Body, 64<<20)).Decode(&p); err != nil {
		http.Error(w, "invalid json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if p.Node == "" {
		http.Error(w, "missing node name", http.StatusBadRequest)
		return
	}
	g.record(p.Node, p.Runs)
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(`{"status":"ok"}`))
}

// Wait blocks until all expected nodes have submitted or ctx is cancelled,
// returning all collected runs in deterministic node order.
func (g *GatherServer) Wait(ctx context.Context) ([]GPURun, error) {
	select {
	case <-g.doneCh:
	case <-ctx.Done():
		return nil, fmt.Errorf("straggler: gather wait: %w", ctx.Err())
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	nodes := make([]string, 0, len(g.byNode))
	for n := range g.byNode {
		nodes = append(nodes, n)
	}
	sort.Strings(nodes)
	var out []GPURun
	for _, n := range nodes {
		out = append(out, g.byNode[n]...)
	}
	return out, nil
}

// Close shuts down the gather HTTP server and closes its listener.
func (g *GatherServer) Close() error {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	err := g.srv.Shutdown(ctx)
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

// SubmitRuns posts a worker node's runs to a [GatherServer] at addr (host:port
// or http://host:port).
func SubmitRuns(ctx context.Context, addr, token, node string, runs []GPURun) error {
	if addr == "" {
		return errors.New("straggler: empty gather address")
	}
	if node == "" {
		return errors.New("straggler: empty node name")
	}
	url := addr
	if !strings.HasPrefix(url, "http://") && !strings.HasPrefix(url, "https://") {
		url = "http://" + url
	}
	url = strings.TrimRight(url, "/") + "/submit"

	body, err := json.Marshal(gatherPayload{Node: node, Runs: runs})
	if err != nil {
		return fmt.Errorf("straggler: encode gather payload: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("straggler: build gather request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("straggler: submit to %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		return fmt.Errorf("straggler: gather server returned %s: %s", resp.Status, strings.TrimSpace(string(msg)))
	}
	return nil
}
