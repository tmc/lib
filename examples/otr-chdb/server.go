package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"

	otrreceiver "github.com/tmc/otr/receiver"
	otrstore "github.com/tmc/otr/store"
	otrweb "github.com/tmc/otr/web"
)

// Server combines github.com/tmc/otr's trace receiver + web UI with
// read-only mcp-clickhouse-aligned SQL endpoints backed by Engine.
type Server struct {
	otrStore *otrstore.Store
	engine   Engine
	mux      *http.ServeMux
	handler  http.Handler
}

// NewServer constructs a combined HTTP server with otr mounted at /otr/ and
// read-only SQL endpoints at /api/databases, /api/tables, and /api/query.
func NewServer(st *otrstore.Store, eng Engine) *Server {
	mux := http.NewServeMux()
	s := &Server{
		otrStore: st,
		engine:   eng,
		mux:      mux,
	}

	// Mount OTR web UI and OTLP/gotrace receivers.
	otrweb.RegisterRoutes(mux, st, nil, otrweb.Options{BasePath: "/otr/"})
	recv := otrreceiver.NewHandler(st)
	mux.Handle("POST /v1/traces", recv)
	mux.Handle("POST /v1/gotrace", recv)

	// Combined landing page.
	mux.HandleFunc("GET /{$}", s.handleIndex)

	// Read-only mcp-clickhouse-aligned SQL endpoints.
	mux.HandleFunc("GET /api/databases", s.handleListDatabases)
	mux.HandleFunc("GET /api/tables", s.handleListTables)
	mux.HandleFunc("POST /api/query", s.handleQuery)
	mux.HandleFunc("GET /api/query", s.handleQuery)

	s.handler = securityHeaders(mux)
	return s
}

// ServeHTTP implements http.Handler.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.handler.ServeHTTP(w, r)
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		next.ServeHTTP(w, r)
	})
}

// LoadDataset ingests ds into BOTH the otr DuckDB span store and the SQL engine.
func (s *Server) LoadDataset(ctx context.Context, ds *Dataset) error {
	if ds == nil {
		return nil
	}
	if len(ds.Spans) > 0 {
		if err := s.otrStore.InsertSpans(ctx, ToOTRSpans(ds.Spans)); err != nil {
			return fmt.Errorf("insert otr spans: %w", err)
		}
	}
	if err := s.engine.LoadDataset(ctx, ds); err != nil {
		return fmt.Errorf("load sql engine dataset: %w", err)
	}
	return nil
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	html := strings.ReplaceAll(indexHTML, "__BACKEND__", s.engine.BackendName())
	html = strings.ReplaceAll(html, "__DATABASE__", s.engine.Database())
	_, _ = w.Write([]byte(html))
}

func (s *Server) handleListDatabases(w http.ResponseWriter, r *http.Request) {
	resp, err := s.engine.ListDatabases(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleListTables(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	req := ListTablesRequest{
		Database:               q.Get("database"),
		Like:                   q.Get("like"),
		NotLike:                q.Get("not_like"),
		PageToken:              q.Get("page_token"),
		IncludeDetailedColumns: q.Get("include_detailed_columns") == "true" || q.Get("include_detailed_columns") == "1",
	}
	if ps := q.Get("page_size"); ps != "" {
		n, err := strconv.Atoi(ps)
		if err != nil || n <= 0 {
			writeJSONError(w, http.StatusBadRequest, fmt.Errorf("invalid page_size %q", ps))
			return
		}
		req.PageSize = n
	}
	resp, err := s.engine.ListTables(r.Context(), req)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleQuery(w http.ResponseWriter, r *http.Request) {
	var req RunQueryRequest
	if r.Method == http.MethodGet {
		req.SQL = r.URL.Query().Get("sql")
		req.Database = r.URL.Query().Get("database")
		if lim := r.URL.Query().Get("limit"); lim != "" {
			if n, err := strconv.Atoi(lim); err == nil {
				req.Limit = n
			}
		}
	} else {
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
		if err := dec.Decode(&req); err != nil {
			writeJSONError(w, http.StatusBadRequest, fmt.Errorf("invalid json body: %w", err))
			return
		}
	}
	resp, err := s.engine.RunQuery(r.Context(), req)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]string{"error": err.Error()})
}
