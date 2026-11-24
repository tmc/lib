package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os/signal"
	"syscall"
	"time"

	otrstore "github.com/tmc/otr/store"
)

func main() {
	httpAddr := flag.String("http", "127.0.0.1:8080", "HTTP listen address (loopback default)")
	tracePath := flag.String("trace", "", "optional OTLP/JSON or NDJSON trace file to ingest")
	database := flag.String("database", DefaultDatabase, "session database name")
	dbPath := flag.String("db", "", "chDB data directory (used with -tags chdb; empty = temp dir)")
	otrDBPath := flag.String("otr-db", "", "DuckDB path for otr span store (empty = in-memory)")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	st, err := otrstore.Open(*otrDBPath)
	if err != nil {
		log.Fatalf("open otr store: %v", err)
	}
	defer st.Close()

	eng, err := openEngine(*dbPath, *database)
	if err != nil {
		log.Fatalf("open sql engine: %v", err)
	}
	defer eng.Close()

	var ds *Dataset
	if *tracePath != "" {
		ds, err = LoadTraceFile(*tracePath)
		if err != nil {
			log.Fatalf("load trace file: %v", err)
		}
	} else {
		ds = SampleDataset()
	}

	srv := NewServer(st, eng)
	if err := srv.LoadDataset(ctx, ds); err != nil {
		log.Fatalf("load dataset: %v", err)
	}

	httpSrv := &http.Server{
		Addr:              *httpAddr,
		Handler:           srv,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutdownCtx)
	}()

	log.Printf("otr-chdb listening on http://%s (backend=%s, database=%s, spans=%d)",
		*httpAddr, eng.BackendName(), eng.Database(), len(ds.Spans))
	log.Printf("combined UI: http://%s/  |  OTR waterfall: http://%s/otr/  |  SQL API: http://%s/api/query",
		*httpAddr, *httpAddr, *httpAddr)

	if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("http server: %v", err)
	}
}
