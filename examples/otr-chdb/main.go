package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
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

	if err := run(*httpAddr, *tracePath, *database, *dbPath, *otrDBPath); err != nil {
		log.Printf("%v", err)
		os.Exit(1)
	}
}

func run(httpAddr, tracePath, database, dbPath, otrDBPath string) error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	st, err := otrstore.Open(otrDBPath)
	if err != nil {
		return fmt.Errorf("open otr store: %w", err)
	}
	defer st.Close()

	eng, err := openEngine(dbPath, database)
	if err != nil {
		return fmt.Errorf("open sql engine: %w", err)
	}
	defer eng.Close()

	var ds *Dataset
	if tracePath != "" {
		ds, err = LoadTraceFile(tracePath)
		if err != nil {
			return fmt.Errorf("load trace file: %w", err)
		}
	} else {
		ds = SampleDataset()
	}

	srv := NewServer(st, eng)
	if err := srv.LoadDataset(ctx, ds); err != nil {
		return fmt.Errorf("load dataset: %w", err)
	}

	httpSrv := &http.Server{
		Addr:              httpAddr,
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
		httpAddr, eng.BackendName(), eng.Database(), len(ds.Spans))
	log.Printf("combined UI: http://%s/  |  OTR waterfall: http://%s/otr/  |  SQL API: http://%s/api/query",
		httpAddr, httpAddr, httpAddr)

	if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		return fmt.Errorf("http server: %w", err)
	}
	return nil
}
