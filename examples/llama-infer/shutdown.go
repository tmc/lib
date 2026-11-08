package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

// shutdownTimeout bounds how long serve waits for in-flight handlers to
// return after their contexts are canceled.
const shutdownTimeout = 5 * time.Second

// notifyShutdown returns a context that is canceled on the first SIGINT or
// SIGTERM. Once that happens the default signal behavior is restored, so a
// second signal during shutdown terminates the process at once with a
// non-zero status. The returned stop function releases the signal handler.
func notifyShutdown() (context.Context, context.CancelFunc) {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	context.AfterFunc(ctx, stop)
	return ctx, stop
}

// serve serves h on ln until ctx is done or the server fails.
//
// When ctx is done, serve stops accepting connections, cancels the contexts
// of in-flight requests so that streaming responses end, and waits up to
// shutdownTimeout for their handlers to return before closing the remaining
// connections. A shutdown requested through ctx returns nil.
func serve(ctx context.Context, ln net.Listener, h http.Handler) error {
	requests, cancelRequests := context.WithCancel(context.WithoutCancel(ctx))
	defer cancelRequests()
	srv := &http.Server{
		Handler:     h,
		BaseContext: func(net.Listener) context.Context { return requests },
	}
	served := make(chan error, 1)
	go func() { served <- srv.Serve(ln) }()

	select {
	case err := <-served:
		return fmt.Errorf("serve http: %w", err)
	case <-ctx.Done():
	}
	cancelRequests()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		return errors.Join(fmt.Errorf("shut down http server: %w", err), srv.Close())
	}
	if err := <-served; !errors.Is(err, http.ErrServerClosed) {
		return fmt.Errorf("serve http: %w", err)
	}
	return nil
}
