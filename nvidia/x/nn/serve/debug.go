package serve

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"

	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// DebugRoutes configures optional serving diagnostics and hot-swap routes.
// Authorize must authenticate and authorize each debug request. GPUVis supplies
// a decoded flight ring snapshot that is safe to read for the request's lifetime.
// Telemetry supplies a GPUVis snapshot with optional NCCL and profiler data.
// Configure at most one of GPUVis and Telemetry.
// Hotswap supplies the application's handler. Configure its receipt policy
// before mounting it. The caller owns its lifecycle.
type DebugRoutes struct {
	Authorize func(*http.Request) bool
	GPUVis    func(context.Context) (*iket.FlightRingSnapshot, error)
	Telemetry func(context.Context) (*GPUVisSnapshot, error)
	Hotswap   http.Handler
}

// HandlerWithDebug serves the usual inference routes and the configured debug
// routes. Authorize wraps /debug/gpuvis and /debug/hotswap. The existing
// /debug/trace.pftrace route keeps its original behavior, so deployments that
// expose it must retain their existing authorization boundary. The hot-swap
// handler receives requests with /debug/hotswap stripped.
func (s *Server) HandlerWithDebug(routes DebugRoutes) (http.Handler, error) {
	mux := s.mux()
	if routes.GPUVis != nil && routes.Telemetry != nil {
		return nil, errors.New("serve: configure one GPUVis provider")
	}
	if routes.GPUVis == nil && routes.Telemetry == nil && routes.Hotswap == nil {
		return mux, nil
	}
	if routes.Authorize == nil {
		return nil, errors.New("serve: debug routes require authorization")
	}
	authorize := func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Cache-Control", "no-store")
			if !routes.Authorize(r) {
				http.Error(w, "Forbidden", http.StatusForbidden)
				return
			}
			next.ServeHTTP(w, r)
		})
	}
	if routes.GPUVis != nil || routes.Telemetry != nil {
		mux.Handle("/debug/gpuvis", authorize(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet {
				w.Header().Set("Allow", http.MethodGet)
				http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
				return
			}
			var b bytes.Buffer
			var exportErr error
			if routes.Telemetry != nil {
				snap, err := routes.Telemetry(r.Context())
				if err != nil || snap == nil {
					http.Error(w, "GPUVis snapshot unavailable", http.StatusServiceUnavailable)
					return
				}
				var timeline *iket.GPUVisTimeline
				timeline, exportErr = snap.Timeline()
				if exportErr == nil {
					exportErr = json.NewEncoder(&b).Encode(timeline)
				}
			} else {
				snap, err := routes.GPUVis(r.Context())
				if err != nil || snap == nil {
					http.Error(w, "GPUVis snapshot unavailable", http.StatusServiceUnavailable)
					return
				}
				exportErr = iket.ExportGPUVisTimeline(&b, snap)
			}
			if exportErr != nil {
				http.Error(w, "GPUVis export failed", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = b.WriteTo(w)
		})))
	}
	if routes.Hotswap != nil {
		// Handle the base path explicitly so ServeMux does not send an
		// authorization-free trailing-slash redirect.
		const prefix = "/debug/hotswap"
		mux.Handle(prefix, authorize(http.NotFoundHandler()))
		mux.Handle(prefix+"/", authorize(http.StripPrefix(prefix, routes.Hotswap)))
	}
	return mux, nil
}
