package serve

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"

	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"

	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// DebugRoutes configures optional serving diagnostics and hot-swap routes.
// Authorize must authenticate and authorize each debug request. GPUVis supplies
// a decoded flight ring snapshot that is safe to read for the request's lifetime.
// Telemetry supplies a GPUVis snapshot with optional NCCL and profiler data.
// Snapshot supplies an active generation and its associated diagnostics.
// Configure at most one of GPUVis, Telemetry and Snapshot.
// Hotswap supplies the application's handler. Configure its receipt policy
// before mounting it. Admission handles the receipt-gated kernel push at
// POST /debug/hotswap. When both handlers are configured, Hotswap must be a
// qualified-stage HTTP API handler. The application owns their resources.
type DebugRoutes struct {
	Authorize func(*http.Request) bool
	GPUVis    func(context.Context) (*iket.FlightRingSnapshot, error)
	Telemetry func(context.Context) (*GPUVisSnapshot, error)
	Snapshot  func(context.Context) (*DebugSnapshot, error)
	Hotswap   http.Handler
	Admission *httpapi.Handler
}

// HandlerWithDebug serves the usual inference routes and the configured debug
// routes. Authorize wraps /debug/gpuvis and /debug/hotswap. The existing
// /debug/trace.pftrace route keeps its original behavior, so deployments that
// expose it must retain their existing authorization boundary. The hot-swap
// handler receives requests with /debug/hotswap stripped.
func (s *Server) HandlerWithDebug(routes DebugRoutes) (http.Handler, error) {
	if err := routes.validate(); err != nil {
		return nil, err
	}
	mux := s.mux()
	routes.mount(mux)
	return mux, nil
}

func (routes DebugRoutes) validate() error {
	providers := 0
	for _, configured := range []bool{routes.GPUVis != nil, routes.Telemetry != nil, routes.Snapshot != nil} {
		if configured {
			providers++
		}
	}
	if providers > 1 {
		return errors.New("serve: configure one GPUVis provider")
	}
	if routes.Admission != nil && !routes.Admission.HasAdmissionGate() {
		return errors.New("serve: hot-swap admission requires a guarded handler")
	}
	if routes.Admission != nil && routes.Hotswap != nil {
		stages, ok := routes.Hotswap.(*httpapi.Handler)
		if !ok || !stages.QualifiedStagesOnly() {
			return errors.New("serve: kernel admission requires a qualified-only stage handler on the hot-swap subtree")
		}
	}
	if (providers > 0 || routes.Hotswap != nil || routes.Admission != nil) && routes.Authorize == nil {
		return errors.New("serve: debug routes require authorization")
	}
	return nil
}

func (routes DebugRoutes) mount(mux *http.ServeMux) {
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
	if routes.GPUVis != nil || routes.Telemetry != nil || routes.Snapshot != nil {
		mux.Handle("/debug/gpuvis", authorize(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodGet {
				w.Header().Set("Allow", http.MethodGet)
				http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
				return
			}
			var b bytes.Buffer
			var exportErr error
			if routes.Snapshot != nil {
				snap, err := routes.Snapshot(r.Context())
				if err != nil || snap == nil {
					http.Error(w, "GPUVis snapshot unavailable", http.StatusServiceUnavailable)
					return
				}
				exportErr = json.NewEncoder(&b).Encode(snap)
			} else if routes.Telemetry != nil {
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
	const prefix = "/debug/hotswap"
	if routes.Admission != nil {
		mux.Handle(prefix, authorize(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				w.Header().Set("Allow", http.MethodPost)
				http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
				return
			}
			request := r.Clone(r.Context())
			request.URL.Path, request.URL.RawPath = "/v1/push", ""
			routes.Admission.ServeHTTP(w, request)
		})))
	} else if routes.Hotswap != nil {
		// Protect the base path rather than allowing an unauthenticated redirect.
		mux.Handle(prefix, authorize(http.NotFoundHandler()))
	}
	if routes.Hotswap != nil {
		mux.Handle(prefix+"/", authorize(http.StripPrefix(prefix, routes.Hotswap)))
	}
}
