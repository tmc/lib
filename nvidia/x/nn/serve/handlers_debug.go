package serve

import (
	"context"
	"encoding/json"
	"net/http"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// A DebugSnapshot describes the serving backend's active generation and
// observations. The provider is responsible for matching samples and verdicts
// to the kernel generation they describe.
type DebugSnapshot struct {
	Active   *hotswap.State       `json:"active,omitempty"`
	Timeline *iket.GPUVisTimeline `json:"timeline,omitempty"`
	Limiter  *limiter.Verdict     `json:"limiter,omitempty"`
	Stallmap *stallmap.Map        `json:"stallmap,omitempty"`
}

// DebugHandlers selects the optional serving debug routes. Applications that
// expose these routes outside a trusted listener should authenticate them
// with their HTTP middleware.
type DebugHandlers struct {
	// GPUVis reads a fresh snapshot from the serving backend for each GET.
	GPUVis func(context.Context) (*DebugSnapshot, error)

	// HotSwap serves the admission-gated httpapi handler. The server
	// forwards POST /debug/hotswap to /v1/push.
	HotSwap *httpapi.Handler
}

// SetDebugHandlers configures debug routes before Handler builds the mux.
func (s *Server) SetDebugHandlers(h DebugHandlers) { s.debug = h }

func (h DebugHandlers) mount(mux *http.ServeMux) {
	if h.GPUVis != nil {
		mux.HandleFunc("GET /debug/gpuvis", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Cache-Control", "no-store")
			snapshot, err := h.GPUVis(r.Context())
			if err != nil || snapshot == nil {
				http.Error(w, "gpuvis snapshot unavailable", http.StatusServiceUnavailable)
				return
			}
			body, err := json.Marshal(snapshot)
			if err != nil {
				http.Error(w, "cannot encode gpuvis snapshot", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.Write(body)
		})
	}
	if h.HotSwap != nil && h.HotSwap.HasAdmissionGate() {
		mux.HandleFunc("POST /debug/hotswap", func(w http.ResponseWriter, r *http.Request) {
			request := r.Clone(r.Context())
			request.URL.Path, request.URL.RawPath = "/v1/push", ""
			h.HotSwap.ServeHTTP(w, request)
		})
	}
}
