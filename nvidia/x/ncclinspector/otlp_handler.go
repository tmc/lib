package ncclinspector

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"sync/atomic"
)

// DefaultOTLPMaxBytes is the request body limit of an [OTLPHandler] whose
// MaxBytes is zero. The Inspector reserves 512 bytes per point; a verbose
// export of one full 1024-entry ring is about 1.5 MiB.
const DefaultOTLPMaxBytes = 32 << 20

// An OTLPHandler receives NCCL Inspector OTLP/HTTP metrics exports
// (NCCL_INSPECTOR_OTEL_EXPORT=1) at POST /v1/metrics and passes the decoded
// points to Deliver.
//
// It answers as an OTLP/HTTP JSON receiver: 200 with an empty
// ExportMetricsServiceResponse on success, otherwise a google.rpc.Status
// body with 400 for a malformed payload, 404 for another path, 405 for
// another method, 413 for a body over MaxBytes, 415 for a content type or
// encoding other than the Inspector's uncompressed application/json, and
// 503 when Deliver fails. The Inspector does not retry; it logs the
// failure and drops the points.
//
// The zero value rejects every request; set Deliver before serving.
type OTLPHandler struct {
	// Deliver receives the points of one request, in wire order. It must
	// not retain points' Resource slices for modification. A non-nil error
	// rejects the request with 503.
	Deliver func(ctx context.Context, points []OTLPPoint) error

	// MaxBytes limits the request body. Zero means DefaultOTLPMaxBytes.
	MaxBytes int64

	rejected atomic.Uint64
}

// Rejected returns the number of requests h has answered with a status
// other than 200.
func (h *OTLPHandler) Rejected() uint64 { return h.rejected.Load() }

// ServeHTTP implements [http.Handler].
func (h *OTLPHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/v1/metrics" {
		h.fail(w, http.StatusNotFound, 5, "not found") // NOT_FOUND
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		h.fail(w, http.StatusMethodNotAllowed, 12, "method not allowed") // UNIMPLEMENTED
		return
	}
	if ct, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || ct != "application/json" {
		h.fail(w, http.StatusUnsupportedMediaType, 3, "unsupported content type: want application/json")
		return
	}
	if enc := r.Header.Get("Content-Encoding"); enc != "" && enc != "identity" {
		h.fail(w, http.StatusUnsupportedMediaType, 3, "unsupported content encoding "+enc)
		return
	}
	if h.Deliver == nil {
		h.fail(w, http.StatusServiceUnavailable, 14, "no sink") // UNAVAILABLE
		return
	}
	max := h.MaxBytes
	if max <= 0 {
		max = DefaultOTLPMaxBytes
	}
	if r.ContentLength > max {
		h.fail(w, http.StatusRequestEntityTooLarge, 8, "request body too large") // RESOURCE_EXHAUSTED
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, max))
	if err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			h.fail(w, http.StatusRequestEntityTooLarge, 8, "request body too large")
			return
		}
		h.fail(w, http.StatusBadRequest, 3, fmt.Sprintf("read body: %v", err))
		return
	}
	points, err := DecodeOTLPMetrics(body)
	if err != nil {
		h.fail(w, http.StatusBadRequest, 3, err.Error()) // INVALID_ARGUMENT
		return
	}
	if err := h.Deliver(r.Context(), points); err != nil {
		h.fail(w, http.StatusServiceUnavailable, 14, fmt.Sprintf("deliver: %v", err))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	io.WriteString(w, "{}")
}

// fail writes a google.rpc.Status response and counts the rejection.
func (h *OTLPHandler) fail(w http.ResponseWriter, status, code int, msg string) {
	h.rejected.Add(1)
	b, _ := json.Marshal(struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	}{code, msg})
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	w.Write(b)
}
