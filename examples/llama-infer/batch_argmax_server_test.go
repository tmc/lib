//go:build !tpu

package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

func TestBatchArgmaxControlRoute(t *testing.T) {
	c := &batchArgmaxControl{token: "trusted",
		stages: [2]hotswap.State{{Name: "fallback"}, {Name: "promoted"}}}
	server := NewTelemetryServer(nil, Config{batchArgmaxControl: c})
	stock := NewTelemetryServer(nil, Config{})
	defer func() {
		if err := stock.Close(); err != nil {
			t.Error(err)
		}
	}()
	_, stockStage := stock.mux.Handler(httptest.NewRequest(http.MethodGet, "/debug/batch-argmax", nil))
	_, boundLegacy := server.mux.Handler(httptest.NewRequest(http.MethodPost, "/v1/candidate/control", nil))
	_, stockLegacy := stock.mux.Handler(httptest.NewRequest(http.MethodPost, "/v1/candidate/control", nil))
	if stockStage == "/debug/batch-argmax" || boundLegacy == "/v1/candidate/control" || stockLegacy != "/v1/candidate/control" {
		t.Fatal("deployment route overlapped stock module mutation")
	}

	call := func(method, token string, wantStatus int, wantName string) {
		t.Helper()
		w := httptest.NewRecorder()
		r := httptest.NewRequest(method, "/debug/batch-argmax", nil)
		r.Header.Set("X-Llama-Admin-Token", token)
		server.ServeHTTP(w, r)
		if w.Code != wantStatus {
			t.Fatalf("%s: status %d, want %d", method, w.Code, wantStatus)
		}
		if wantName != "" {
			var info struct{ Stage hotswap.State }
			if err := json.Unmarshal(w.Body.Bytes(), &info); err != nil || info.Stage.Name != wantName {
				t.Fatalf("%s: %s, %v", method, w.Body.String(), err)
			}
		}
	}
	call(http.MethodPut, "wrong", http.StatusForbidden, "")
	call(http.MethodGet, "trusted", http.StatusOK, "fallback")
	call(http.MethodPost, "trusted", http.StatusMethodNotAllowed, "")
	call(http.MethodPut, "trusted", http.StatusOK, "promoted")
	call(http.MethodDelete, "trusted", http.StatusOK, "fallback")
	if err := server.Close(); err != nil {
		t.Fatal(err)
	}
}

type batchArgmaxCloseBackend struct {
	servingBackend
	err error
}

func (b *batchArgmaxCloseBackend) close() error { return b.err }

func TestBatchArgmaxServerCloseRetainsOwner(t *testing.T) {
	drainErr := errors.New("batch scratch drain failed")
	serviceErr := errors.New("stage owner still live")
	service := &batchArgmaxCloseRuntime{err: serviceErr}
	control := &batchArgmaxControl{service: service}
	owner := control
	backend := &batchArgmaxCloseBackend{err: drainErr}
	server := NewTelemetryServer(nil, Config{batchArgmaxControl: control})
	server.continuousEngine = backend

	if err := server.Close(); !errors.Is(err, drainErr) || service.calls != 0 || owner != control {
		t.Fatalf("failed backend drain: error %v, service close calls %d", err, service.calls)
	}
	backend.err = nil
	if err := server.Close(); !errors.Is(err, serviceErr) || service.calls != 1 || control.released() {
		t.Fatalf("failed service drain: error %v, service close calls %d", err, service.calls)
	}
	if err := releaseBatchArgmaxControl(&owner); !errors.Is(err, serviceErr) || owner != control {
		t.Fatalf("failed owner cleanup: retained %t, error %v", owner == control, err)
	}
	service.err = nil
	if err := releaseBatchArgmaxControl(&owner); err != nil || owner != nil || !control.released() || service.calls != 3 {
		t.Fatalf("final owner cleanup: owner %v, service close calls %d, error %v", owner, service.calls, err)
	}
	if err := server.Close(); err != nil || service.calls != 3 {
		t.Fatalf("repeated shutdown: service close calls %d, error %v", service.calls, err)
	}
}
