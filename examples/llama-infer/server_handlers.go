//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"net/http"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func (s *TelemetryServer) startSettingsSource() {
	if s.settings == nil || s.settings.Snapshot().Server.SettingsFile == "" {
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.settingsCancel = cancel
	s.settingsDone = make(chan struct{})
	go func() {
		defer close(s.settingsDone)
		s.settings.Run(ctx, servesettings.FileSource{Path: s.settings.Snapshot().Server.SettingsFile, Interval: time.Second})
	}()
}

func (s *TelemetryServer) handleSettings(w http.ResponseWriter, r *http.Request) {
	if s.settings == nil {
		http.Error(w, "settings unavailable", http.StatusForbidden)
		return
	}
	s.settings.ServeHTTP(w, r)
}

// requestMaxTokens pins request defaults at admission; later updates affect
// only requests admitted after this one.
func (s *TelemetryServer) requestMaxTokens(requested int) int {
	if requested > 0 {
		return requested
	}
	if s.settings != nil {
		return s.settings.Snapshot().Admission.DefaultMaxTokens
	}
	return 64
}

// handleTraceMetrics serves the request tracing counts, with the
// phase-only tracer's under "phases".
func (s *TelemetryServer) handleTraceMetrics(w http.ResponseWriter, r *http.Request) {
	var m struct {
		requestTraceMetrics
		Phases *phaseTraceMetrics `json:"phases"`
	}
	if s.tracer != nil {
		m.requestTraceMetrics = s.tracer.metrics()
	}
	m.Phases = s.phases.metrics()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(m)
}
