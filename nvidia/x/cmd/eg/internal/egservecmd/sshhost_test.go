package egservecmd

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestValidSSHHost(t *testing.T) {
	tests := []struct {
		name string
		host string
		want bool
	}{
		{"bare", "gpu-host", true},
		{"user", "user@gpu-host", true},
		{"fqdn", "gpu-01.example.com", true},
		{"ipv4", "10.0.0.5", true},
		{"empty", "", false},
		{"option", "-V", false},
		{"option with value", "-oProxyCommand=id", false},
		{"space", "gpu-host id", false},
		{"semicolon", "gpu-host;id", false},
		{"slash", "gpu-host/x", false},
		{"two at", "a@b@c", false},
		{"leading at", "@host", false},
		{"trailing at", "host@", false},
		{"too long", strings.Repeat("a", 300), false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := validSSHHost(tt.host); got != tt.want {
				t.Errorf("validSSHHost(%q) = %v, want %v", tt.host, got, tt.want)
			}
		})
	}
}

func TestNewEGServerRejectsInvalidSSHHost(t *testing.T) {
	_, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
		SSHHost:   "-V",
	})
	if err == nil {
		t.Fatal("NewEGServer accepted ssh host -V")
	}
}

func TestRemoteSSHRejectsInvalidHost(t *testing.T) {
	ctx := context.Background()
	if _, _, _, _, err := runRemoteSSHNVCCPipeline(ctx, "", "sm_121a", LiveNVCCConfig{SSHHost: "-V"}); err == nil || !strings.Contains(err.Error(), "invalid ssh host") {
		t.Errorf("runRemoteSSHNVCCPipeline: err = %v, want invalid ssh host", err)
	}
	if _, _, err := runRemoteSSHGPUBenchmark(ctx, "", "sm_121a", LiveGPUConfig{SSHHost: "-V"}, 1, 1); err == nil || !strings.Contains(err.Error(), "invalid ssh host") {
		t.Errorf("runRemoteSSHGPUBenchmark: err = %v, want invalid ssh host", err)
	}
}

func TestCompileHandlersRejectGET(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	for _, path := range []string{"/v1/kernels/compile", "/v1/kernels/benchmark"} {
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusMethodNotAllowed {
			t.Errorf("GET %s: status %d, want %d", path, rec.Code, http.StatusMethodNotAllowed)
		}
	}
}

func TestDefaultAddrIsLoopback(t *testing.T) {
	if got, want := (ServerConfig{}).withDefaults().Addr, "127.0.0.1:8080"; got != want {
		t.Errorf("default Addr = %q, want %q", got, want)
	}
}
