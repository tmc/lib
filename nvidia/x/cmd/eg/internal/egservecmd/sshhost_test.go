package egservecmd

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os/exec"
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

func TestRemoteSSHArgsRejectsBadArchAndQuotesMetacharacters(t *testing.T) {
	for _, badArch := range []string{"", "sm_121a; id", "$(id)", "`id`", "-arch", "sm_121a\nid"} {
		if _, err := buildRemoteSSHNVCCArgs("gpu-host", "/usr/local/cuda/bin/nvcc", "/usr/local/cuda/bin/nvdisasm", badArch); err == nil {
			t.Errorf("buildRemoteSSHNVCCArgs accepted bad arch %q", badArch)
		}
		if _, err := buildRemoteSSHGPUBenchmarkArgs("gpu-host", "/usr/local/cuda/bin/nvcc", badArch); err == nil {
			t.Errorf("buildRemoteSSHGPUBenchmarkArgs accepted bad arch %q", badArch)
		}
	}

	// Tool paths containing shell metacharacters must be passed as single-quoted
	// positional arguments to bash -c, never interpolated into the script body.
	evilNVCC := "/opt/weird $(echo PWNED) `echo PWNED`; echo PWNED 'q'/nvcc"
	evilDisasm := "/opt/weird; echo PWNED2/nvdisasm"

	nvccArgs, err := buildRemoteSSHNVCCArgs("gpu-host", evilNVCC, evilDisasm, "sm_121a")
	if err != nil {
		t.Fatalf("buildRemoteSSHNVCCArgs: %v", err)
	}
	if strings.Contains(nvccArgs[4], "PWNED") {
		t.Fatalf("nvcc path was interpolated into remote script body")
	}
	// Simulate ssh joining remote args with spaces and passing to sh -c.
	// Replace the script body with a probe that prints $1, $2, $3 verbatim.
	probe := strings.Join([]string{
		"bash", "-c", quoteForSSH(`printf '%s\n%s\n%s\n' "$1" "$2" "$3"`),
		nvccArgs[5], nvccArgs[6], nvccArgs[7], nvccArgs[8],
	}, " ")
	out, err := exec.Command("sh", "-c", probe).CombinedOutput()
	if err != nil {
		t.Fatalf("simulated remote sh failed: %v\n%s", err, out)
	}
	want := evilNVCC + "\n" + evilDisasm + "\nsm_121a\n"
	if string(out) != want {
		t.Errorf("remote positional args = %q, want %q", string(out), want)
	}

	gpuArgs, err := buildRemoteSSHGPUBenchmarkArgs("gpu-host", evilNVCC, "sm_121a")
	if err != nil {
		t.Fatalf("buildRemoteSSHGPUBenchmarkArgs: %v", err)
	}
	if strings.Contains(gpuArgs[4], "PWNED") {
		t.Fatalf("nvcc path was interpolated into remote gpu benchmark script body")
	}
	gpuProbe := strings.Join([]string{
		"bash", "-c", quoteForSSH(`printf '%s\n%s\n' "$1" "$2"`),
		gpuArgs[5], gpuArgs[6], gpuArgs[7],
	}, " ")
	gpuOut, err := exec.Command("sh", "-c", gpuProbe).CombinedOutput()
	if err != nil {
		t.Fatalf("simulated remote gpu sh failed: %v\n%s", err, gpuOut)
	}
	wantGPU := evilNVCC + "\nsm_121a\n"
	if string(gpuOut) != wantGPU {
		t.Errorf("remote gpu positional args = %q, want %q", string(gpuOut), wantGPU)
	}
}
