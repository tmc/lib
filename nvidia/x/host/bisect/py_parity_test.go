package bisect_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/bisect"
)

func TestPythonHashAndPatternParity(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Fatalf("python3 not found: %v", err)
	}

	type siteCase struct {
		layer   int
		op      string
		variant string
	}
	sites := []siteCase{
		{0, "rmsnorm", "fast_fp8"},
		{1, "qkv", "fast_fp8"},
		{5, "qkv", "fast_fp8"},
		{17, "attn", "fast_fp8"},
		{23, "mlp", "fast_fp8"},
		{31, "mlp", "ref_bf16"},
		{-1, "embed", "pdl"},
		{1024, "moe_gate", "nvfp4"},
	}
	patterns := []string{
		"y",
		"n",
		"!y",
		"!!y",
		"vy",
		"vn",
		"qn",
		"v+0",
		"v+1",
		"v-0",
		"v-1",
		"v+01-101",
		"!+01",
		"vx0",
		"vxf",
		"vxdeadbeef",
	}

	rawCases := make([][]any, len(sites))
	for i, s := range sites {
		rawCases[i] = []any{"nn.layer", s.layer, s.op, s.variant}
	}
	payload, err := json.Marshal(map[string]any{
		"cases":    rawCases,
		"patterns": patterns,
	})
	if err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command(python, filepath.Join("py", "test_bisect_matcher.py"), "--dump-hashes")
	cmd.Stdin = bytes.NewReader(payload)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("python --dump-hashes failed: %v\n%s", err, out)
	}

	var resp struct {
		Rows []struct {
			HashHex string `json:"hash_hex"`
			Marker  string `json:"marker"`
			Matches map[string]struct {
				Enable     bool `json:"enable"`
				Print      bool `json:"print"`
				MarkerOnly bool `json:"marker_only"`
			} `json:"matches"`
		} `json:"rows"`
	}
	if err := json.Unmarshal(out, &resp); err != nil {
		t.Fatalf("unmarshal python output: %v\n%s", err, out)
	}
	if len(resp.Rows) != len(sites) {
		t.Fatalf("python returned %d rows, want %d", len(resp.Rows), len(sites))
	}

	matchers := make(map[string]*bisect.Matcher, len(patterns))
	for _, pat := range patterns {
		m, err := bisect.New(pat)
		if err != nil {
			t.Fatalf("bisect.New(%q): %v", pat, err)
		}
		matchers[pat] = m
	}

	compared := 0
	for i, s := range sites {
		h := bisect.Hash("nn.layer", s.layer, s.op, s.variant)
		wantHex := fmt.Sprintf("%016x", h)
		row := resp.Rows[i]
		if row.HashHex != wantHex {
			t.Errorf("site %+v: python hash=%s, go hash=%s", s, row.HashHex, wantHex)
		}
		if wantMarker := bisect.Marker(h); row.Marker != wantMarker {
			t.Errorf("site %+v: python marker=%q, go marker=%q", s, row.Marker, wantMarker)
		}
		for _, pat := range patterns {
			m := matchers[pat]
			pm := row.Matches[pat]
			if pm.Enable != m.ShouldEnable(h) {
				t.Errorf("site %+v pat %q: python enable=%v, go=%v", s, pat, pm.Enable, m.ShouldEnable(h))
			}
			if pm.Print != m.ShouldPrint(h) {
				t.Errorf("site %+v pat %q: python print=%v, go=%v", s, pat, pm.Print, m.ShouldPrint(h))
			}
			if pm.MarkerOnly != m.MarkerOnly() {
				t.Errorf("site %+v pat %q: python marker_only=%v, go=%v", s, pat, pm.MarkerOnly, m.MarkerOnly())
			}
			compared++
		}
	}
	if compared < len(sites)*len(patterns) {
		t.Fatalf("compared %d pairs, want %d", compared, len(sites)*len(patterns))
	}
}

func TestCmdBisectEndToEndControlFile(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Fatalf("python3 not found: %v", err)
	}
	scriptPath, err := filepath.Abs(filepath.Join("py", "test_bisect_matcher.py"))
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name        string
		planted     string
		wantSubstrs []string
		banSubstrs  []string
	}{
		{
			name:        "single_site",
			planted:     "17:attn:fast_fp8",
			wantSubstrs: []string{"nn.layer layer=17 op=attn variant=fast_fp8"},
			banSubstrs:  []string{"layer=16 op=attn", "layer=18 op=attn"},
		},
		{
			name:    "two_site_interaction",
			planted: "5:qkv:fast_fp8,23:mlp:fast_fp8",
			wantSubstrs: []string{
				"nn.layer layer=5 op=qkv variant=fast_fp8",
				"nn.layer layer=23 op=mlp variant=fast_fp8",
			},
			banSubstrs: []string{"layer=17 op=attn"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			ctrlFile := filepath.Join(dir, "nn_bisect.pat")
			if err := os.WriteFile(ctrlFile, []byte("y\n"), 0600); err != nil {
				t.Fatalf("initialize control file: %v", err)
			}
			readyFile := filepath.Join(dir, "server.addr")

			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			defer cancel()

			srv := exec.CommandContext(
				ctx,
				python,
				scriptPath,
				"--serve-control-file", ctrlFile,
				"--ready-file", readyFile,
				"--planted", tc.planted,
			)
			var srvStderr syncBuffer
			srv.Stderr = &srvStderr
			if err := srv.Start(); err != nil {
				t.Fatalf("start mock server: %v", err)
			}
			t.Cleanup(func() {
				_ = srv.Process.Kill()
				_ = srv.Wait()
			})

			var addr string
			deadline := time.Now().Add(10 * time.Second)
			for time.Now().Before(deadline) {
				if data, err := os.ReadFile(readyFile); err == nil {
					addr = strings.TrimSpace(string(data))
					if addr != "" {
						break
					}
				}
				time.Sleep(20 * time.Millisecond)
			}
			if addr == "" {
				t.Fatalf("mock server did not become ready; stderr=%s", srvStderr.String())
			}

			bisectCmd := exec.CommandContext(
				ctx,
				"go", "tool", "-C", "../../cmd", "bisect",
				"-count=1", "-maxset=2",
				"NN_BISECT=PATTERN",
				python, scriptPath, "--probe-control-file",
			)
			bisectCmd.Env = append(os.Environ(),
				"GOWORK=off",
				"NN_BISECT_FILE="+ctrlFile,
				"NN_BISECT_SERVER="+addr,
			)
			out, err := bisectCmd.CombinedOutput()
			if err != nil {
				t.Fatalf("cmd/bisect failed: %v\noutput:\n%s\nserver stderr:\n%s", err, out, srvStderr.String())
			}
			output := string(out)
			for _, want := range tc.wantSubstrs {
				if !strings.Contains(output, want) {
					t.Errorf("cmd/bisect output missing %q:\n%s", want, output)
				}
			}
			for _, ban := range tc.banSubstrs {
				if strings.Contains(output, ban) {
					t.Errorf("cmd/bisect output unexpectedly blamed adjacent site %q:\n%s", ban, output)
				}
			}

			// Verify single long-lived server handled all bisect trials with zero restarts.
			status := queryMockServer(t, addr, "QUIT")
			if status.PID != srv.Process.Pid {
				t.Errorf("server PID changed: got %d, want %d", status.PID, srv.Process.Pid)
			}
			if status.Requests < 5 {
				t.Errorf("server handled only %d requests, expected multiple bisect trials", status.Requests)
			}
			_ = srv.Wait()
		})
	}
}

type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

type mockServerStatus struct {
	PID      int `json:"pid"`
	Requests int `json:"requests"`
}

func queryMockServer(t *testing.T, addr, cmd string) mockServerStatus {
	t.Helper()
	conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
	if err != nil {
		t.Fatalf("dial mock server %s: %v", addr, err)
	}
	defer conn.Close()
	if _, err := fmt.Fprintf(conn, "%s\n", cmd); err != nil {
		t.Fatalf("send %s: %v", cmd, err)
	}
	line, err := bufio.NewReader(conn).ReadString('\n')
	if err != nil {
		t.Fatalf("read response to %s: %v", cmd, err)
	}
	var st mockServerStatus
	if err := json.Unmarshal([]byte(line), &st); err != nil {
		t.Fatalf("unmarshal %q: %v", line, err)
	}
	return st
}
