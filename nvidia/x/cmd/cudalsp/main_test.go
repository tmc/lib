package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsevidence"
)

const (
	cleanGo = `package host

func helper() int { return 42 }
`
	brokenGo = `package host
func (
`
	cleanCUDA = `__global__ void saxpy(const float* x, float* y, float a) {
    int i = threadIdx.x;
    y[i] = a * x[i] + y[i];
}
`
	brokenCUDA = `__global__ void broken(float* x) {
    int i = threadIdx.x;
`
	cleanPTX = `.version 8.5
.target sm_90
.address_size 64

.visible .entry saxpy(
	.param .u64 saxpy_param_0,
	.param .u64 saxpy_param_1
)
{
	.reg .b64 %rd<3>;
	.reg .f32 %f<4>;
	ld.param.u64 %rd1, [saxpy_param_0];
	ld.param.u64 %rd2, [saxpy_param_1];
	ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd1];
	st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
	ret;
}
`
	brokenPTX = `.version 8.5
.entry broken( { }
`
	cleanTileIR = `cuda_tile.module @kernels {
  cuda_tile.entry @noop() {
    cuda_tile.return
  }
}
`
	brokenTileIR = `cuda_tile.module @kernels {
  cuda_tile.entry @saxpy(%arg0: !cuda_tile.ptr<f32>, %arg1: !cuda_tile.ptr<f32>) {
    %tok = cuda_tile.make_token : !cuda_tile.token
    %val, %tok2 = cuda_tile.load_ptr_tko %arg0, %tok : (!cuda_tile.ptr<f32>, !cuda_tile.token) -> (!cuda_tile.tile<16xf32>, !cuda_tile.token) loc("saxpy.cu":3:0)
    cuda_tile.return
  }
}
`
	cleanSASS = `.text.noop:
	/*0000*/ EXIT ;
`
	hintSASS = `.text.saxpy:
	//## File "saxpy.cu", line 3
	/*0000*/ S2R R0, SR_TID.X ;
	/*0010*/ ISETP.LT.AND P0, PT, R0, 0x10, PT ;
	/*0020*/ @!P0 BAR.SYNC 0x0 ;
	/*0030*/ BAR.SYNC 0x0 ;
	/*0040*/ EXIT ;
`
	brokenSASS = `.text.saxpy:
	//## File "saxpy.cu", line 3
	/*0000*/ S2R R0, SR_TID.X ;
	/*0010*/ IMAD.SHL.U32 R1, R0, 0x4, RZ ;
	/*0020*/ STS [R1+0x10000], R0 ;
	/*0030*/ EXIT ;
`
)

func writeTestFile(t *testing.T, dir, rel, content string) string {
	t.Helper()
	full := filepath.Join(dir, rel)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("MkdirAll(%q): %v", full, err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		t.Fatalf("WriteFile(%q): %v", full, err)
	}
	return full
}

func makeAdviseProfile(t *testing.T, entry, artifactDigest, file string, line int, pc uint64) []byte {
	t.Helper()
	share := 37.5
	ev, err := obsevidence.NewEvidence(obsevidence.EvidenceRecord{
		Class:  obsevidence.Derived,
		Number: &share,
		Unit:   "percent",
		Basis:  "device_time_nanos / total_device_time_nanos",
		Source: obsevidence.EvidenceSource{
			Identity: obsevidence.EvidenceIdentity{
				ArtifactDigest: artifactDigest,
				Entry:          entry,
				Target:         "sm_90",
				CompilerKey:    strings.Repeat("a", 64),
				WorkloadKey:    strings.Repeat("b", 64),
			},
			Producer: "cudaprof-cli-test",
			Locator:  "capture#1",
		},
	})
	if err != nil {
		t.Fatalf("NewEvidence: %v", err)
	}
	rep := advise.Report{
		Items: []advise.Item{{
			Rule:                     "memory.uncoalesced",
			ClassifiedShare:          &ev,
			Severity:                 advise.SeverityCost,
			Category:                 advise.CategoryMemory,
			EvidenceLevel:            advise.EvidenceObserved,
			Location:                 advise.Location{Kernel: entry, File: file, Line: line, PC: pc},
			Finding:                  "uncoalesced global memory transactions",
			ActionableRecommendation: "align global loads to 16 bytes",
		}},
	}
	b, err := json.MarshalIndent(&rep, "", "  ")
	if err != nil {
		t.Fatalf("Marshal advise.Report: %v", err)
	}
	return append(b, '\n')
}

func sha256Of(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

type lspTestClient struct {
	t             *testing.T
	conn          *cudalsp.Conn
	nextID        int
	mu            sync.Mutex
	notifications []*cudalsp.RPCMessage
	notifCh       chan *cudalsp.RPCMessage
	responses     chan *cudalsp.RPCMessage
	readErr       chan error
}

func newLSPTestClient(t *testing.T, r io.Reader, w io.Writer) *lspTestClient {
	t.Helper()
	c := &lspTestClient{
		t:         t,
		conn:      cudalsp.NewConn(r, w),
		nextID:    1,
		notifCh:   make(chan *cudalsp.RPCMessage, 64),
		responses: make(chan *cudalsp.RPCMessage, 64),
		readErr:   make(chan error, 1),
	}
	go func() {
		for {
			msg, err := c.conn.ReadMessage()
			if err != nil {
				c.readErr <- err
				return
			}
			if msg.IsNotification() {
				c.mu.Lock()
				c.notifications = append(c.notifications, msg)
				c.mu.Unlock()
				select {
				case c.notifCh <- msg:
				default:
				}
				continue
			}
			c.responses <- msg
		}
	}()
	return c
}

func (c *lspTestClient) notify(method string, params any) {
	c.t.Helper()
	if err := c.conn.SendNotification(method, params); err != nil {
		c.t.Fatalf("notify %s: %v", method, err)
	}
}

func (c *lspTestClient) call(method string, params any, out any) *cudalsp.RPCError {
	c.t.Helper()
	id := c.nextID
	c.nextID++
	rawID, _ := json.Marshal(id)
	var rawParams json.RawMessage
	if params != nil {
		var err error
		rawParams, err = json.Marshal(params)
		if err != nil {
			c.t.Fatalf("marshal params for %s: %v", method, err)
		}
	}
	if err := c.conn.WriteMessage(&cudalsp.RPCMessage{
		JSONRPC: "2.0",
		ID:      rawID,
		Method:  method,
		Params:  rawParams,
	}); err != nil {
		c.t.Fatalf("write request %s: %v", method, err)
	}
	select {
	case msg := <-c.responses:
		if string(msg.ID) != string(rawID) {
			c.t.Fatalf("response id mismatch: got %s want %s", msg.ID, rawID)
		}
		if msg.Error != nil {
			return msg.Error
		}
		if out != nil && len(msg.Result) > 0 && string(msg.Result) != "null" {
			if err := json.Unmarshal(msg.Result, out); err != nil {
				c.t.Fatalf("unmarshal %s result: %v (raw=%s)", method, err, msg.Result)
			}
		}
		return nil
	case err := <-c.readErr:
		c.t.Fatalf("read response for %s: %v", method, err)
		return nil
	case <-time.After(5 * time.Second):
		c.t.Fatalf("timeout waiting for response to %s", method)
		return nil
	}
}

func (c *lspTestClient) waitNotification(method, wantURI string) cudalsp.PublishDiagnosticsParams {
	c.t.Helper()
	deadline := time.After(5 * time.Second)
	for {
		select {
		case msg := <-c.notifCh:
			if msg.Method != method {
				continue
			}
			var p cudalsp.PublishDiagnosticsParams
			if err := json.Unmarshal(msg.Params, &p); err != nil {
				continue
			}
			if wantURI == "" || p.URI == wantURI {
				return p
			}
		case err := <-c.readErr:
			c.t.Fatalf("read notification %s: %v", method, err)
			return cudalsp.PublishDiagnosticsParams{}
		case <-deadline:
			c.t.Fatalf("timeout waiting for %s (%s)", method, wantURI)
			return cudalsp.PublishDiagnosticsParams{}
		}
	}
}

type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestServeTCPAndUnix(t *testing.T) {
	wsDir := t.TempDir()
	cuFile := writeTestFile(t, wsDir, "saxpy.cu", cleanCUDA)
	writeTestFile(t, wsDir, "host.go", cleanGo)
	writeTestFile(t, wsDir, "saxpy.ptx", cleanPTX)

	cuDigest := sha256Of([]byte(cleanCUDA))
	profPath := writeTestFile(t, t.TempDir(), "advise.json", string(makeAdviseProfile(t, "saxpy", cuDigest, "saxpy.cu", 3, 0)))

	// Use a short directory under /tmp for macOS sun_path 104-byte limit.
	sockDir, err := os.MkdirTemp("/tmp", "cudalsp-cli-*")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
	sockPath := filepath.Join(sockDir, "lsp.sock")

	tests := []struct {
		name      string
		listenArg string
		dialNet   string
	}{
		{name: "loopback-tcp", listenArg: "tcp:127.0.0.1:0", dialNet: "tcp"},
		{name: "unix-socket", listenArg: "unix:" + sockPath, dialNet: "unix"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			bundleDir := t.TempDir()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			addrCh := make(chan net.Addr, 1)
			doneCh := make(chan int, 1)
			var stderr lockedBuffer

			go func() {
				code := runServe(ctx, []string{
					"--listen", tc.listenArg,
					"--root", wsDir,
					"--profile", profPath,
					"--bundle-dir", bundleDir,
				}, strings.NewReader(""), io.Discard, &stderr, serveHooks{
					onListen: func(a net.Addr) { addrCh <- a },
				})
				doneCh <- code
			}()

			var bound net.Addr
			select {
			case bound = <-addrCh:
			case code := <-doneCh:
				t.Fatalf("serve exited early with code %d: %s", code, stderr.String())
			case <-time.After(30 * time.Second):
				t.Fatalf("timeout waiting for serve listener: %s", stderr.String())
			}

			nc, err := net.Dial(tc.dialNet, bound.String())
			if err != nil {
				t.Fatalf("Dial(%s, %s): %v", tc.dialNet, bound.String(), err)
			}
			defer nc.Close()

			cli := newLSPTestClient(t, nc, nc)

			// 1. initialize + initialized
			var initRes cudalsp.InitializeResult
			if rpcErr := cli.call("initialize", cudalsp.InitializeParams{RootURI: cudalsp.URIForPath(wsDir)}, &initRes); rpcErr != nil {
				t.Fatalf("initialize: %v", rpcErr)
			}
			if initRes.ServerInfo == nil || initRes.ServerInfo.Name != "cudalsp" || !initRes.Capabilities.HoverProvider {
				t.Fatalf("unexpected initialize result: %+v", initRes)
			}
			cli.notify("initialized", map[string]any{})

			// 2. didOpen + publishDiagnostics (broken PTX + clean PTX for hover)
			openedPTXURI := cudalsp.URIForPath(filepath.Join(wsDir, "live.ptx"))
			cli.notify("textDocument/didOpen", cudalsp.DidOpenTextDocumentParams{
				TextDocument: cudalsp.TextDocumentItem{
					URI:        openedPTXURI,
					LanguageID: "ptx",
					Version:    1,
					Text:       cleanPTX,
				},
			})
			pub := cli.waitNotification("textDocument/publishDiagnostics", openedPTXURI)
			if pub.URI != openedPTXURI {
				t.Fatalf("unexpected publishDiagnostics URI: %q", pub.URI)
			}

			// Verify preloaded CUDA file got validated cudaprof/advise diagnostics.
			var cuDiag cudalsp.FullDocumentDiagnosticReport
			if rpcErr := cli.call("textDocument/diagnostic", cudalsp.DocumentDiagnosticParams{
				TextDocument: cudalsp.TextDocumentIdentifier{URI: cudalsp.URIForPath(cuFile)},
			}, &cuDiag); rpcErr != nil {
				t.Fatalf("textDocument/diagnostic: %v", rpcErr)
			}
			var foundProfileDiag bool
			for _, d := range cuDiag.Items {
				if d.Source == "cudalsp/cudaprof" {
					foundProfileDiag = true
				}
			}
			if !foundProfileDiag {
				t.Errorf("expected cudaprof diagnostic on preloaded CUDA file, got %+v", cuDiag.Items)
			}

			// 3. textDocument/hover on ld.global.v4.f32 in opened PTX
			var hov cudalsp.Hover
			if rpcErr := cli.call("textDocument/hover", cudalsp.TextDocumentPositionParams{
				TextDocument: cudalsp.TextDocumentIdentifier{URI: openedPTXURI},
				Position:     cudalsp.Position{Line: 13, Character: 4},
			}, &hov); rpcErr != nil {
				t.Fatalf("textDocument/hover: %v", rpcErr)
			}
			if !strings.Contains(strings.ToLower(hov.Contents.Value), "ld") {
				t.Errorf("expected PTX hover for ld instruction, got %+v", hov)
			}

			// 4. cudalsp/exportBundle writes a deterministic txtar archive into --bundle-dir
			var expRes cudalsp.ExportBundleResult
			if rpcErr := cli.call("cudalsp/exportBundle", cudalsp.ExportBundleParams{
				RunID: "serve-" + tc.name,
				Scope: "saxpy",
			}, &expRes); rpcErr != nil {
				t.Fatalf("cudalsp/exportBundle: %v", rpcErr)
			}
			wantPath := filepath.Join(bundleDir, "serve-"+tc.name+".txtar")
			if expRes.Path != wantPath {
				t.Fatalf("exportBundle path = %q, want %q", expRes.Path, wantPath)
			}
			rawBundle, err := os.ReadFile(expRes.Path)
			if err != nil {
				t.Fatalf("read exported bundle %q: %v", expRes.Path, err)
			}
			if gotDigest := sha256Of(rawBundle); gotDigest != expRes.SHA256 {
				t.Errorf("bundle digest mismatch: file=%s result=%s", gotDigest, expRes.SHA256)
			}
			parsed := txtar.Parse(rawBundle)
			verifyBundleArchive(t, parsed, []string{
				"diagnostics/lsp_diagnostics.json",
				"host.go",
				"live.ptx",
				"manifest.json",
				"profile/cudaprof_advise.json",
				"saxpy.cu",
				"saxpy.ptx",
			})

			// Reject path traversal outside --bundle-dir.
			if rpcErr := cli.call("cudalsp/exportBundle", cudalsp.ExportBundleParams{
				OutPath: "../escape.txtar",
			}, nil); rpcErr == nil {
				t.Errorf("expected error for exportBundle path traversal outside --bundle-dir")
			}

			// 5. shutdown + exit
			if rpcErr := cli.call("shutdown", nil, nil); rpcErr != nil {
				t.Fatalf("shutdown: %v", rpcErr)
			}
			cli.notify("exit", nil)
			_ = nc.Close()
			cancel()

			select {
			case code := <-doneCh:
				if code != exitOK {
					t.Fatalf("serve exit code = %d, want 0 (stderr=%s)", code, stderr.String())
				}
			case <-time.After(5 * time.Second):
				t.Fatal("serve did not shut down after cancel")
			}
		})
	}
}

func TestServeStdio(t *testing.T) {
	c2sR, c2sW := io.Pipe()
	s2cR, s2cW := io.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var stderr bytes.Buffer
	done := make(chan int, 1)
	go func() {
		done <- run(ctx, []string{"serve", "--stdio"}, c2sR, s2cW, &stderr)
	}()

	cli := newLSPTestClient(t, s2cR, c2sW)
	var initRes cudalsp.InitializeResult
	if rpcErr := cli.call("initialize", cudalsp.InitializeParams{}, &initRes); rpcErr != nil {
		t.Fatalf("stdio initialize: %v", rpcErr)
	}
	if initRes.ServerInfo == nil || initRes.ServerInfo.Name != "cudalsp" {
		t.Fatalf("unexpected stdio ServerInfo: %+v", initRes.ServerInfo)
	}
	if rpcErr := cli.call("shutdown", nil, nil); rpcErr != nil {
		t.Fatalf("stdio shutdown: %v", rpcErr)
	}
	cli.notify("exit", nil)
	_ = c2sW.Close()

	select {
	case code := <-done:
		if code != exitOK {
			t.Fatalf("stdio serve code = %d, want 0 (stderr=%s)", code, stderr.String())
		}
	case <-time.After(5 * time.Second):
		t.Fatal("stdio serve did not exit after exit notification")
	}
}

func TestServeFlagValidation(t *testing.T) {
	tests := []struct {
		name string
		args []string
	}{
		{"mutually exclusive stdio and listen", []string{"serve", "--stdio", "--listen", "tcp:127.0.0.1:0"}},
		{"non-loopback tcp refused", []string{"serve", "--listen", "tcp:0.0.0.0:8714"}},
		{"missing root dir", []string{"serve", "--stdio", "--root", filepath.Join(t.TempDir(), "does-not-exist")}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(context.Background(), tc.args, strings.NewReader(""), &stdout, &stderr)
			if code != exitError {
				t.Errorf("run(%v) = %d, want %d (stderr=%s)", tc.args, code, exitError, stderr.String())
			}
		})
	}
}

func TestCheckSubcommand(t *testing.T) {
	dir := t.TempDir()
	files := map[string]string{
		"clean.go":      writeTestFile(t, dir, "clean.go", cleanGo),
		"broken.go":     writeTestFile(t, dir, "broken.go", brokenGo),
		"clean.cu":      writeTestFile(t, dir, "clean.cu", cleanCUDA),
		"broken.cu":     writeTestFile(t, dir, "broken.cu", brokenCUDA),
		"clean.ptx":     writeTestFile(t, dir, "clean.ptx", cleanPTX),
		"broken.ptx":    writeTestFile(t, dir, "broken.ptx", brokenPTX),
		"clean.tileir":  writeTestFile(t, dir, "clean.tileir", cleanTileIR),
		"broken.tileir": writeTestFile(t, dir, "broken.tileir", brokenTileIR),
		"clean.sass":    writeTestFile(t, dir, "clean.sass", cleanSASS),
		"hint.sass":     writeTestFile(t, dir, "hint.sass", hintSASS),
		"broken.sass":   writeTestFile(t, dir, "broken.sass", brokenSASS),
	}

	cuDigest := sha256Of([]byte(cleanCUDA))
	validProf := writeTestFile(t, dir, "valid.advise.json", string(makeAdviseProfile(t, "saxpy", cuDigest, "clean.cu", 3, 0)))
	invalidProf := writeTestFile(t, dir, "bad.advise.json", `{"items":[{"rule":"","severity":"Cost","category":"Memory","finding":"bad","actionable_recommendation":"none"}]}`)

	tests := []struct {
		name     string
		args     []string
		wantCode int
		wantSub  string
	}{
		{
			name:     "clean all five domains",
			args:     []string{"check", files["clean.go"], files["clean.cu"], files["clean.ptx"], files["clean.tileir"], files["clean.sass"]},
			wantCode: exitOK,
		},
		{
			name:     "clean cuda with valid profile",
			args:     []string{"check", "--profile", validProf, files["clean.cu"]},
			wantCode: exitOK,
			wantSub:  "cudalsp/cudaprof",
		},
		{
			name:     "broken go exits non-zero",
			args:     []string{"check", files["broken.go"]},
			wantCode: exitCheck,
			wantSub:  "error:",
		},
		{
			name:     "broken cuda exits non-zero",
			args:     []string{"check", files["broken.cu"]},
			wantCode: exitCheck,
			wantSub:  "error:",
		},
		{
			name:     "broken ptx exits non-zero",
			args:     []string{"check", files["broken.ptx"]},
			wantCode: exitCheck,
			wantSub:  "ptx.parse",
		},
		{
			name:     "broken tileir exits non-zero",
			args:     []string{"check", files["broken.tileir"]},
			wantCode: exitCheck,
			wantSub:  "tileir.",
		},
		{
			name:     "hint-only sass exits zero",
			args:     []string{"check", files["hint.sass"]},
			wantCode: exitOK,
			wantSub:  "sass.barrier_undecided",
		},
		{
			name:     "broken sass exits non-zero",
			args:     []string{"check", files["broken.sass"]},
			wantCode: exitCheck,
			wantSub:  "sass.shared_oob",
		},
		{
			name:     "invalid profile fails validation",
			args:     []string{"check", "--profile", invalidProf, files["clean.cu"]},
			wantCode: exitError,
		},
		{
			name:     "missing files returns usage error",
			args:     []string{"check"},
			wantCode: exitError,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(context.Background(), tc.args, strings.NewReader(""), &stdout, &stderr)
			if code != tc.wantCode {
				t.Fatalf("run(%v) = %d, want %d\nstdout:\n%s\nstderr:\n%s", tc.args, code, tc.wantCode, stdout.String(), stderr.String())
			}
			if tc.wantSub != "" && !strings.Contains(stdout.String(), tc.wantSub) {
				t.Errorf("stdout missing %q:\n%s", tc.wantSub, stdout.String())
			}
		})
	}

	// Verify --json output schema on broken PTX.
	var stdout, stderr bytes.Buffer
	code := run(context.Background(), []string{"check", "--json", files["broken.ptx"]}, strings.NewReader(""), &stdout, &stderr)
	if code != exitCheck {
		t.Fatalf("check --json code = %d, want %d (stderr=%s)", code, exitCheck, stderr.String())
	}
	var rep checkReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal check JSON: %v\nraw:\n%s", err, stdout.String())
	}
	if rep.Summary.Errors == 0 || len(rep.Diagnostics) == 0 || rep.Diagnostics[0].Code != "ptx.parse" {
		t.Errorf("unexpected check JSON report: %+v", rep)
	}
}

func TestCorrelateSubcommand(t *testing.T) {
	dir := t.TempDir()
	cuFile := writeTestFile(t, dir, "saxpy.cu", cleanCUDA)
	ptxFile := writeTestFile(t, dir, "saxpy.ptx", cleanPTX)
	cuDigest := sha256Of([]byte(cleanCUDA))
	profFile := writeTestFile(t, dir, "advise.json", string(makeAdviseProfile(t, "saxpy", cuDigest, "saxpy.cu", 3, 0)))

	// Table-driven parseTargetSpec checks.
	specTests := []struct {
		spec     string
		wantFile string
		wantLine int
		wantCol  int
		wantErr  bool
	}{
		{"saxpy.cu:3", "saxpy.cu", 3, 1, false},
		{"saxpy.cu:3:5", "saxpy.cu", 3, 5, false},
		{"/tmp/dir/saxpy.cu:12:4", "/tmp/dir/saxpy.cu", 12, 4, false},
		{"saxpy.cu", "", 0, 0, true},
		{"saxpy.cu:0", "", 0, 0, true},
		{"saxpy.cu:3:0", "", 0, 0, true},
		{":3", "", 0, 0, true},
	}
	for _, tc := range specTests {
		file, line, col, err := parseTargetSpec(tc.spec)
		if tc.wantErr {
			if err == nil {
				t.Errorf("parseTargetSpec(%q) succeeded (%q,%d,%d), want error", tc.spec, file, line, col)
			}
			continue
		}
		if err != nil || file != tc.wantFile || line != tc.wantLine || col != tc.wantCol {
			t.Errorf("parseTargetSpec(%q) = (%q,%d,%d,%v), want (%q,%d,%d,nil)", tc.spec, file, line, col, err, tc.wantFile, tc.wantLine, tc.wantCol)
		}
	}

	// CLI JSON correlate: attached profile matches cuFile digest, while unlinked
	// PTX remains explicitly unresolved (provenance invariant).
	var stdout, stderr bytes.Buffer
	code := run(context.Background(), []string{
		"correlate", "--json", "--profile", profFile, cuFile + ":3:5", ptxFile,
	}, strings.NewReader(""), &stdout, &stderr)
	if code != exitOK {
		t.Fatalf("correlate --json code = %d, want 0 (stderr=%s)", code, stderr.String())
	}
	var corr cudalsp.CorrelationResult
	if err := json.Unmarshal(stdout.Bytes(), &corr); err != nil {
		t.Fatalf("unmarshal correlate JSON: %v\n%s", err, stdout.String())
	}
	if corr.Origin.Layer != "cuda" || corr.Origin.Symbol != "saxpy" {
		t.Errorf("unexpected correlate origin: %+v", corr.Origin)
	}
	if len(corr.Profile) != 1 || corr.Profile[0].EvidenceClass != "derived" {
		t.Errorf("expected 1 derived profile correlation, got %+v", corr.Profile)
	}
	if len(corr.PTX) != 0 {
		t.Errorf("provenance violation: unlinked PTX should not correlate, got %+v", corr.PTX)
	}
	var foundPTXUnresolved bool
	for _, u := range corr.UnresolvedReasons {
		if u.Layer == "ptx" && strings.Contains(u.Reason, "provenance") {
			foundPTXUnresolved = true
		}
	}
	if !foundPTXUnresolved {
		t.Errorf("expected explicit PTX unresolved reason, got %+v", corr.UnresolvedReasons)
	}

	// CLI text correlate prints origin, linked profile, and unresolved section.
	stdout.Reset()
	stderr.Reset()
	code = run(context.Background(), []string{
		"correlate", "--profile", profFile, cuFile + ":3", ptxFile,
	}, strings.NewReader(""), &stdout, &stderr)
	if code != exitOK {
		t.Fatalf("correlate text code = %d, want 0 (stderr=%s)", code, stderr.String())
	}
	outText := stdout.String()
	for _, want := range []string{"origin: cuda", "profile:", "unresolved:", "ptx:"} {
		if !strings.Contains(outText, want) {
			t.Errorf("correlate text output missing %q:\n%s", want, outText)
		}
	}

	// Verify writeCorrelation prints provenance-linked multi-layer coordinates.
	eng := cudalsp.NewEngine(cudalsp.EngineOptions{})
	cuURI := cudalsp.URIForPath(cuFile)
	ptxURI := cudalsp.URIForPath(ptxFile)
	eng.OpenDocument(cuURI, "cuda", 1, cleanCUDA)
	eng.OpenDocument(ptxURI, "ptx", 1, cleanPTX)
	snap := eng.Snapshot()
	if _, err := eng.LinkArtifacts(cudalsp.ProvenanceLink{
		FromURI:    cuURI,
		FromDigest: snap.Document(cuURI).SHA256,
		ToURI:      ptxURI,
		ToDigest:   snap.Document(ptxURI).SHA256,
		Kind:       "cuda-to-ptx",
		Entry:      "saxpy",
		Provenance: "nvrtc:test",
	}); err != nil {
		t.Fatalf("LinkArtifacts: %v", err)
	}
	var linkedOut bytes.Buffer
	linkedRes := eng.Snapshot().Correlate(cuURI, cudalsp.Position{Line: 2, Character: 0})
	if err := writeCorrelation(&linkedOut, linkedRes, false); err != nil {
		t.Fatalf("writeCorrelation: %v", err)
	}
	if !strings.Contains(linkedOut.String(), "ptx:") || !strings.Contains(linkedOut.String(), "provenance=nvrtc:test") {
		t.Errorf("expected linked PTX coordinate in formatted output:\n%s", linkedOut.String())
	}
}

func TestBundleSubcommand(t *testing.T) {
	dir := t.TempDir()
	goFile := writeTestFile(t, dir, "host/launch.go", cleanGo)
	cuFile := writeTestFile(t, dir, "kernel/saxpy.cu", cleanCUDA)
	ptxFile := writeTestFile(t, dir, "compiled/saxpy.ptx", cleanPTX)
	sassFile := writeTestFile(t, dir, "compiled/saxpy.sass", brokenSASS)

	cuDigest := sha256Of([]byte(cleanCUDA))
	profFile := writeTestFile(t, t.TempDir(), "advise.json", string(makeAdviseProfile(t, "saxpy", cuDigest, "saxpy.cu", 3, 0)))

	out1 := filepath.Join(t.TempDir(), "out", "bundle1.txtar")
	out2 := filepath.Join(t.TempDir(), "out", "bundle2.txtar")

	args1 := []string{"bundle", "--out", out1, "--header", "# correctness snapshot", "--profile", profFile, goFile, cuFile, ptxFile, sassFile}
	args2 := []string{"bundle", "--out", out2, "--header", "# correctness snapshot", "--profile", profFile, sassFile, ptxFile, cuFile, goFile}

	var stdout1, stderr1, stdout2, stderr2 bytes.Buffer
	if code := run(context.Background(), args1, strings.NewReader(""), &stdout1, &stderr1); code != exitOK {
		t.Fatalf("bundle run 1 failed (%d): %s", code, stderr1.String())
	}
	if code := run(context.Background(), args2, strings.NewReader(""), &stdout2, &stderr2); code != exitOK {
		t.Fatalf("bundle run 2 failed (%d): %s", code, stderr2.String())
	}

	raw1, err := os.ReadFile(out1)
	if err != nil {
		t.Fatalf("ReadFile(%q): %v", out1, err)
	}
	raw2, err := os.ReadFile(out2)
	if err != nil {
		t.Fatalf("ReadFile(%q): %v", out2, err)
	}
	// Determinism regardless of input argument ordering.
	if !bytes.Equal(raw1, raw2) {
		t.Fatalf("bundle output is not deterministic across argument orders")
	}

	parsed := txtar.Parse(raw1)
	if !strings.Contains(string(parsed.Comment), "# correctness snapshot") {
		t.Errorf("bundle comment = %q, want header text", string(parsed.Comment))
	}

	verifyBundleArchive(t, parsed, []string{
		"compiled/saxpy.ptx",
		"compiled/saxpy.sass",
		"diagnostics/lsp_diagnostics.json",
		"host/launch.go",
		"kernel/saxpy.cu",
		"manifest.json",
		"profile/cudaprof_advise.json",
	})

	// Missing --out fails cleanly.
	var errOut bytes.Buffer
	if code := run(context.Background(), []string{"bundle", cuFile}, strings.NewReader(""), io.Discard, &errOut); code != exitError {
		t.Errorf("bundle without --out returned %d, want %d", code, exitError)
	}
}

func verifyBundleArchive(t *testing.T, parsed *txtar.Archive, wantNames []string) {
	t.Helper()
	gotByName := make(map[string][]byte, len(parsed.Files))
	gotNames := make([]string, len(parsed.Files))
	for i, f := range parsed.Files {
		gotNames[i] = f.Name
		gotByName[f.Name] = f.Data
	}

	for _, want := range wantNames {
		if _, ok := gotByName[want]; !ok {
			t.Errorf("bundle missing expected file %q (got: %v)", want, gotNames)
		}
	}

	// Verify diagnostics/lsp_diagnostics.json decodes cleanly.
	var diagPayload bundleDiagnosticsPayload
	if err := json.Unmarshal(gotByName["diagnostics/lsp_diagnostics.json"], &diagPayload); err != nil {
		t.Fatalf("unmarshal diagnostics/lsp_diagnostics.json: %v", err)
	}
	if len(diagPayload.Files) == 0 {
		t.Errorf("expected non-empty files in diagnostics/lsp_diagnostics.json")
	}

	// Verify manifest.json SHA-256 and byte counts match every non-manifest entry.
	var manifest txtar.Manifest
	if err := json.Unmarshal(gotByName["manifest.json"], &manifest); err != nil {
		t.Fatalf("unmarshal manifest.json: %v", err)
	}
	if manifest.Schema != txtar.ManifestSchema {
		t.Errorf("manifest schema = %q, want %q", manifest.Schema, txtar.ManifestSchema)
	}
	if len(manifest.Files) != len(parsed.Files)-1 {
		t.Errorf("manifest file count = %d, want %d", len(manifest.Files), len(parsed.Files)-1)
	}
	for _, mf := range manifest.Files {
		data, ok := gotByName[mf.Path]
		if !ok {
			t.Errorf("manifest references missing file %q", mf.Path)
			continue
		}
		if len(data) != mf.Bytes {
			t.Errorf("manifest bytes for %q = %d, actual = %d", mf.Path, mf.Bytes, len(data))
		}
		if gotHash := sha256Of(data); gotHash != mf.SHA256 {
			t.Errorf("manifest sha256 for %q = %s, actual = %s", mf.Path, mf.SHA256, gotHash)
		}
	}
}
