package cudalayer

import (
	"context"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestDecodeSetup(t *testing.T) {
	s := new(cuda.Stream) // on the nil device
	tests := []struct {
		name     string
		dev      *cuda.Device
		devSMs   int
		grid     int
		opts     []DecodeOption
		wantGrid int
		adopt    bool
		wantErr  bool
	}{
		{"own stream fills the device", nil, 20, 48, nil, 20, false, false},
		{"own stream keeps a small grid", nil, 20, 8, nil, 8, false, false},
		{"own stream, unknown SM count", nil, 0, 48, nil, 48, false, false},
		{"caller stream sets the grid", nil, 132, 48, []DecodeOption{WithDecodeStream(s, 12)}, 12, true, false},
		{"caller stream, no SM count", nil, 132, 48, []DecodeOption{WithDecodeStream(s, 0)}, 0, false, true},
		{"caller stream, too many SMs", nil, 132, 48, []DecodeOption{WithDecodeStream(s, 257)}, 0, false, true},
		{"caller stream on another device", &cuda.Device{}, 132, 48, []DecodeOption{WithDecodeStream(s, 12)}, 0, false, true},
	}
	for _, tt := range tests {
		cfg := Llama32_1BConfig()
		cfg.GridCTAs = tt.grid
		got, stream, sms, err := decodeSetup(tt.dev, tt.devSMs, cfg, tt.opts)
		if (err != nil) != tt.wantErr {
			t.Errorf("%s: err %v, want error %v", tt.name, err, tt.wantErr)
			continue
		}
		if err != nil {
			continue
		}
		wantSMs := tt.devSMs
		if tt.adopt {
			wantSMs = tt.wantGrid
		}
		if got.GridCTAs != tt.wantGrid || (stream == s) != tt.adopt || sms != wantSMs {
			t.Errorf("%s: grid %d, adopted %v, %d SMs; want %d, %v, %d", tt.name, got.GridCTAs, stream == s, sms, tt.wantGrid, tt.adopt, wantSMs)
		}
	}
}

// A recordingStream is a decodeStream with a fixed handle that counts
// what is done with it.
type recordingStream struct {
	raw            driver.Stream
	handles, syncs int
	closed         bool
}

func (s *recordingStream) WithHandle(f func(driver.Stream) error) error {
	s.handles++
	return f(s.raw)
}

func (s *recordingStream) Synchronize(context.Context) error {
	s.syncs++
	return nil
}

func (s *recordingStream) Close() error {
	s.closed = true
	return nil
}

// A recordingKernel is a decodeKernel that records each launch's stream,
// grid and whether it was cooperative.
type recordingKernel struct {
	streams     []driver.Stream
	grids       [][3]uint32
	cooperative []bool
	fail        error
}

func (k *recordingKernel) LaunchEx(cfg *driver.LaunchConfig, _ []unsafe.Pointer) error {
	k.streams = append(k.streams, cfg.HStream)
	k.grids = append(k.grids, [3]uint32{cfg.GridDim.X, cfg.GridDim.Y, cfg.GridDim.Z})
	coop := false
	for i := range cfg.Attrs {
		if a := &cfg.Attrs[i]; a.Id == driver.LaunchAttributeCooperative && *a.Value.Cooperative() != 0 {
			coop = true
		}
	}
	k.cooperative = append(k.cooperative, coop)
	return k.fail
}

// TestLaunchUsesRunnerStream checks that each launch goes to the runner's
// stream, the one a caller passes with WithDecodeStream, with the grid
// that option set, and is waited for on that stream.
func TestLaunchUsesRunnerStream(t *testing.T) {
	s := &recordingStream{raw: driver.Stream(0x5eed)}
	k := &recordingKernel{}
	cfg := Llama32_1BConfig()
	cfg.GridCTAs = 12
	g := &LlamaDecodeMegakernelGPU{cfg: cfg, entry: "k", fn: k, stream: s, maxGrid: 12}
	for range 3 {
		if err := g.launch(context.Background(), nil); err != nil {
			t.Fatal(err)
		}
	}
	if len(k.streams) != 3 || s.syncs != 3 {
		t.Fatalf("%d launches and %d synchronizes, want 3 each", len(k.streams), s.syncs)
	}
	for i, raw := range k.streams {
		if raw != s.raw || k.grids[i][0] != 12 || !k.cooperative[i] {
			t.Errorf("launch %d on stream %#x with grid %v, cooperative %v; want stream %#x, 12 CTAs, cooperative", i, raw, k.grids[i], k.cooperative[i], s.raw)
		}
	}
	k.fail = errors.New("launch failed")
	if err := g.launch(context.Background(), nil); !errors.Is(err, k.fail) {
		t.Errorf("launch returned %v, want it to wrap the kernel's error", err)
	}

	if err := g.Close(); err != nil || s.closed {
		t.Errorf("Close: %v, closed the caller's stream %v; want it left open", err, s.closed)
	}
	own := &recordingStream{}
	g = &LlamaDecodeMegakernelGPU{stream: own, ownStream: true}
	if err := g.Close(); err != nil || !own.closed {
		t.Errorf("Close: %v, closed its own stream %v; want it closed", err, own.closed)
	}
}

// TestLaunchRefusesOversubscribedGrid checks that launch refuses, before
// the kernel sees it, a grid with more CTAs than can be resident at once,
// whose grid barrier could never complete.
func TestLaunchRefusesOversubscribedGrid(t *testing.T) {
	tests := []struct {
		grid, maxGrid int
		ok            bool
	}{
		{24, 24, true},
		{25, 24, false},
		{48, 24, false},
		{1, 0, false},
	}
	for _, tt := range tests {
		s := &recordingStream{}
		k := &recordingKernel{}
		cfg := Llama32_1BConfig()
		cfg.GridCTAs = tt.grid
		g := &LlamaDecodeMegakernelGPU{cfg: cfg, entry: "k", fn: k, stream: s, maxGrid: tt.maxGrid}
		err := g.launch(context.Background(), nil)
		if tt.ok {
			if err != nil || len(k.grids) != 1 {
				t.Errorf("grid %d of at most %d: %v after %d launches; want one launch", tt.grid, tt.maxGrid, err, len(k.grids))
			}
			continue
		}
		if !errors.Is(err, ErrInvalidConfig) || len(k.grids) != 0 || s.syncs != 0 {
			t.Errorf("grid %d of at most %d: %v after %d launches; want ErrInvalidConfig and none", tt.grid, tt.maxGrid, err, len(k.grids))
		}
	}
}

// TestRunnerLaunchesOnlyThroughLaunch checks that no method of
// LlamaDecodeMegakernelGPU but launch and Close touches its kernel or
// stream, so that TestLaunchUsesRunnerStream covers every launch.
func TestRunnerLaunchesOnlyThroughLaunch(t *testing.T) {
	fset := token.NewFileSet()
	methods := 0
	for _, file := range []string{"llama1b_megakernel.go", "decode_stream.go"} {
		f, err := parser.ParseFile(fset, file, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Recv == nil || len(fd.Recv.List) != 1 || len(fd.Recv.List[0].Names) != 1 {
				continue
			}
			star, ok := fd.Recv.List[0].Type.(*ast.StarExpr)
			if !ok {
				continue
			}
			if id, ok := star.X.(*ast.Ident); !ok || id.Name != "LlamaDecodeMegakernelGPU" {
				continue
			}
			methods++
			if fd.Name.Name == "launch" || fd.Name.Name == "Close" {
				continue
			}
			recv := fd.Recv.List[0].Names[0].Name
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				sel, ok := n.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				if x, ok := sel.X.(*ast.Ident); ok && x.Name == recv && (sel.Sel.Name == "stream" || sel.Sel.Name == "fn" && !isNilCheck(fd.Body, sel)) {
					t.Errorf("%s: %s uses %s.%s; launch through %s.launch", fset.Position(sel.Pos()), fd.Name.Name, recv, sel.Sel.Name, recv)
				}
				return true
			})
		}
	}
	if methods < 5 {
		t.Fatalf("found %d LlamaDecodeMegakernelGPU methods; the scan is not reading the runner", methods)
	}
}

// isNilCheck reports whether sel appears in body only as one side of a
// comparison with nil, as runStep's closed-runner guard does.
func isNilCheck(body *ast.BlockStmt, sel *ast.SelectorExpr) bool {
	found := false
	ast.Inspect(body, func(n ast.Node) bool {
		b, ok := n.(*ast.BinaryExpr)
		if !ok || (b.Op != token.EQL && b.Op != token.NEQ) {
			return true
		}
		if id, ok := b.Y.(*ast.Ident); ok && id.Name == "nil" && b.X == sel {
			found = true
		}
		return true
	})
	return found
}
