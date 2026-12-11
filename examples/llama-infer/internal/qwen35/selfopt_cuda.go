//go:build !darwin && !tpu

package qwen35

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudagraph "github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

type selfOptProjection struct {
	weight       *GPUWeight
	input        cuda.Slice[float32]
	ref, got     cuda.Slice[float32]
	stream       *cuda.Stream
	grid         driver.Dim3
	graph        *cudagraph.Graph
	node         *cudagraph.Node
	capture      *cudagraph.Graph
	candidates   []selfOptImage
	active       *selfOptImage
	attempted    bool
	stepsToCheck int
	fatal        error
}

type selfOptImage struct {
	name   string
	module *cuda.Module
	fn     driver.Function
	grid   driver.Dim3
}

func (e *Engine) prepareSelfOpt(path string) error {
	if !e.useGraph || e.opts.BatchInvariant || e.opts.ExactReplay {
		return fmt.Errorf("qwen35: self-opt requires the standard B=1 CUDA graph path")
	}
	if e.opts.MTP || e.opts.MTPPair {
		return fmt.Errorf("qwen35: self-opt requires ordinary decode without MTP")
	}
	sm, err := e.dev.SM()
	if err != nil {
		return err
	}
	if !sm.AtLeast(8, 9) {
		return fmt.Errorf("qwen35: self-opt requires compute capability >= 8.9, got %s", sm)
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var report advise.Report
	if err := json.NewDecoder(f).Decode(&report); err != nil {
		return fmt.Errorf("qwen35: decode self-opt advice: %w", err)
	}
	if !selfOptHotspot(&report) {
		return fmt.Errorf("qwen35: self-opt advice has no timed %s hotspot", selfOptKernel)
	}
	var w *GPUWeight
	for i := range e.weights.Layers {
		gate := &e.weights.Layers[i].GateProj
		if gate.Format == QuantFP8Block && gate.Cols > 0 && gate.Cols%16 == 0 && gate.Rows > 0 && gate.ScaleCols == (gate.Cols+127)/128 {
			w = gate
			break
		}
	}
	if w == nil {
		return fmt.Errorf("qwen35: no supported block-FP8 gate projection for self-opt")
	}
	p := &selfOptProjection{weight: w, grid: driver.Dim3{X: uint32((w.Rows + 3) / 4), Y: 1, Z: 1}}
	e.selfOpt = p
	if p.input, err = cuda.Alloc[float32](e.dev, w.Cols); err != nil {
		return err
	}
	if p.ref, err = cuda.Alloc[float32](e.dev, w.Rows); err != nil {
		return err
	}
	if p.got, err = cuda.Alloc[float32](e.dev, w.Rows); err != nil {
		return err
	}
	if p.stream, err = e.dev.NewStream(); err != nil {
		return err
	}

	candidates, err := selfOptCandidates()
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	for _, candidate := range candidates {
		img, err := e.buildSelfOpt(ctx, candidate)
		if err != nil {
			log.Printf("qwen35 self-opt: refused %s: %v", candidate.name, err)
			continue
		}
		p.candidates = append(p.candidates, img)
	}
	if len(p.candidates) == 0 {
		return fmt.Errorf("qwen35: no self-opt candidates passed PTX and cubin checks")
	}
	return nil
}

func compileSelfOptPTX(ctx context.Context, source, arch string) ([]byte, error) {
	code, err := nvrtc.Compile(source, nvrtc.WithName("qwen35_selfopt.cu"), nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithContext(ctx))
	if err != nil {
		return nil, err
	}
	return []byte(code.PTX()), nil
}

func assembleSelfOptPTX(ctx context.Context, source []byte, arch string) (cubin, report []byte, err error) {
	ptxas, err := sys.LookCUDATool("ptxas", "")
	if err != nil {
		return nil, nil, err
	}
	dir, err := os.MkdirTemp("", "qwen35-selfopt-*")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(dir)
	in, out := filepath.Join(dir, "candidate.ptx"), filepath.Join(dir, "candidate.cubin")
	if err := os.WriteFile(in, source, 0600); err != nil {
		return nil, nil, err
	}
	cmd := exec.CommandContext(ctx, ptxas, "-arch="+arch, "-v", "-o", out, in)
	report, err = cmd.CombinedOutput()
	if err != nil {
		return nil, report, fmt.Errorf("assemble proven PTX: %w: %s", err, report)
	}
	if !bytes.Contains(report, []byte("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")) {
		return nil, report, fmt.Errorf("qwen35: candidate lacks a zero-spill assembly receipt: %s", report)
	}
	cubin, err = os.ReadFile(out)
	return cubin, report, err
}

func (e *Engine) buildSelfOpt(ctx context.Context, c selfOptCandidate) (selfOptImage, error) {
	p := e.selfOpt
	sm, err := e.dev.SM()
	if err != nil {
		return selfOptImage{}, err
	}
	arch := sm.ArchAccelerated().Target()
	source, err := compileSelfOptPTX(ctx, c.source, arch)
	if err != nil {
		return selfOptImage{}, err
	}
	grid := p.grid
	grid.X = uint32((p.weight.Rows-1)/c.rowsPerBlock + 1)
	proof, err := verifyProjectionPTX(source, selfOptKernel, int(grid.X), 128, 4, []int{p.weight.Rows, p.weight.Cols, p.weight.ScaleCols})
	if err != nil {
		return selfOptImage{}, err
	}
	cubin, _, err := assembleSelfOptPTX(ctx, source, arch)
	if err != nil {
		return selfOptImage{}, err
	}
	receipt, err := (hotswap.ExecCubinVetter{}).VetCubin(ctx, cubin, nil)
	if err != nil {
		return selfOptImage{}, err
	}
	if receipt.SHA256 != fmt.Sprintf("%x", sha256.Sum256(cubin)) || receipt.SM != sm.Number() || len(receipt.BlockingFindings()) != 0 {
		return selfOptImage{}, fmt.Errorf("qwen35: cubin vet receipt does not match the %s image", arch)
	}
	mod, err := cuda.LoadModule(e.dev, cubin)
	if err != nil {
		return selfOptImage{}, err
	}
	k, err := mod.Function(selfOptKernel)
	if err != nil {
		_ = mod.Close()
		return selfOptImage{}, err
	}
	log.Printf("qwen35 self-opt: staged %s proof=%+v cubin=%s", c.name, proof, receipt.SHA256)
	return selfOptImage{name: c.name, module: mod, fn: k.Raw(), grid: grid}, nil
}

func (p *selfOptProjection) args(input, output cuda.Slice[float32]) []any {
	w := p.weight
	return []any{w.Data.Ptr(), w.BlockScales.Ptr(), input.Ptr(), output.Ptr(), int32(w.Rows), int32(w.Cols), int32(w.ScaleCols)}
}

// captureSelfOpt attaches one explicit, owned kernel node at the stream
// capture frontier. Its device-to-device predecessor snapshots the activation
// for detached checks, and all subsequent stream work depends on the node.
func (e *Engine) captureSelfOpt(x, y cuda.Slice[float32]) error {
	p := e.selfOpt
	if err := p.input.CopyDeviceToDeviceAsync(x.Slice(0, p.weight.Cols), e.stream); err != nil {
		return err
	}
	raw := e.stream.Raw()
	var status driver.StreamCaptureStatus
	var g driver.Graph
	var deps *driver.GraphNode
	var n uint
	if err := raw.CaptureInfo(&status, nil, &g, &deps, nil, &n); err != nil {
		return err
	}
	if status != driver.StreamCaptureStatusActive || g != p.capture.Raw() || n != 1 || deps == nil {
		return fmt.Errorf("qwen35: self-opt expected a single owned capture dependency")
	}
	dependency := *deps
	nodes, err := p.capture.Nodes()
	if err != nil {
		return err
	}
	for _, node := range nodes {
		if node.Raw() != dependency {
			continue
		}
		launch := e.k.gemvFP8BlockB1.Grid(p.grid.X, 1, 1).Block(128, 1, 1)
		owned, err := p.capture.AddLauncher(launch, p.args(x, y), node)
		if err != nil {
			return err
		}
		frontier := owned.Raw()
		if err := raw.UpdateCaptureDependencies(&frontier, nil, 1, driver.StreamSetCaptureDependencies); err != nil {
			return err
		}
		p.node = owned
		return nil
	}
	return fmt.Errorf("qwen35: self-opt capture dependency not found")
}

func (e *Engine) captureSelfOptGraph() (*cudagraph.Exec, error) {
	p := e.selfOpt
	g, err := cudagraph.New(e.dev)
	if err != nil {
		return nil, err
	}
	var bodyErr error
	p.capture = g
	err = cudagraph.CaptureTo(e.stream, g, driver.StreamCaptureModeThreadLocal, func() {
		bodyErr = e.launchForwardGraphBody(1)
	})
	p.capture = nil
	if err == nil {
		err = bodyErr
	}
	if err == nil && p.node == nil {
		err = fmt.Errorf("qwen35: self-opt graph did not capture its projection")
	}
	var executable *cudagraph.Exec
	if err == nil {
		executable, err = g.Instantiate()
	}
	if err != nil {
		p.node = nil
		if executable != nil {
			_ = executable.Close()
		}
		_ = g.Close()
		return nil, err
	}
	p.graph = g
	e.graphs[1] = executable
	return executable, nil
}

func (p *selfOptProjection) measure(ctx context.Context, e *Engine, fn driver.Function, grid driver.Dim3, dst cuda.Slice[float32]) (float64, error) {
	start, err := e.dev.NewEvent()
	if err != nil {
		return 0, err
	}
	defer start.Close()
	end, err := e.dev.NewEvent()
	if err != nil {
		return 0, err
	}
	defer end.Close()
	launch := cuda.RawKernel(fn).Grid(grid.X, grid.Y, grid.Z).Block(128, 1, 1).On(p.stream)
	args := p.args(p.input, dst)
	if err := dst.MemsetAsync(0xff, p.stream); err != nil {
		return 0, err
	}
	for i := 0; i < 10; i++ {
		if i == 2 {
			if err := start.Record(p.stream); err != nil {
				return 0, err
			}
		}
		if err := launch.Launch(args...); err != nil {
			return 0, err
		}
	}
	if err := end.Record(p.stream); err != nil {
		return 0, err
	}
	if err := end.Synchronize(ctx); err != nil {
		return 0, err
	}
	d, err := end.ElapsedSince(start)
	return float64(d), err
}

func (p *selfOptProjection) check(ctx context.Context, e *Engine, candidate *selfOptImage) (float64, error) {
	incumbent := e.k.gemvFP8BlockB1.Raw()
	var blocks []timing.Block
	for i := 0; i < 5; i++ {
		var b timing.Block
		for _, arm := range []struct {
			fn   driver.Function
			grid driver.Dim3
			dst  cuda.Slice[float32]
			out  *float64
		}{
			{incumbent, p.grid, p.ref, &b.A1},
			{candidate.fn, candidate.grid, p.got, &b.B1},
			{candidate.fn, candidate.grid, p.got, &b.B2},
			{incumbent, p.grid, p.ref, &b.A2},
		} {
			d, err := p.measure(ctx, e, arm.fn, arm.grid, arm.dst)
			if err != nil {
				return 0, err
			}
			*arm.out = d
		}
		blocks = append(blocks, b)
	}
	ref, got := make([]float32, p.weight.Rows), make([]float32, p.weight.Rows)
	if err := p.ref.CopyToHostAsync(ref, p.stream); err != nil {
		return 0, err
	}
	if err := p.got.CopyToHostAsync(got, p.stream); err != nil {
		return 0, err
	}
	if err := p.stream.Synchronize(ctx); err != nil {
		return 0, err
	}
	if _, _, _, err := ValidateLMHeadCanary(ref, got, 1e-3); err != nil {
		return 0, err
	}
	for i := range ref {
		if math.Float32bits(ref[i]) != math.Float32bits(got[i]) {
			return 0, fmt.Errorf("qwen35: self-opt output differs at row %d", i)
		}
	}
	score, err := timing.Paired(blocks, 0, timing.Geometric)
	if err == nil && score.MinRatio < 1 {
		err = fmt.Errorf("qwen35: self-opt candidate regressed in an ABBA block (%.4f)", score.MinRatio)
	}
	return score.Ratio, err
}

// observeSelfOpt runs after the B=1 graph finishes, under the engine lock.
// Its subsequent call rechecks the installed function on the next activation
// and periodically rechecks it thereafter. It rolls back when parity or the
// required timing margin stops holding.
func (e *Engine) observeSelfOpt() error {
	p := e.selfOpt
	if p == nil || p.node == nil || p.attempted && p.active == nil {
		return nil
	}
	if p.stepsToCheck > 0 {
		p.stepsToCheck--
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	defer p.stream.Synchronize(context.Background())
	x := make([]float32, p.weight.Cols)
	err := p.input.CopyToHostAsync(x, p.stream)
	if err == nil {
		err = p.stream.Synchronize(ctx)
	}
	if err == nil {
		err = ValidateLMHeadCanaryInput(x)
	}
	if p.active != nil {
		var score float64
		if err == nil {
			score, err = p.check(ctx, e, p.active)
		}
		if err == nil && score >= 1.02 {
			p.stepsToCheck = 255
			log.Printf("qwen35 self-opt: confirmed %s speedup=%.4f", p.active.name, score)
			return nil
		}
		if restoreErr := e.graphs[1].HotSwapNode(p.node, e.k.gemvFP8BlockB1.Raw(), p.grid); restoreErr != nil {
			p.fatal = fmt.Errorf("qwen35: self-opt rollback failed: %w", restoreErr)
			return p.fatal
		}
		log.Printf("qwen35 self-opt: rolled back %s speedup=%.4f error=%v", p.active.name, score, err)
		p.active = nil
		return nil
	}
	if err != nil {
		p.stepsToCheck = 15
		log.Printf("qwen35 self-opt: detached input refused: %v", err)
		return nil
	}
	p.attempted = true
	var best *selfOptImage
	bestScore := 1.02
	for i := range p.candidates {
		c := &p.candidates[i]
		score, err := p.check(ctx, e, c)
		log.Printf("qwen35 self-opt: detached candidate=%s speedup=%.4f error=%v", c.name, score, err)
		if err == nil && score > bestScore {
			best, bestScore = c, score
		}
	}
	if best != nil {
		if err := e.graphs[1].HotSwapNode(p.node, best.fn, best.grid); err != nil {
			// An error restoring CUDA context can follow a committed update.
			// Refuse further serving until the incumbent is restored.
			if restoreErr := e.graphs[1].HotSwapNode(p.node, e.k.gemvFP8BlockB1.Raw(), p.grid); restoreErr != nil {
				p.fatal = fmt.Errorf("qwen35: self-opt install failed (%v), rollback failed: %w", err, restoreErr)
				return p.fatal
			}
			log.Printf("qwen35 self-opt: candidate install refused: %v", err)
			return nil
		}
		p.active = best
		log.Printf("qwen35 self-opt: installed %s speedup=%.4f", best.name, bestScore)
	}
	return nil
}

func (p *selfOptProjection) close() {
	if p == nil {
		return
	}
	if p.graph != nil {
		_ = p.graph.Close()
	}
	if p.stream != nil {
		_ = p.stream.Close()
	}
	_ = p.input.Close()
	_ = p.ref.Close()
	_ = p.got.Close()
	for _, c := range p.candidates {
		_ = c.module.Close()
	}
}
