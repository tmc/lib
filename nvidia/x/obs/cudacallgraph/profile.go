package cudacallgraph

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/ianlancetaylor/demangle"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// ReadProfile reads an embedded cudaprof capture. Frames are listed from
// caller to callee. When collapse is set, CUDA launch and cgo transition
// frames are omitted from the displayed stack.
func ReadProfile(name string, r io.Reader, collapse bool) (*Graph, error) {
	return ReadProfileLimits(name, r, collapse, cudaprof.Limits{})
}

// ReadProfileLimits is [ReadProfile] with explicit capture read limits.
// The zero value of limits uses cudaprof's default bounds.
func ReadProfileLimits(name string, r io.Reader, collapse bool, limits cudaprof.Limits) (*Graph, error) {
	hash := sha256.New()
	c, err := cudaprof.ReadLimits(io.TeeReader(r, hash), limits)
	if err != nil {
		return nil, err
	}
	in := Input{File: name, Format: "pprof", SHA256: hex.EncodeToString(hash.Sum(nil))}
	return graphFromCapture(name, in, c, collapse)
}

func readProfilePath(path string, collapse bool) (*Graph, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !fi.IsDir() {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		limits := cudaprof.Limits{Recorded: true}
		if fi.Size() > cudaprof.MaxCaptureInputBytes {
			limits.InputBytes = fi.Size()
		}
		return ReadProfileLimits(path, f, collapse, limits)
	}
	c, err := cudaprof.Open(path)
	if err != nil {
		return nil, err
	}
	sha := digest([]byte(filepath.Clean(path)))
	if pbytes, err := os.ReadFile(filepath.Join(path, "profile.pprof")); err == nil {
		sha = digest(pbytes)
	}
	in := Input{File: path, Format: "pprof", SHA256: sha}
	return graphFromCapture(path, in, c, collapse)
}

func graphFromCapture(name string, in Input, c *cudaprof.Capture, collapse bool) (*Graph, error) {
	g := &Graph{Inputs: []Input{in}}
	artifacts := make(map[string]map[string]*Kernel)
	for _, m := range c.Modules {
		image := c.Files[m.Code.CUBIN]
		if len(image) == 0 || m.ImageSHA256 == "" || digest(image) != m.ImageSHA256 {
			continue
		}
		if _, ok := artifacts[m.ImageSHA256]; ok {
			continue
		}
		child, err := Read(name+"#"+m.Code.CUBIN, bytes.NewReader(image))
		if err != nil {
			g.Unknowns = append(g.Unknowns, Unknown{Subject: m.ID, Reason: err.Error()})
			continue
		}
		if err := g.Merge(child); err != nil {
			return nil, err
		}
		kernels := make(map[string]*Kernel)
		for _, k := range child.Kernels {
			kernels[k.Name] = k
		}
		artifacts[m.ImageSHA256] = kernels
	}
	for i, s := range c.Profile.Sample {
		label := func(key string) string {
			if v := s.Label[key]; len(v) == 1 {
				return v[0]
			}
			return ""
		}
		if label("subtype") != "kernel" || label("name") == "" {
			continue
		}
		symbol := label("name")
		modSHA := strings.ToLower(strings.TrimSpace(label("module_sha256")))
		l := &LaunchSite{ID: in.SHA256 + ":" + strconv.Itoa(i), Language: "profile", Kind: "observed", KernelName: symbol, ModuleSHA256: modSHA, Stream: label("stream"), Process: label("pid"), GraphNode: label("graph_node_id")}
		if n, err := strconv.ParseInt(label("smem"), 10, 64); err == nil && n >= 0 {
			l.DynamicSmem = ConstInt{Value: n, Known: true}
		}
		if label("cupti.external.stack_status") == "matched" {
			for _, raw := range strings.Split(label("cupti.external.stack"), ";") {
				if raw != "" {
					l.HostFrames = append(l.HostFrames, profileFrame(raw, Position{}))
				}
			}
			l.Attribution = label("cupti.external.stack_basis")
		}
		if len(l.HostFrames) == 0 {
			for j := len(s.Location) - 1; j >= 0; j-- {
				loc := s.Location[j]
				for k := len(loc.Line) - 1; k >= 0; k-- {
					line := loc.Line[k]
					f := line.Function
					if f == nil || f.Name == symbol || f.SystemName == symbol || f.Name == symbol+".SASS" || f.Name == symbol+".PTX" {
						continue
					}
					raw := f.SystemName
					if raw == "" {
						raw = f.Name
					}
					if raw != "" {
						l.HostFrames = append(l.HostFrames, profileFrame(raw, Position{File: f.Filename, Line: int(line.Line), Column: int(line.Column)}))
					}
				}
			}
			if len(l.HostFrames) > 0 {
				l.Attribution = "profile stack"
			}
		}
		if collapse {
			keep := l.HostFrames[:0]
			for _, f := range l.HostFrames {
				if !strings.HasPrefix(f.Symbol, "runtime.cgocall") && !strings.HasPrefix(f.Symbol, "_cgo_") && !strings.HasPrefix(f.Symbol, "cuLaunchKernel") && !strings.HasPrefix(f.Symbol, "cudaLaunchKernel") {
					keep = append(keep, f)
				}
			}
			l.HostFrames = keep
		}
		l.NVTX = append([]string(nil), s.Label["nvtx"]...)
		l.Grid, l.Block = profileDims(label("grid")), profileDims(label("block"))
		pythonRuntime, pythonSource := false, false
		for _, f := range l.HostFrames {
			pythonRuntime = pythonRuntime || strings.Contains(f.Symbol, "PyEval_EvalFrame")
			pythonSource = pythonSource || f.Language == "python"
		}
		if len(l.NVTX) > 0 && (len(l.HostFrames) == 0 || pythonRuntime && !pythonSource) {
			l.Caller = strings.Join(l.NVTX, " / ")
			l.Attribution = "NVTX range hierarchy"
		} else if len(l.HostFrames) > 0 {
			f := l.HostFrames[len(l.HostFrames)-1]
			l.Caller, l.Pos = f.Name, f.Pos
		}
		if k := artifacts[label("module_sha256")][symbol]; k != nil {
			l.KernelID = k.ID
			g.Edges = append(g.Edges, Edge{From: l.ID, To: k.ID, Kind: "launch", Evidence: "profile module SHA-256 and kernel symbol"})
		}
		g.Launches = append(g.Launches, l)
	}
	if len(g.Launches) == 0 {
		return nil, fmt.Errorf("%s: no kernel activity samples", name)
	}
	return g, nil
}

func profileFrame(symbol string, pos Position) HostFrame {
	f := HostFrame{Symbol: symbol, Name: demangle.Filter(symbol), Pos: pos}
	switch {
	case strings.HasPrefix(symbol, "_R") && f.Name != symbol:
		f.Language = "rust"
	case strings.HasSuffix(pos.File, ".py"):
		f.Language = "python"
	case strings.HasSuffix(pos.File, ".go"):
		f.Language = "go"
	case strings.HasSuffix(pos.File, ".rs"):
		f.Language = "rust"
	case strings.HasPrefix(symbol, "_Z") && f.Name != symbol:
		f.Language = "c++"
	case filepath.Ext(pos.File) == ".c":
		f.Language = "c"
	}
	return f
}

func profileDims(label string) [3]ConstInt {
	var dims [3]ConstInt
	parts := strings.Split(label, ",")
	if len(parts) != len(dims) {
		return dims
	}
	for i, part := range parts {
		n, err := strconv.ParseUint(part, 10, 32)
		if err != nil {
			return [3]ConstInt{}
		}
		dims[i] = ConstInt{Value: int64(n), Known: true}
	}
	return dims
}
