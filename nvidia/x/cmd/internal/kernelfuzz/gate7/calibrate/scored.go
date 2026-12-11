package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/attachenv"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/calibrationplan"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/coveragefile"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/nvbitcov"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
	"golang.org/x/sys/unix"
)

func runArithmetic(fixturePath, patchPath, dir string, role launchjoin.Role, mode scoredwire.Mode) (err error) {
	if err := checkArithmeticEnv(role, dir); err != nil {
		return err
	}
	lease, err := lock.Ensure(context.Background(), lock.WithLabel("gate7-calibrate-scored"))
	if err != nil {
		return fmt.Errorf("acquire gpu-lock: %w", err)
	}
	defer func() { err = errors.Join(err, lease.Close()) }()
	var protocolSHA256 string
	if mode == scoredwire.Timing {
		protocolSHA256, err = timingProtocolDigest()
		if err != nil {
			return err
		}
	}
	requests, err := openPipe(scoredwire.RequestFD, "arithmetic-requests")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, requests.Close()) }()
	replies, err := openPipe(scoredwire.ReplyFD, "arithmetic-replies")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, replies.Close()) }()

	image, err := pinnedArtifact(fixturePath, scoredwire.FixtureSHA256Env)
	if err != nil {
		return err
	}
	toolPath := patchPath
	if role == launchjoin.NVBit {
		toolPath = os.Getenv(scoredwire.NVBitToolPathEnv)
	}
	tool, err := pinnedArtifact(toolPath, scoredwire.ToolSHA256Env)
	if err != nil {
		return err
	}
	if !filepath.IsAbs(dir) {
		return fmt.Errorf("arithmetic receipt directory must be absolute")
	}
	if err := os.Mkdir(dir, 0o700); err != nil {
		return fmt.Errorf("create fresh arithmetic receipt directory: %w", err)
	}

	var oracle *sanpatch.Oracle
	if role == launchjoin.RouteA {
		oracle, err = sanpatch.Install(sanpatch.Config{PatchCubin: tool, ContextLog: os.Stderr})
		if err != nil {
			return fmt.Errorf("install Route A: %w", err)
		}
		defer func() { err = errors.Join(err, oracle.Close()) }()
	}
	if err := driver.Load(""); err != nil {
		return err
	}
	if err := cuda.Init(); err != nil {
		return err
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, dev.Close()) }()
	if err := checkDevice(dev, dir); err != nil {
		return err
	}
	primary, err := dev.PrimaryContext()
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "cuda stage=primary context=%#x\n", uintptr(primary.Raw()))
	stream := dev.DefaultStream()
	mod, err := cuda.LoadModule(dev, image)
	if err != nil {
		return fmt.Errorf("load pinned arithmetic fixture: %w", err)
	}
	defer func() { err = errors.Join(err, mod.Close()) }()
	fn, err := mod.Function(scoredwire.Kernel)
	if err != nil {
		return err
	}
	out, err := cuda.Alloc[int32](dev, scoredwire.Lanes)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	if oracle != nil {
		base, size := out.Allocation()
		if err := oracle.SetRanges(sanpatch.Range{Lo: uint64(base), Hi: uint64(base) + size}); err != nil {
			return err
		}
	}
	name, err := dev.Name()
	if err != nil {
		return err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return err
	}
	ready := scoredwire.Ready{
		Role: role, Nonce: os.Getenv(scoredwire.NonceEnv), Mode: mode, ProtocolSHA256: protocolSHA256,
		FixtureSHA256: digest(image), ToolSHA256: digest(tool), ToolsSHA256: os.Getenv(scoredwire.ToolsSHA256Env),
		DeviceName: name, DeviceOrdinal: dev.Ordinal(), Major: major, Minor: minor,
	}
	host, poison := make([]int32, scoredwire.Lanes), make([]int32, scoredwire.Lanes)
	for i := range poison {
		poison[i] = math.MinInt32
	}

	var previous *nvbitcov.CoverageMap
	launch := func(request scoredwire.Request) (scoredwire.Reply, error) {
		key := scoredwire.Key(request)
		reply := scoredwire.Reply{Role: role, Nonce: ready.Nonce, Key: key}
		if err := out.CopyFromHost(poison); err != nil {
			return reply, err
		}
		if err := fn.Grid(key.Grid[0], key.Grid[1], key.Grid[2]).
			Block(key.Block[0], key.Block[1], key.Block[2]).On(stream).
			Launch(out, int32(request.Input.Variant), int32(request.Input.Value)); err != nil {
			return reply, err
		}
		if err := out.CopyToHost(host); err != nil {
			return reply, err
		}
		for _, got := range host {
			if got == math.MinInt32 || got != host[0] {
				return reply, fmt.Errorf("arithmetic output unwritten or inconsistent across lanes")
			}
		}
		reply.Output = int64(host[0])
		if request.Input.Variant == 0 && reply.Output != request.Input.Reference() {
			return reply, fmt.Errorf("arithmetic fixed control disagreed with reference")
		}
		if oracle != nil {
			mem, err := snapshot(primary.Raw(), stream.Raw(), oracle, int(request.Ordinal))
			reply.Accesses, reply.Violations = mem.Accesses, mem.Violations
			return reply, err
		}
		raw, current, err := coveragefile.Read(filepath.Join(dir, "live.cov"))
		if err != nil {
			return reply, err
		}
		feedback, err := gate7.LaunchFeedback(scoredwire.Kernel, previous, current)
		if err != nil {
			return reply, err
		}
		for i, hits := range feedback.Blocks {
			if hits == 0 {
				continue
			}
			if i > math.MaxUint16 {
				return reply, fmt.Errorf("arithmetic block position out of range: %d", i)
			}
			reply.Blocks = append(reply.Blocks, uint16(i))
		}
		snapshotPath := filepath.Join(dir, fmt.Sprintf("launch-%06d.cov", request.Ordinal))
		if err := os.WriteFile(snapshotPath, raw, 0o600); err != nil {
			return reply, err
		}
		reply.SnapshotSHA256 = digest(raw)
		previous = current
		return reply, nil
	}
	return serveArithmetic(requests, replies, ready, launch)
}

func checkArithmeticEnv(role launchjoin.Role, dir string) error {
	for _, env := range []string{"GATE7_ATTACH_DIAGNOSTIC", "GATE7_ORDER_DIAGNOSTIC"} {
		if os.Getenv(env) == "1" {
			return fmt.Errorf("Gate 7 co-attachment refused before CUDA initialization; see %s", calibrationplan.HistoricalReport)
		}
	}
	if err := attachenv.Check(os.Getenv, role == launchjoin.RouteA); err != nil {
		return fmt.Errorf("Gate 7 single-tool environment: %w; see %s", err, calibrationplan.HistoricalReport)
	}
	if os.Getenv(attachenv.StagedInjection) != "" ||
		(role == launchjoin.RouteA && os.Getenv(scoredwire.NVBitToolPathEnv) != "") {
		return fmt.Errorf("Gate 7 co-attachment refused before CUDA initialization; see %s", calibrationplan.HistoricalReport)
	}
	if role == launchjoin.NVBit {
		if preload := os.Getenv("LD_PRELOAD"); preload != "" && preload != os.Getenv(scoredwire.NVBitToolPathEnv) {
			return fmt.Errorf("unexpected arithmetic NVBit preload")
		}
		if os.Getenv("NVBITCOV_FLUSH_PER_LAUNCH") != "1" ||
			os.Getenv("NVBITCOV_KERNEL_FILTER") != scoredwire.Kernel ||
			os.Getenv(nvbitcov.EnvOutPath) != filepath.Join(dir, "live.cov") {
			return fmt.Errorf("missing arithmetic per-launch NVBit output settings")
		}
	}
	return nil
}

func openPipe(fd int, name string) (*os.File, error) {
	var info unix.Stat_t
	if err := unix.Fstat(fd, &info); err != nil {
		return nil, fmt.Errorf("inspect inherited %s: %w", name, err)
	}
	if info.Mode&unix.S_IFMT != unix.S_IFIFO {
		return nil, fmt.Errorf("inherited %s is not a pipe", name)
	}
	if err := unix.SetNonblock(fd, true); err != nil {
		return nil, fmt.Errorf("configure %s: %w", name, err)
	}
	return os.NewFile(uintptr(fd), name), nil
}

func pinnedArtifact(path, key string) ([]byte, error) {
	if !filepath.IsAbs(path) {
		return nil, fmt.Errorf("%s requires an absolute pinned artifact path", key)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if digest(raw) != os.Getenv(key) {
		return nil, fmt.Errorf("mismatched arithmetic artifact hash for %s", key)
	}
	return raw, nil
}

func timingProtocolDigest() (string, error) {
	path := os.Getenv(scoredwire.ProtocolPathEnv)
	if !filepath.IsAbs(path) {
		return "", fmt.Errorf("timing mode requires an absolute protocol path")
	}
	fd, err := unix.Open(path, unix.O_RDONLY|unix.O_NONBLOCK|unix.O_CLOEXEC, 0)
	if err != nil {
		return "", fmt.Errorf("open timing protocol: %w", err)
	}
	f := os.NewFile(uintptr(fd), path)
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", err
	}
	const maxProtocolSize = 256 << 10
	if !info.Mode().IsRegular() || info.Size() < 1 || info.Size() > maxProtocolSize {
		return "", fmt.Errorf("timing protocol must be a regular file of at most %d bytes", maxProtocolSize)
	}
	data, err := io.ReadAll(io.LimitReader(f, maxProtocolSize+1))
	if err != nil {
		return "", err
	}
	if len(data) != int(info.Size()) {
		return "", fmt.Errorf("timing protocol size changed while reading")
	}
	hash := digest(data)
	if hash != os.Getenv(scoredwire.ProtocolSHA256Env) {
		return "", fmt.Errorf("timing protocol hash mismatch")
	}
	return hash, nil
}

func digest(raw []byte) string {
	return fmt.Sprintf("%x", sha256.Sum256(raw))
}

func serveArithmetic(requests, replies *os.File, ready scoredwire.Ready, evaluate func(scoredwire.Request) (scoredwire.Reply, error)) error {
	if err := replies.SetWriteDeadline(time.Now().Add(scoredwire.Deadline)); err != nil {
		return err
	}
	if err := ready.Mode.WriteReady(replies, ready); err != nil {
		return err
	}
	for completed := uint64(0); ; completed++ {
		if err := requests.SetReadDeadline(time.Now().Add(scoredwire.Deadline)); err != nil {
			return err
		}
		request, err := ready.Mode.ReadRequest(requests)
		if err == io.EOF {
			if err := replies.SetWriteDeadline(time.Now().Add(scoredwire.Deadline)); err != nil {
				return err
			}
			return ready.Mode.WriteDone(replies, scoredwire.Done{Role: ready.Role, Nonce: ready.Nonce, Completed: completed})
		}
		if err != nil {
			return fmt.Errorf("read arithmetic launch %d: %w", completed+1, err)
		}
		if request.Ordinal != completed+1 {
			return fmt.Errorf("arithmetic launch ordinal %d, want %d", request.Ordinal, completed+1)
		}
		reply, err := evaluate(request)
		if err != nil {
			return fmt.Errorf("arithmetic launch %d: %w", request.Ordinal, err)
		}
		if reply.Role != ready.Role || reply.Nonce != ready.Nonce || reply.Key != scoredwire.Key(request) {
			return fmt.Errorf("arithmetic launch %d produced a mismatched reply identity", request.Ordinal)
		}
		if err := replies.SetWriteDeadline(time.Now().Add(scoredwire.Deadline)); err != nil {
			return err
		}
		if err := ready.Mode.WriteReply(replies, reply); err != nil {
			return err
		}
	}
}
