package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	ArmIdle  = "idle"
	ArmCPU   = "cpu"
	ArmLLC   = "llc"
	ArmTLB   = "tlb"
	ArmMemBW = "membw"

	defaultLLCWorkingSet = 32 << 20 // 32 MiB fallback (2x 16 MiB LLC)
	defaultTLBPages      = 64
	defaultMemBWBytes    = 64 << 20 // 64 MiB streaming buffer
	cacheLineUint32s     = 16       // 64 bytes / 4 bytes per uint32
)

// benchSink prevents dead-code elimination of stressor work.
var benchSink atomic.Uint64

// validArm reports whether arm is one of the five supported stressor arms.
func validArm(arm string) bool {
	switch arm {
	case ArmIdle, ArmCPU, ArmLLC, ArmTLB, ArmMemBW:
		return true
	default:
		return false
	}
}

// Config configures a costress run.
type Config struct {
	Arm        string
	Cores      []int
	Threads    int
	Duration   time.Duration
	LLCBytes   int64
	TLBPages   int
	MemBWBytes int64
	ReadyFile  string
	Seed       uint64
}

// ReadyRecord is written to Config.ReadyFile once all workers are started and
// pinned, before the duration timer begins.
type ReadyRecord struct {
	PID             int    `json:"pid"`
	Arm             string `json:"arm"`
	Workers         int    `json:"workers"`
	RequestedCores  string `json:"requested_cores,omitempty"`
	PinnedCores     string `json:"pinned_cores,omitempty"`
	Pinned          bool   `json:"pinned"`
	PinNote         string `json:"pin_note,omitempty"`
	WorkingSetBytes int64  `json:"working_set_bytes,omitempty"`
	TLBPages        int    `json:"tlb_pages,omitempty"`
	OS              string `json:"os"`
	Arch            string `json:"arch"`
}

// Summary is printed as JSON to stdout when costress exits.
type Summary struct {
	ReadyRecord
	ElapsedNS int64  `json:"elapsed_ns"`
	Ops       uint64 `json:"ops"`
	OpsUnit   string `json:"ops_unit"`
}

// buildPointerChase returns a single-cycle random permutation of [0, n) using
// Sattolo's algorithm, so following next = perm[next] visits every index
// exactly once before returning to 0.
func buildPointerChase(n int, seed uint64) []uint32 {
	if n <= 0 {
		return nil
	}
	perm := make([]uint32, n)
	for i := range perm {
		perm[i] = uint32(i)
	}
	if n == 1 {
		return perm
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	for i := n - 1; i > 0; i-- {
		j := rng.IntN(i) // strictly < i: guarantees a single cycle
		perm[i], perm[j] = perm[j], perm[i]
	}
	return perm
}

// buildStridedChase lays out a single-cycle pointer chase with 64-byte stride
// over workingSetBytes so every hop touches a distinct cache line.
func buildStridedChase(workingSetBytes int64, seed uint64) []uint32 {
	const slotBytes = cacheLineUint32s * 4
	n := int(workingSetBytes / slotBytes)
	if n < 2 {
		n = 2
	}
	perm := buildPointerChase(n, seed)
	buf := make([]uint32, n*cacheLineUint32s)
	for i, next := range perm {
		buf[i*cacheLineUint32s] = next * cacheLineUint32s
	}
	return buf
}

func resolveLLCWorkingSet(requested int64) int64 {
	if requested > 0 {
		return requested
	}
	if detected := detectLLCBytes(); detected > 0 {
		return 2 * detected
	}
	return defaultLLCWorkingSet
}

func run(ctx context.Context, cfg Config) (*Summary, error) {
	if !validArm(cfg.Arm) {
		return nil, fmt.Errorf("unknown arm %q (want idle, cpu, llc, tlb, membw)", cfg.Arm)
	}
	workers := cfg.Threads
	if len(cfg.Cores) > 0 {
		workers = len(cfg.Cores)
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
		if workers <= 0 {
			workers = 1
		}
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = 1
	}

	var (
		llcBuf          []uint32
		workingSetBytes int64
		tlbPages        int
		memBytesPerW    int64
		opsUnit         string
	)
	switch cfg.Arm {
	case ArmIdle:
		opsUnit = "none"
	case ArmCPU:
		opsUnit = "iterations"
	case ArmLLC:
		workingSetBytes = resolveLLCWorkingSet(cfg.LLCBytes)
		llcBuf = buildStridedChase(workingSetBytes, seed)
		opsUnit = "hops"
	case ArmTLB:
		tlbPages = cfg.TLBPages
		if tlbPages <= 0 {
			tlbPages = defaultTLBPages
		}
		opsUnit = "mmap_cycles"
	case ArmMemBW:
		workingSetBytes = cfg.MemBWBytes
		if workingSetBytes <= 0 {
			workingSetBytes = defaultMemBWBytes
		}
		memBytesPerW = workingSetBytes / int64(workers)
		if memBytesPerW < 4096 {
			memBytesPerW = 4096
		}
		opsUnit = "bytes"
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	var stop atomic.Bool
	go func() {
		<-runCtx.Done()
		stop.Store(true)
	}()

	type workerResult struct {
		core    int
		pinned  bool
		pinNote string
		ops     uint64
		err     error
	}
	results := make([]workerResult, workers)

	var readyWG sync.WaitGroup
	var doneWG sync.WaitGroup
	readyWG.Add(workers)
	doneWG.Add(workers)

	for i := range workers {
		core := -1
		if i < len(cfg.Cores) {
			core = cfg.Cores[i]
		}
		go func(idx, targetCore int) {
			defer doneWG.Done()
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()

			var pinned bool
			var pinNote string
			if targetCore >= 0 {
				pinned, pinNote = pinCurrentThread(targetCore)
			}
			results[idx].core = targetCore
			results[idx].pinned = pinned
			results[idx].pinNote = pinNote

			var memBuf []uint64
			if cfg.Arm == ArmMemBW {
				memBuf = make([]uint64, memBytesPerW/8)
			}

			readyWG.Done()

			switch cfg.Arm {
			case ArmIdle:
				<-runCtx.Done()
			case ArmCPU:
				results[idx].ops = spinCPU(&stop, seed+uint64(idx))
			case ArmLLC:
				startIdx := uint32((idx * (len(llcBuf) / cacheLineUint32s) / workers) * cacheLineUint32s)
				results[idx].ops = chaseLLC(&stop, llcBuf, startIdx)
			case ArmTLB:
				results[idx].ops, results[idx].err = churnTLB(&stop, tlbPages)
			case ArmMemBW:
				results[idx].ops = streamMemBW(&stop, memBuf, seed+uint64(idx))
			}
		}(i, core)
	}

	readyWG.Wait()

	var pinnedCores []int
	var pinNote string
	allPinned := len(cfg.Cores) > 0
	for i := range results {
		if results[i].pinned {
			pinnedCores = append(pinnedCores, results[i].core)
		} else {
			allPinned = false
			if pinNote == "" && results[i].pinNote != "" {
				pinNote = results[i].pinNote
			}
		}
	}
	if len(cfg.Cores) == 0 {
		allPinned = false
		pinNote = "no core set requested"
	}

	rec := ReadyRecord{
		PID:             os.Getpid(),
		Arm:             cfg.Arm,
		Workers:         workers,
		RequestedCores:  formatCoreSet(cfg.Cores),
		PinnedCores:     formatCoreSet(pinnedCores),
		Pinned:          allPinned,
		PinNote:         pinNote,
		WorkingSetBytes: workingSetBytes,
		TLBPages:        tlbPages,
		OS:              runtime.GOOS,
		Arch:            runtime.GOARCH,
	}

	if cfg.ReadyFile != "" {
		if err := writeJSONAtomic(cfg.ReadyFile, rec); err != nil {
			cancel()
			doneWG.Wait()
			return nil, fmt.Errorf("write ready file: %w", err)
		}
	}

	start := time.Now()
	if cfg.Duration > 0 {
		timer := time.NewTimer(cfg.Duration)
		select {
		case <-timer.C:
			cancel()
		case <-runCtx.Done():
			timer.Stop()
		}
	} else {
		<-runCtx.Done()
	}

	doneWG.Wait()
	elapsed := time.Since(start)

	var totalOps uint64
	var errs []error
	for i := range results {
		totalOps += results[i].ops
		if results[i].err != nil {
			errs = append(errs, results[i].err)
		}
	}
	if len(errs) > 0 {
		return nil, errors.Join(errs...)
	}

	return &Summary{
		ReadyRecord: rec,
		ElapsedNS:   elapsed.Nanoseconds(),
		Ops:         totalOps,
		OpsUnit:     opsUnit,
	}, nil
}

func spinCPU(stop *atomic.Bool, seed uint64) uint64 {
	x := seed | 1
	y := seed ^ 0xa0761d6478bd642f
	var iters uint64
	for !stop.Load() {
		for range 4096 {
			x ^= x << 13
			x ^= x >> 7
			x ^= x << 17
			y = y*6364136223846793005 + x
		}
		iters += 4096
	}
	benchSink.Store(x ^ y)
	return iters
}

func chaseLLC(stop *atomic.Bool, buf []uint32, start uint32) uint64 {
	idx := start
	var hops uint64
	for !stop.Load() {
		for range 1024 {
			idx = buf[idx]
		}
		hops += 1024
	}
	benchSink.Store(uint64(idx))
	return hops
}

func churnTLB(stop *atomic.Bool, pages int) (uint64, error) {
	pageSize := os.Getpagesize()
	length := pages * pageSize
	var cycles uint64
	var acc byte
	for !stop.Load() {
		b, err := syscall.Mmap(-1, 0, length, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
		if err != nil {
			if stop.Load() {
				break
			}
			return cycles, fmt.Errorf("mmap(%d bytes): %w", length, err)
		}
		for off := 0; off < len(b); off += pageSize {
			b[off] = byte(cycles)
			acc ^= b[off]
		}
		if err := syscall.Munmap(b); err != nil {
			return cycles, fmt.Errorf("munmap: %w", err)
		}
		cycles++
	}
	benchSink.Store(uint64(acc))
	return cycles, nil
}

func streamMemBW(stop *atomic.Bool, buf []uint64, seed uint64) uint64 {
	var bytes uint64
	var acc uint64 = seed | 1
	n := len(buf)
	for !stop.Load() {
		for i := 0; i < n; i += 8 {
			if i&0x3fff == 0 && stop.Load() {
				break
			}
			end := min(i+8, n)
			for j := i; j < end; j++ {
				v := buf[j] + acc + uint64(j)
				buf[j] = v
				acc ^= v
			}
			bytes += uint64((end - i) * 16) // 8B read + 8B write per uint64
		}
	}
	benchSink.Store(acc)
	return bytes
}

func writeJSONAtomic(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp.%d", path, os.Getpid())
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
