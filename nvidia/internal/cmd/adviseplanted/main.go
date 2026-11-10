// Command adviseplanted generates and executes the Lane 87 G2 planted-cause,
// null-control, invariance, and capture-mode GPU workloads using nvrtcx,
// cublasltx, cublas, and iket.
//
// Runtime execution takes only an opaque config file and case ID (-cfg and -id)
// so neither target_environment.command nor any module/symbol inside a capture
// contains ground-truth cause or knob strings.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublas"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cublasltx"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

type timingReceipt struct {
	ID     string `json:"id"`
	WallNs int64  `json:"wall_ns"`
}

func main() {
	if err := runMain(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "adviseplanted:", err)
		os.Exit(1)
	}
}

func runMain(args []string) error {
	fs := flag.NewFlagSet("adviseplanted", flag.ContinueOnError)
	genPlan := fs.Bool("gen-plan", false, "write randomized G2 corpus and control configs")
	srcDir := fs.String("srcdir", "", "directory containing planted .cu sources")
	outDir := fs.String("out", "", "output directory for -gen-plan")
	repeats := fs.Int("repeats", 3, "replicates per (cause, setting)")
	seed := fs.Uint64("seed", 20261109, "PRNG seed for randomized capture order")

	cfgPath := fs.String("cfg", "", "opaque runtime ConfigFile JSON")
	caseID := fs.String("id", "", "opaque case ID to execute")
	noRef := fs.Bool("no-ref", false, "omit reference kernel k00 (for single-kernel ncu pass)")
	warmup := fs.Bool("warmup", false, "run one warmup launch before ProfilerStart (for uninstrumented timing)")
	timingOut := fs.String("timing-out", "", "optional JSON path for uninstrumented wall duration")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if *genPlan {
		if *srcDir == "" || *outDir == "" {
			return fmt.Errorf("-gen-plan requires -srcdir and -out")
		}
		if err := os.MkdirAll(*outDir, 0o755); err != nil {
			return err
		}
		cfg, labels, sched := BuildCorpusPlan(*srcDir, *repeats, *seed)
		ctrls := BuildControlSpecs(*srcDir)
		if err := writeJSONFile(filepath.Join(*outDir, "cfg.json"), cfg); err != nil {
			return err
		}
		if err := writeJSONFile(filepath.Join(*outDir, "labels.json"), labels); err != nil {
			return err
		}
		if err := writeJSONFile(filepath.Join(*outDir, "schedule.json"), sched); err != nil {
			return err
		}
		if err := writeJSONFile(filepath.Join(*outDir, "controls.json"), ctrls); err != nil {
			return err
		}
		return nil
	}

	if *cfgPath == "" || *caseID == "" {
		return fmt.Errorf("require -cfg and -id (or -gen-plan)")
	}
	raw, err := os.ReadFile(*cfgPath)
	if err != nil {
		return fmt.Errorf("read cfg: %w", err)
	}
	var cfg ConfigFile
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return fmt.Errorf("decode cfg: %w", err)
	}
	var spec *CaseSpec
	for i := range cfg.Specs {
		if cfg.Specs[i].ID == *caseID {
			spec = &cfg.Specs[i]
			break
		}
	}
	if spec == nil {
		return fmt.Errorf("unknown id %q in %s", *caseID, *cfgPath)
	}
	return executeCase(cfg.SrcDir, *spec, *noRef, *warmup, *timingOut)
}

func writeJSONFile(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func compileKernelModule(dev *cuda.Device, srcDir string, sp CaseSpec) (*cuda.Module, error) {
	srcBytes, err := os.ReadFile(filepath.Join(srcDir, sp.File))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", sp.File, err)
	}
	src := string(srcBytes)
	modName := sp.File
	if sp.RenameFrom != "" {
		src = strings.ReplaceAll(src, "void "+sp.RenameFrom+"(", "void "+sp.Kernel+"(")
		modName = sp.Kernel + ".cu"
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("compute capability: %w", err)
	}
	opts := []nvrtcx.Option{
		nvrtcx.WithName(modName),
		nvrtcx.WithLineInfo(),
		nvrtcx.WithNoToolkitIncludes(),
		nvrtcx.WithNoCache(),
	}
	if sp.MaxRegs > 0 {
		opts = append(opts,
			nvrtcx.WithArch(major, minor),
			nvrtcx.WithOutput(nvrtcx.OutputPTX),
			nvrtcx.WithMaxRegisters(sp.MaxRegs),
		)
	} else {
		opts = append(opts,
			nvrtcx.WithPhysicalArch(major, minor),
			nvrtcx.WithOutput(nvrtcx.OutputCUBIN),
		)
	}
	if sp.UseIKET {
		opts = append(opts, nvrtcx.WithHeader("iket.cuh", iket.Header))
	}
	if len(sp.Defines) > 0 {
		opts = append(opts, nvrtcx.WithDefines(sp.Defines...))
	}
	cm, err := nvrtcx.Compile(src, opts...)
	if err != nil {
		return nil, fmt.Errorf("compile %s: %w", sp.File, err)
	}
	return cm.LoadModule(dev)
}

// deviceArena sub-slices buffers from a single cuMemAlloc_v2 allocation so the
// harness itself never triggers repeated-allocation host-cost findings.
type deviceArena struct {
	raw cudamem.Slice[byte]
	off int
}

func newDeviceArena(dev *cuda.Device, totalBytes int) (*deviceArena, error) {
	raw, err := cudamem.Alloc[byte](dev, totalBytes)
	if err != nil {
		raw.Free()
		return nil, err
	}
	return &deviceArena{raw: raw}, nil
}

func (a *deviceArena) allocBytes(n int) cudamem.Slice[byte] {
	a.off = (a.off + 255) &^ 255
	if a.off+n > a.raw.Len() {
		panic(fmt.Sprintf("deviceArena exhausted: need %d at %d (cap %d)", n, a.off, a.raw.Len()))
	}
	s := a.raw.Slice(a.off, a.off+n)
	a.off += n
	return s
}

func (a *deviceArena) allocPtr(nBytes int) driver.DevicePtr {
	return a.allocBytes(nBytes).Ptr()
}

func (a *deviceArena) close() {
	a.raw.Free()
}

type refRunner struct {
	mod *cuda.Module
	fn  *cuda.Kernel
	ptr driver.DevicePtr
}

func newRefRunner(dev *cuda.Device, arena *deviceArena, srcDir string) (*refRunner, error) {
	mod, err := compileKernelModule(dev, srcDir, CaseSpec{File: "k00.cu", Kernel: "k00"})
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("k00")
	if err != nil {
		mod.Close()
		return nil, err
	}
	return &refRunner{mod: mod, fn: fn, ptr: arena.allocPtr(4 * 4 * 262144)}, nil
}

func (r *refRunner) launch(stream driver.Stream) error {
	if r == nil {
		return nil
	}
	n := int32(262144)
	iters := int32(512)
	px := r.ptr
	py := r.ptr
	return r.fn.Launch([3]uint32{232, 1, 1}, [3]uint32{256, 1, 1}, 0, stream, []unsafe.Pointer{
		unsafe.Pointer(&px),
		unsafe.Pointer(&py),
		unsafe.Pointer(&n),
		unsafe.Pointer(&iters),
	})
}

func (r *refRunner) close() {
	if r == nil {
		return
	}
	r.mod.Close()
}

func executeCase(srcDir string, sp CaseSpec, noRef, doWarmup bool, timingOut string) error {
	if err := cuda.Init(); err != nil {
		return fmt.Errorf("cuda init: %w", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return fmt.Errorf("open device 0: %w", err)
	}
	defer dev.Close()

	// Single workspace allocation (1024 MiB) so cuMemAlloc_v2 runs once per process.
	arena, err := newDeviceArena(dev, 1024<<20)
	if err != nil {
		return fmt.Errorf("alloc arena: %w", err)
	}
	defer arena.close()

	var ref *refRunner
	if sp.WithRef && !noRef {
		ref, err = newRefRunner(dev, arena, srcDir)
		if err != nil {
			return err
		}
		defer ref.close()
	}

	var padMod *cuda.Module
	var padFn *cuda.Kernel
	var padStream *cuda.Stream
	var padX, padW, padY driver.DevicePtr
	if sp.PadStream {
		padMod, err = compileKernelModule(dev, srcDir, CaseSpec{File: "n03.cu", Kernel: "n03"})
		if err != nil {
			return err
		}
		defer padMod.Close()
		padFn, err = padMod.Function("n03")
		if err != nil {
			return err
		}
		padStream, err = dev.NewStream()
		if err != nil {
			return err
		}
		defer padStream.Close()
		padX = arena.allocPtr(4096 * 4096 * 4)
		padW = arena.allocPtr(4096 * 4)
		padY = arena.allocPtr(4096 * 4096 * 4)
	}

	launchPad := func() error {
		if !sp.PadStream {
			return nil
		}
		cols4 := int32(1024)
		eps := float32(1e-5)
		px, pw, py := padX, padW, padY
		return padFn.Launch([3]uint32{4096, 1, 1}, [3]uint32{256, 1, 1}, 0, padStream.Raw(), []unsafe.Pointer{
			unsafe.Pointer(&px),
			unsafe.Pointer(&pw),
			unsafe.Pointer(&py),
			unsafe.Pointer(&cols4),
			unsafe.Pointer(&eps),
		})
	}

	var runBody func() error
	var beforeProfilerStop func() error
	var cleanups []func()
	defer func() {
		for i := len(cleanups) - 1; i >= 0; i-- {
			cleanups[i]()
		}
	}()

	switch sp.Kind {
	case kindK01:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		bytesPerArr := sp.P1 * 16
		pa := arena.allocPtr(bytesPerArr)
		pb := arena.allocPtr(bytesPerArr)
		pc := arena.allocPtr(bytesPerArr)
		runBody = func() error {
			a, b, c := pa, pb, pc
			alpha := float32(1.25)
			n4 := int32(sp.P1)
			passes := int32(sp.P2)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&a), unsafe.Pointer(&b), unsafe.Pointer(&c),
				unsafe.Pointer(&alpha), unsafe.Pointer(&n4), unsafe.Pointer(&passes),
			})
		}

	case kindK02:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		ps := arena.allocPtr(sp.P1 * 4)
		pd := arena.allocPtr(sp.P1 * 4)
		runBody = func() error {
			s, d := ps, pd
			n := int32(sp.P1)
			outer := int32(sp.P2)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&s), unsafe.Pointer(&d), unsafe.Pointer(&n), unsafe.Pointer(&outer),
			})
		}

	case kindK03:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		ps := arena.allocPtr(sp.P1 * 4)
		pd := arena.allocPtr(sp.P1 * 4)
		runBody = func() error {
			s, d := ps, pd
			n, chunks, reps := int32(sp.P1), int32(sp.P2), int32(sp.P3)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&s), unsafe.Pointer(&d),
				unsafe.Pointer(&n), unsafe.Pointer(&chunks), unsafe.Pointer(&reps),
			})
		}

	case kindK04:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fa, err := mod.Function("k04a")
		if err != nil {
			return err
		}
		fb, err := mod.Function("k04b")
		if err != nil {
			return err
		}
		fc, err := mod.Function("k04c")
		if err != nil {
			return err
		}
		fd, err := mod.Function("k04d")
		if err != nil {
			return err
		}
		const totalElems = 8 * 1024 * 1024
		px := arena.allocPtr(totalElems * 4)
		py := arena.allocPtr(totalElems * 4)
		call := func(k *cuda.Kernel, g uint32, cnt int32) error {
			x, y := px, py
			return k.Launch([3]uint32{g, 1, 1}, [3]uint32{256, 1, 1}, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&cnt),
			})
		}
		runBody = func() error {
			if sp.P1 == 0 {
				// Fused/batched baseline: 4 large launches of k04a + 4 large launches of k04d (each >> 10 us).
				for range 4 {
					if err := call(fa, 232, 3*2097152); err != nil {
						return err
					}
					if err := call(fd, 232, 2097152); err != nil {
						return err
					}
				}
				return nil
			}
			// 116 CTAs (= 2 * 58 SMs on L4) avoids latency-bound / grid-starvation while keeping each launch < 4 us.
			s := sp.P1
			chainReps := 16 * s
			loopReps := 50 * s
			const microCnt = int32(116 * 256)
			for range chainReps {
				if err := call(fa, 116, microCnt); err != nil {
					return err
				}
				if err := call(fb, 116, microCnt); err != nil {
					return err
				}
				if err := call(fc, 116, microCnt); err != nil {
					return err
				}
			}
			for range loopReps {
				if err := call(fd, 116, microCnt); err != nil {
					return err
				}
			}
			return nil
		}

	case kindK05, kindK07, kindK08, kindK10:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		allocBytes := 68 * 1024 * 1024 * 4
		if sp.Kind == kindK10 {
			allocBytes = 100 * 1024 * 1024 * 4 // 400 MiB > 384 MiB max working set
		}
		ps := arena.allocPtr(allocBytes)
		pd := arena.allocPtr(2 * 1024 * 1024 * 4)
		runBody = func() error {
			s, d := ps, pd
			p1, p2 := int32(sp.P1), int32(sp.P2)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&s), unsafe.Pointer(&d), unsafe.Pointer(&p1), unsafe.Pointer(&p2),
			})
		}

	case kindK06:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		ps := arena.allocPtr(68 * 1024 * 1024 * 4)
		pd := arena.allocPtr(1024 * 1024 * 4)
		runBody = func() error {
			s, d := ps, pd
			mask, step, iters := int32(sp.P1), int32(sp.P2), int32(sp.P3)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&s), unsafe.Pointer(&d),
				unsafe.Pointer(&mask), unsafe.Pointer(&step), unsafe.Pointer(&iters),
			})
		}

	case kindK09:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		ps := arena.allocPtr(262144 * 4)
		pd := arena.allocPtr(262144 * 4)

		iketCfg := iket.Config{
			Grid:             [3]int{int(sp.Grid[0]), int(sp.Grid[1]), int(sp.Grid[2])},
			Block:            [3]int{int(sp.Block[0]), int(sp.Block[1]), int(sp.Block[2])},
			MaxEventsPerWarp: 64,
		}
		hostInit, err := iket.NewBuffer(iketCfg)
		if err != nil {
			return err
		}
		devIKET := arena.allocBytes(len(hostInit))

		runBody = func() error {
			s, d, pi := ps, pd, devIKET.Ptr()
			outer, extra := int32(sp.P1), int32(sp.P2)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&s), unsafe.Pointer(&d), unsafe.Pointer(&pi),
				unsafe.Pointer(&outer), unsafe.Pointer(&extra),
			})
		}
		beforeProfilerStop = func() error {
			outPath := strings.TrimSpace(os.Getenv("CUDAPROFILE_IKET_OUT"))
			if outPath == "" {
				return nil
			}
			rawOut := make([]byte, len(hostInit))
			if err := devIKET.CopyToHost(rawOut); err != nil {
				return err
			}
			names, err := iket.NewNames("s0")
			if err != nil {
				return err
			}
			tr, err := iket.Decode(rawOut, iket.LaunchInfo{
				KernelName: sp.Kernel,
				Grid:       [3]int{int(sp.Grid[0]), int(sp.Grid[1]), int(sp.Grid[2])},
				Block:      [3]int{int(sp.Block[0]), int(sp.Block[1]), int(sp.Block[2])},
				Names:      names.Map(),
			})
			if err != nil {
				return fmt.Errorf("decode iket: %w", err)
			}
			f, err := os.Create(outPath)
			if err != nil {
				return err
			}
			defer f.Close()
			return tr.WriteJSON(f)
		}
		if err := devIKET.CopyFromHost(hostInit); err != nil {
			return err
		}
		if doWarmup {
			if err := runBody(); err != nil {
				return err
			}
			if err := dev.WithContext(driver.CtxSynchronize); err != nil {
				return err
			}
			if err := devIKET.CopyFromHost(hostInit); err != nil {
				return err
			}
		}

	case kindK09N:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		ps := arena.allocPtr(262144 * 4)
		pd := arena.allocPtr(262144 * 4)
		runBody = func() error {
			s, d := ps, pd
			iters := int32(sp.P1)
			return fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
				unsafe.Pointer(&s), unsafe.Pointer(&d), unsafe.Pointer(&iters),
			})
		}

	case kindK11:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		elems := sp.P1 * 4
		ps := arena.allocPtr(elems * 4)
		dstBytes := arena.allocBytes(elems * 4)
		hostWord := make([]byte, 4)
		runBody = func() error {
			s, d := ps, dstBytes.Ptr()
			n4 := int32(sp.P1)
			reps := int32(3)
			for range sp.P2 {
				if err := fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
					unsafe.Pointer(&s), unsafe.Pointer(&d), unsafe.Pointer(&n4), unsafe.Pointer(&reps),
				}); err != nil {
					return err
				}
				if sp.P3 > 0 {
					if err := dstBytes.Slice(0, 4).CopyToHost(hostWord); err != nil {
						return err
					}
					time.Sleep(time.Duration(sp.P3) * time.Microsecond)
				}
			}
			return nil
		}

	case kindNullGEMM:
		eng, err := cublasltx.NewEngine(dev)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { eng.Close() })
		m := sp.P1
		a, err := cudamem.Alloc[uint16](dev, m*m*3)
		if err != nil {
			a.Free()
			return err
		}
		cleanups = append(cleanups, func() { a.Free() })
		sa := a.Slice(0, m*m)
		sb := a.Slice(m*m, 2*m*m)
		sd := a.Slice(2*m*m, 3*m*m)
		runBody = func() error {
			for range sp.P2 {
				if err := eng.MatMulF16(nil, sa, m, m, sb, m, sd); err != nil {
					return err
				}
			}
			return nil
		}

	case kindNullRed:
		var h cublas.Handle
		if err := dev.WithContext(func() error {
			var err error
			h, err = cublas.Create()
			return err
		}); err != nil {
			return fmt.Errorf("cublas create: %w", err)
		}
		cleanups = append(cleanups, func() {
			dev.WithContext(func() error { return h.Close() })
		})
		px := arena.allocPtr(sp.P1 * 4)
		runBody = func() error {
			return dev.WithContext(func() error {
				_, err := h.Sasum(int32(sp.P1), px, 1)
				return err
			})
		}

	case kindNullRMS:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		fn, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		rows := int(sp.Grid[0])
		elems := rows * sp.P1 * 4
		px := arena.allocPtr(elems * 4)
		pw := arena.allocPtr(sp.P1 * 16)
		py := arena.allocPtr(elems * 4)
		runBody = func() error {
			x, w, y := px, pw, py
			cols4 := int32(sp.P1)
			eps := float32(1e-5)
			for range sp.P2 {
				if err := fn.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
					unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&y),
					unsafe.Pointer(&cols4), unsafe.Pointer(&eps),
				}); err != nil {
					return err
				}
			}
			return nil
		}

	case kindInvName:
		mod, err := compileKernelModule(dev, srcDir, sp)
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod.Close() })
		f1, err := mod.Function(sp.Kernel)
		if err != nil {
			return err
		}
		var f2 *cuda.Kernel
		if sp.Kernel2 != "" {
			f2, err = mod.Function(sp.Kernel2)
			if err != nil {
				return err
			}
		}
		px := arena.allocPtr(sp.P1 * 4)
		py := arena.allocPtr(sp.P1 * 4)
		runBody = func() error {
			x, y := px, py
			n := int32(sp.P1)
			for range sp.P2 {
				if err := f1.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
					unsafe.Pointer(&x), unsafe.Pointer(&y), unsafe.Pointer(&n),
				}); err != nil {
					return err
				}
				if f2 != nil {
					if err := f2.Launch(sp.Grid, sp.Block, 0, 0, []unsafe.Pointer{
						unsafe.Pointer(&y), unsafe.Pointer(&x), unsafe.Pointer(&n),
					}); err != nil {
						return err
					}
				}
			}
			return nil
		}

	case kindMultiMode:
		mod4, err := compileKernelModule(dev, srcDir, CaseSpec{File: "k04.cu", Kernel: "k04a"})
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod4.Close() })
		fa, err := mod4.Function("k04a")
		if err != nil {
			return err
		}
		fb, err := mod4.Function("k04b")
		if err != nil {
			return err
		}
		fc, err := mod4.Function("k04c")
		if err != nil {
			return err
		}
		mod6, err := compileKernelModule(dev, srcDir, CaseSpec{File: "k06.cu", Kernel: "k06"})
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod6.Close() })
		f6, err := mod6.Function("k06")
		if err != nil {
			return err
		}
		mod7, err := compileKernelModule(dev, srcDir, CaseSpec{
			File:    "k07.cu",
			Kernel:  "k07",
			Defines: []string{"LIVE_ARR=96", "MIN_BLOCKS=6"},
		})
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { mod7.Close() })
		f7, err := mod7.Function("k07")
		if err != nil {
			return err
		}
		ps := arena.allocPtr(68 * 1024 * 1024 * 4)
		pd := arena.allocPtr(2 * 1024 * 1024 * 4)
		st, err := dev.NewStream()
		if err != nil {
			return err
		}
		cleanups = append(cleanups, func() { st.Close() })

		enqueue := func(s driver.Stream) error {
			srcP, dstP := ps, pd
			cnt := int32(116 * 256)
			for range 20 {
				if err := fa.Launch([3]uint32{116, 1, 1}, [3]uint32{256, 1, 1}, 0, s, []unsafe.Pointer{unsafe.Pointer(&srcP), unsafe.Pointer(&dstP), unsafe.Pointer(&cnt)}); err != nil {
					return err
				}
				if err := fb.Launch([3]uint32{116, 1, 1}, [3]uint32{256, 1, 1}, 0, s, []unsafe.Pointer{unsafe.Pointer(&dstP), unsafe.Pointer(&srcP), unsafe.Pointer(&cnt)}); err != nil {
					return err
				}
				if err := fc.Launch([3]uint32{116, 1, 1}, [3]uint32{256, 1, 1}, 0, s, []unsafe.Pointer{unsafe.Pointer(&srcP), unsafe.Pointer(&dstP), unsafe.Pointer(&cnt)}); err != nil {
					return err
				}
			}
			mask, step, it6 := int32((64*1024*1024)-1), int32(16), int32(1024)
			if err := f6.Launch([3]uint32{232, 1, 1}, [3]uint32{256, 1, 1}, 0, s, []unsafe.Pointer{
				unsafe.Pointer(&srcP), unsafe.Pointer(&dstP), unsafe.Pointer(&mask), unsafe.Pointer(&step), unsafe.Pointer(&it6),
			}); err != nil {
				return err
			}
			n7, it7 := int32(1<<20), int32(512)
			return f7.Launch([3]uint32{232, 1, 1}, [3]uint32{256, 1, 1}, 0, s, []unsafe.Pointer{
				unsafe.Pointer(&srcP), unsafe.Pointer(&dstP), unsafe.Pointer(&n7), unsafe.Pointer(&it7),
			})
		}

		if sp.UseGraph {
			var gExec driver.GraphExec
			if err := dev.WithContext(func() error {
				if err := st.Raw().BeginCapture(driver.StreamCaptureModeGlobal); err != nil {
					return err
				}
				if err := enqueue(st.Raw()); err != nil {
					return err
				}
				g, err := st.Raw().EndCapture()
				if err != nil {
					return err
				}
				defer g.Destroy()
				gExec, err = g.Instantiate(0)
				return err
			}); err != nil {
				return fmt.Errorf("capture graph: %w", err)
			}
			cleanups = append(cleanups, func() {
				dev.WithContext(func() error { return gExec.Close() })
			})
			runBody = func() error {
				return dev.WithContext(func() error {
					return gExec.Launch(st.Raw())
				})
			}
		} else {
			runBody = func() error {
				return enqueue(st.Raw())
			}
		}

	default:
		return fmt.Errorf("unsupported kind %d", sp.Kind)
	}

	if doWarmup {
		if sp.Kind != kindK09 {
			if ref != nil {
				if err := ref.launch(0); err != nil {
					return err
				}
			}
			if err := runBody(); err != nil {
				return err
			}
		} else if ref != nil {
			if err := ref.launch(0); err != nil {
				return err
			}
		}
	}
	if err := dev.WithContext(driver.CtxSynchronize); err != nil {
		return err
	}

	if err := dev.WithContext(driver.ProfilerStart); err != nil {
		return fmt.Errorf("profiler start: %w", err)
	}
	t0 := time.Now()
	if err := launchPad(); err != nil {
		return err
	}
	if ref != nil {
		if err := ref.launch(0); err != nil {
			return err
		}
	}
	if err := runBody(); err != nil {
		return err
	}
	if err := dev.WithContext(driver.CtxSynchronize); err != nil {
		return fmt.Errorf("ctx sync: %w", err)
	}
	wallNs := time.Since(t0).Nanoseconds()
	if beforeProfilerStop != nil {
		if err := beforeProfilerStop(); err != nil {
			return err
		}
	}
	if err := dev.WithContext(driver.ProfilerStop); err != nil {
		return fmt.Errorf("profiler stop: %w", err)
	}

	if timingOut != "" {
		if err := writeJSONFile(timingOut, timingReceipt{ID: sp.ID, WallNs: wallNs}); err != nil {
			return err
		}
	}
	return nil
}
