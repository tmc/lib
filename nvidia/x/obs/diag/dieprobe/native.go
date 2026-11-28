package dieprobe

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	compile "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

type lane struct {
	context driver.Context
	stream  driver.Stream
	module  driver.Module
	sms     int
}

func (l lane) run(fn func() error) (err error) {
	if err := l.context.PushCurrent(); err != nil {
		return err
	}
	defer func() {
		_, pop := driver.CtxPopCurrent()
		err = errors.Join(err, pop)
	}()
	return fn()
}

func (l lane) launch(name string, grid, block uint32, args ...unsafe.Pointer) error {
	f, err := l.module.Function(name)
	if err != nil {
		return err
	}
	return f.LaunchKernel(driver.Dim3{X: grid, Y: 1, Z: 1}, driver.Dim3{X: block, Y: 1, Z: 1}, 0, l.stream, args)
}

func readDomainCount(dev devicetable.AttributeReader) (count int, reported bool, err error) {
	n, err := dev.Attribute(driver.DevAttrLocalityDomainCount)
	switch {
	case errors.Is(err, driver.ErrInvalidValue), errors.Is(err, driver.ErrNotSupported):
		return 0, false, nil
	case err != nil:
		return 0, false, fmt.Errorf("read CUDA locality domain count: %w", err)
	case n < 0 || n > 2:
		return 0, false, fmt.Errorf("unsupported CUDA locality domain count %d", n)
	}
	return int(n), true, nil
}

func (l lane) topology(allowed int, shared uint32) ([]map[uint32]bool, error) {
	found := make([]map[uint32]bool, allowed)
	for d := range found {
		found[d] = map[uint32]bool{}
	}
	err := l.run(func() (err error) {
		ptr, err := driver.MemAllocBytes(uint(l.sms) * 8)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, ptr.Free()) }()
		f, err := l.module.Function("topology")
		if err != nil {
			return err
		}
		if err := f.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, int32(shared)); err != nil {
			return err
		}
		out := make([]uint32, 2*l.sms)
		for range 16 {
			if err := f.LaunchKernel(driver.Dim3{X: uint32(l.sms), Y: 1, Z: 1}, driver.Dim3{X: 128, Y: 1, Z: 1}, shared, l.stream, []unsafe.Pointer{unsafe.Pointer(&ptr)}); err != nil {
				return err
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			if err := ptr.CopyToHost(out); err != nil {
				return err
			}
			for i := 0; i < len(out); i += 2 {
				if int(out[i+1]) >= len(found) {
					return fmt.Errorf("SM %d reported unexpected domain %d", out[i], out[i+1])
				}
				found[out[i+1]][out[i]] = true
			}
			var n int
			for _, ids := range found {
				n += len(ids)
			}
			if n >= l.sms {
				if n != l.sms {
					return fmt.Errorf("topology observed %d SMs, expected %d", n, l.sms)
				}
				return nil
			}
		}
		return fmt.Errorf("topology did not observe all %d SMs", l.sms)
	})
	return found, err
}

func sortedIDs(groups []map[uint32]bool) [][]uint32 {
	ids := make([][]uint32, len(groups))
	for d, group := range groups {
		for id := range group {
			ids[d] = append(ids[d], id)
		}
		slices.Sort(ids[d])
	}
	return ids
}

func runNative(commit string, process int) (_ receipt, err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return receipt{}, err
	}
	defer func() { err = errors.Join(err, dev.Close()) }()
	count, err := driver.DeviceGetCount()
	if err != nil {
		return receipt{}, err
	}
	if count != 1 {
		return receipt{}, fmt.Errorf("select exactly one visible CUDA device")
	}
	uuid, err := dev.Raw().Uuid()
	if err != nil {
		return receipt{}, err
	}
	name, err := dev.Name()
	if err != nil {
		return receipt{}, err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return receipt{}, err
	}
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		return receipt{}, err
	}
	version, err := driver.DriverGetVersion()
	if err != nil {
		return receipt{}, err
	}
	a, b, err := nvrtc.Version()
	if err != nil {
		return receipt{}, err
	}
	domainCount, reported, err := readDomainCount(dev.Raw())
	if err != nil {
		return receipt{}, err
	}
	count = max(domainCount, 1)
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	r := receipt{Version: 1, DeviceUUID: fmt.Sprintf("%x", uuid.Bytes), Device: devicetable.Identity{Name: name, Architecture: arch, ComputeCapability: fmt.Sprintf("%d.%d", major, minor)},
		Conditions: devicetable.Conditions{Date: time.Now().UTC(), Commit: commit, Tool: "dieprobe", CUDADriver: version, Compiler: fmt.Sprintf("NVRTC %d.%d", a, b), Platform: runtime.GOOS + "/" + runtime.GOARCH}, DomainCount: domainCount, DomainCountReported: reported}
	src := kernels
	opt := compile.WithPhysicalArch(major, minor)
	if count == 2 {
		if a < 13 || a == 13 && b < 5 {
			return receipt{}, fmt.Errorf("two-domain probe needs NVRTC 13.5 or later")
		}
		opt = compile.WithPhysicalArchTarget(arch + "a")
		src = "#define CUDAMEGA_REQUIRE_LOCALITY_REGISTERS\n#define DIEPROBE_DOMAINS\n" + mega.LocalityDomainSource + src
	}
	code, err := compile.Compile(src, opt, compile.WithNoCache())
	if err != nil {
		return receipt{}, err
	}
	primary, err := dev.PrimaryContext()
	if err != nil {
		return receipt{}, err
	}
	unbound := lane{context: primary.Raw(), sms: sms}
	load := func(l *lane) error {
		return l.run(func() error {
			module, err := driver.ModuleLoadData(code.CUBIN())
			l.module = module
			return err
		})
	}
	if err := load(&unbound); err != nil {
		return receipt{}, err
	}
	defer func() { err = errors.Join(err, unbound.run(unbound.module.Close)) }()
	sharedPerSM, err := dev.Attribute(driver.DevAttrMaxSharedMemoryPerMultiprocessor)
	if err != nil {
		return receipt{}, err
	}
	shared := uint32(sharedPerSM/2 + 256)
	full, err := unbound.topology(count, shared)
	if err != nil {
		return receipt{}, err
	}
	r.SMs = sortedIDs(full)
	if count == 1 {
		r.FabricStatus = fabricStatus(r)
		return smokeReceipt(r)
	}
	specs := []graph.DomainSpec{{Domain: 0, Supplemental: true}, {Domain: 1, Supplemental: true}}
	part, err := graph.OpenDomains(dev.Raw(), specs)
	if err != nil {
		return receipt{}, err
	}
	defer func() { err = errors.Join(err, part.Close()) }()
	bound := make([]lane, count)
	r.GreenSMs = make([][]uint32, count)
	for i := range bound {
		l := &bound[i]
		l.context, err = driver.CtxFromGreenCtx(part.GreenCtx(i))
		if err != nil {
			return receipt{}, err
		}
		l.stream = part.Stream(i)
		l.sms = part.Plan.Partitions[i].SMs
		if l.sms <= 0 {
			return receipt{}, fmt.Errorf("domain %d has no green SMs", i)
		}
		if err := load(l); err != nil {
			return receipt{}, err
		}
		defer func() { err = errors.Join(err, l.run(l.module.Close)) }()
		found, err := l.topology(count, shared)
		if err != nil {
			return receipt{}, err
		}
		for id := range found[i] {
			if !full[i][id] {
				return receipt{}, fmt.Errorf("domain %d observed unexpected SM %d", i, id)
			}
		}
		if len(found[i]) != l.sms || len(found[1-i]) != 0 {
			return receipt{}, fmt.Errorf("green partition %d escaped its domain", i)
		}
		r.GreenSMs[i] = sortedIDs(found)[i]
	}
	for d := range bound {
		if err := measureDomain(dev, unbound, bound[d], d, process, &r); err != nil {
			return receipt{}, fmt.Errorf("domain %d: %w", d, err)
		}
	}
	arms, fabricErr := checkFabric(dev, bound)
	if fabricErr != nil {
		r.FabricStatus = "unavailable: " + fabricErr.Error()
	} else {
		r.Fabric = [][]fabricArm{arms}
	}
	return r, nil
}

func measureDomain(dev *cuda.Device, unbound, bound lane, domain, process int, r *receipt) error {
	for _, workload := range []struct {
		kernel, unit string
		sizes        []int
	}{
		{"chase", "ns/access", []int{64 << 10, 1 << 20, 8 << 20, 32 << 20, 128 << 20, 256 << 20}},
		{"write_latency", "ns/store+fence", []int{64 << 10, 256 << 20}},
		{"stream_read", "GB/s", []int{8 << 20, 256 << 20}},
		{"stream_write", "GB/s", []int{64 << 10, 8 << 20, 256 << 20}},
	} {
		for _, bytes := range workload.sizes {
			rows := make([]measurement, 4)
			for arm, layout := range []string{"same-die", "same-die-null", "cross-die", "interleaved"} {
				rows[arm] = measurement{Workload: workload.kernel, Layout: fmt.Sprintf("domain-%d/%s", domain, layout), Bytes: bytes, Unit: workload.unit}
			}
			for _, arm := range armOrder(process) {
				memory := domain
				if arm == 2 {
					memory = 1 - domain
				}
				if arm == 3 {
					memory = cuda.NotLocalized
				}
				v, err := measureMemory(dev, bound, memory, bytes, workload.kernel)
				if err != nil {
					return fmt.Errorf("%s %s %d bytes: %w", workload.kernel, rows[arm].Layout, bytes, err)
				}
				rows[arm].Samples = append(rows[arm].Samples, v)
			}
			r.Measurements = append(r.Measurements, rows...)
		}
	}
	if err := measureCollective(dev, unbound, bound, domain, process, r); err != nil {
		return err
	}
	return measureAllocations(dev, domain, process, r)
}

func measureMemory(dev *cuda.Device, where lane, domain, bytes int, kernel string) (v float64, err error) {
	n := uint32(bytes / 4)
	var buf cuda.Slice[uint32]
	if domain == cuda.NotLocalized {
		buf, err = cuda.Alloc[uint32](dev, int(n))
	} else {
		buf, err = cuda.AllocLocalized[uint32](dev, domain, int(n))
	}
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, buf.Close()) }()
	got, err := buf.LocalityDomain()
	if err != nil {
		return 0, err
	}
	if got != domain {
		return 0, fmt.Errorf("allocation reports domain %d, want %d", got, domain)
	}
	ptr := buf.Ptr()
	err = where.run(func() (err error) {
		if err := driver.CtxResetPersistingL2Cache(); err != nil {
			return err
		}
		out, err := driver.MemAllocBytes(uint(8 * max(where.sms*4, 2)))
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, driver.CtxSynchronize(), out.Free()) }()
		grid, block := uint32(where.sms*4), uint32(256)
		switch kernel {
		case "chase", "write_latency":
			n /= 8
			if err := where.launch("init_ring", grid, block, unsafe.Pointer(&ptr), unsafe.Pointer(&n)); err != nil {
				return err
			}
			grid, block = 1, 1
		default:
			if err := where.launch("stream_write", grid, block, unsafe.Pointer(&ptr), unsafe.Pointer(&n), unsafe.Pointer(&out)); err != nil {
				return err
			}
		}
		launch := func() error {
			return where.launch(kernel, grid, block, unsafe.Pointer(&ptr), unsafe.Pointer(&n), unsafe.Pointer(&out))
		}
		if grid == 1 {
			if err := launch(); err != nil {
				return err
			}
			if err := driver.CtxSynchronize(); err != nil {
				return err
			}
			var sample [2]uint64
			if err := out.CopyToHost(sample[:]); err != nil {
				return err
			}
			steps := max(n, uint32(4096))
			if kernel == "chase" {
				if want := uint64((steps * 4099) & (n - 1)); sample[1] != want {
					return fmt.Errorf("pointer chase ended at %d, want %d", sample[1], want)
				}
			}
			v = float64(sample[0]) / float64(steps)
			return nil
		}
		ns, err := timeKernels(where.stream, 8, launch)
		v = float64(bytes*8) / ns
		return err
	})
	return v, err
}

func timeKernels(stream driver.Stream, repeats int, run func() error) (ns float64, err error) {
	start, err := driver.NewEvent(0)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, start.Close()) }()
	stop, err := driver.NewEvent(0)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, stop.Close()) }()
	if err := start.Record(stream); err != nil {
		return 0, err
	}
	for range repeats {
		if err := run(); err != nil {
			return 0, err
		}
	}
	if err := stop.Record(stream); err != nil {
		return 0, err
	}
	if err := stop.Synchronize(); err != nil {
		return 0, err
	}
	ms, err := start.ElapsedTime(stop)
	if err != nil {
		return 0, err
	}
	if ms <= 0 {
		return 0, fmt.Errorf("CUDA events reported nonpositive duration")
	}
	return float64(ms) * 1e6, nil
}

func measureCollective(dev *cuda.Device, unbound, bound lane, domain, process int, r *receipt) (err error) {
	n := uint32(bound.sms * 256)
	input, err := cuda.Alloc[uint32](dev, int(n))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, input.Close()) }()
	if err := input.CopyFromHost(make([]uint32, n)); err != nil {
		return err
	}
	ptr := input.Ptr()
	rows := []measurement{
		{Workload: "collective", Layout: fmt.Sprintf("domain-%d/unbound", domain), Bytes: int(n) * 4, Unit: "ns/launch"},
		{Workload: "collective", Layout: fmt.Sprintf("domain-%d/compute-bound", domain), Bytes: int(n) * 4, Unit: "ns/launch"},
	}
	for _, i := range armOrder(process)[:4] {
		if err := dev.WithContext(func() error { return ptr.MemsetD32(0, 1) }); err != nil {
			return err
		}
		where := unbound
		if i == 1 {
			where = bound
		}
		err := where.run(func() (err error) {
			if err := driver.CtxResetPersistingL2Cache(); err != nil {
				return err
			}
			out, err := driver.MemAllocBytes(uint(n) * 8)
			if err != nil {
				return err
			}
			defer func() { err = errors.Join(err, driver.CtxSynchronize(), out.Free()) }()
			ns, err := timeKernels(where.stream, 8, func() error {
				return where.launch("collective", n/256, 256, unsafe.Pointer(&ptr), unsafe.Pointer(&n), unsafe.Pointer(&out))
			})
			rows[i].Samples = append(rows[i].Samples, ns/8)
			return err
		})
		if err != nil {
			return err
		}
	}
	r.Measurements = append(r.Measurements, rows...)
	return nil
}

func measureAllocations(dev *cuda.Device, domain, process int, r *receipt) (err error) {
	stream, err := dev.NewStream()
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, stream.Close()) }()
	pool, err := cuda.NewLocalizedPool(dev, domain)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, pool.Close()) }()
	pooled, err := pool.LocalityDomain()
	if err != nil {
		return err
	}
	if pooled != domain {
		return fmt.Errorf("pool reports domain %d, want %d", pooled, domain)
	}
	for _, bytes := range []int{2 << 20, 32 << 20, 256 << 20, 1 << 30} {
		rows := []measurement{
			{Workload: "allocate-and-release", Layout: fmt.Sprintf("domain-%d/device-vmm", domain), Bytes: bytes, Unit: "ns"},
			{Workload: "allocate-and-release", Layout: fmt.Sprintf("domain-%d/localized-vmm", domain), Bytes: bytes, Unit: "ns"},
			{Workload: "allocate-and-release", Layout: fmt.Sprintf("domain-%d/warm-pool", domain), Bytes: bytes, Unit: "ns"},
		}
		poolAlloc := func() error {
			s, err := cuda.AllocFromPool[byte](pool, stream, bytes)
			if err != nil {
				return err
			}
			if err := s.FreeAsync(stream); err != nil {
				return err
			}
			return nil
		}
		for _, arm := range armOrder(process)[:8] {
			if arm == 2 {
				// Prime the same stream. Synchronization after freeing could
				// return the cached backing to the driver before the sample.
				if err := poolAlloc(); err != nil {
					return err
				}
			}
			start := time.Now()
			switch arm {
			case 0:
				err = dev.WithContext(func() error {
					prop := driver.MemAllocationProp{Type: driver.MemAllocationTypePinned, Location: driver.MemLocation{Type: driver.MemLocationTypeDevice, Id: int32(dev.Ordinal())}}
					g, err := driver.MemGetAllocationGranularity(&prop, driver.MemAllocGranularityMinimum)
					if err != nil {
						return err
					}
					h, err := driver.MemCreate((uint(bytes)+g-1)/g*g, &prop, 0)
					if err != nil {
						return err
					}
					return driver.MemRelease(h)
				})
			case 1:
				s, e := cuda.AllocLocalized[byte](dev, domain, bytes)
				err = e
				if err == nil {
					err = s.Close()
				}
			case 2:
				err = poolAlloc()
				if err == nil {
					err = stream.Synchronize(context.Background())
				}
			}
			if err != nil {
				return err
			}
			rows[arm].Samples = append(rows[arm].Samples, float64(time.Since(start).Nanoseconds()))
		}
		r.Measurements = append(r.Measurements, rows...)
	}
	return nil
}
