package devicetablecmd

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/mmap"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/diag/streamread"
)

// sumSource is the kernel the host-mapping probe checks its read with.
// facts_sum_u32 adds the n 32-bit words at src into *out, each thread
// summing a grid-strided share and adding it once.
const sumSource = `
extern "C" __global__ void facts_sum_u32(const unsigned int* __restrict__ src, unsigned long long n, unsigned long long* out) {
	const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
	unsigned long long acc = 0;
	for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
		acc += src[i];
	}
	atomicAdd(out, acc);
}
`

// A cudaMeter measures a live CUDA device. Its methods must be called from
// the goroutine that opened it, which openMeter locks to its thread.
type cudaMeter struct {
	dev   *cuda.Device
	ctx   driver.Context
	sms   int
	cubin []byte // streamread.Source and sumSource; nil until compiled
}

func openMeter(ordinal int) (*cudaMeter, error) {
	runtime.LockOSThread()
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		return nil, fmt.Errorf("open device %d: %w", ordinal, err)
	}
	ctx, err := dev.Raw().PrimaryCtxRetain()
	if err != nil {
		dev.Close()
		return nil, fmt.Errorf("open device %d: %w", ordinal, err)
	}
	if err := ctx.SetCurrent(); err != nil {
		dev.Raw().PrimaryCtxRelease()
		dev.Close()
		return nil, fmt.Errorf("open device %d: %w", ordinal, err)
	}
	return &cudaMeter{dev: dev, ctx: ctx}, nil
}

func (m *cudaMeter) Close() error {
	return errors.Join(m.dev.Raw().PrimaryCtxRelease(), m.dev.Close())
}

func (m *cudaMeter) Identity() (string, int, int, error) {
	name, err := m.dev.Name()
	if err != nil {
		return "", 0, 0, err
	}
	major, minor, err := m.dev.ComputeCapability()
	return name, major, minor, err
}

func (m *cudaMeter) Attribute(a driver.DeviceAttribute) (int, error) {
	v, err := m.dev.Attribute(a)
	if err == nil && a == driver.DevAttrMultiprocessorCount {
		m.sms = v
	}
	return v, err
}

func (m *cudaMeter) Memory() (total, free uint64, err error) {
	if total, err = m.dev.TotalMem(); err != nil {
		return 0, 0, err
	}
	f, _, err := driver.MemGetInfo()
	return total, uint64(f), err
}

func (m *cudaMeter) Versions() (int, string, error) {
	v, err := driver.DriverGetVersion()
	if err != nil {
		return 0, "", err
	}
	major, minor, err := rawnvrtc.Version()
	if err != nil {
		return 0, "", fmt.Errorf("nvrtc version: %w", err)
	}
	return v, fmt.Sprintf("NVRTC %d.%d", major, minor), nil
}

// compile builds the measuring kernels for the device, once.
func (m *cudaMeter) compile() ([]byte, error) {
	if m.cubin != nil {
		return m.cubin, nil
	}
	major, minor, err := m.dev.ComputeCapability()
	if err != nil {
		return nil, err
	}
	cm, err := nvrtc.Compile(streamread.Source+sumSource, nvrtc.WithName("devicefacts.cu"), nvrtc.WithPhysicalArch(major, minor), nvrtc.WithNoCache())
	if err != nil {
		return nil, fmt.Errorf("compile measuring kernels: %w", err)
	}
	m.cubin = cm.CUBIN()
	return m.cubin, nil
}

func (m *cudaMeter) StreamRead(bytes uint64, runs int) (string, []devicetable.ReadPoint, error) {
	cubin, err := m.compile()
	if err != nil {
		return "", nil, err
	}
	sw := streamread.Sweep{BufferBytes: bytes, Runs: runs, Configs: streamread.DefaultConfigs(), SMs: []int{m.sms}}
	pts, err := streamread.Run(m.dev.Raw(), cubin, sw)
	if err != nil {
		return "", nil, err
	}
	if err := m.ctx.SetCurrent(); err != nil {
		return "", nil, err
	}
	out := make([]devicetable.ReadPoint, len(pts))
	for i, p := range pts {
		out[i] = readPoint(p)
	}
	return streamread.Method(sw), out, nil
}

func readPoint(p diag.BandwidthPoint) devicetable.ReadPoint {
	return devicetable.ReadPoint{
		SMs: p.SMs, BytesInFlightPerSM: p.BytesInFlightPerSM, Runs: p.Runs,
		MedianGBps: p.MedianGBps, MinGBps: p.MinGBps, MaxGBps: p.MaxGBps,
	}
}

func (m *cudaMeter) MapProbe(path string, sum uint64, runs int) []mapResult {
	return []mapResult{m.probeRegistered(path, sum, runs), m.probePageable(path, sum, runs)}
}

// mapMethod describes a host-mapping probe that reaches the mapping by how.
func mapMethod(how string, runs int) string {
	return fmt.Sprintf("mmap.MapReadOnly (mmap PROT_READ, MAP_SHARED) of a file just written, so in the page cache; %s; "+
		"a kernel sums every 32-bit word of the data and the sum is compared with the writer's; then the streamread kernels "+
		"read the data, %d timed launches per geometry after 1 warmup, CUDA events, the geometry with the best median "+
		"reported; source sha256 %x", how, runs, sha256.Sum256([]byte(streamread.Source+sumSource)))
}

// probeRegistered registers the mapping as cudammap does and reads it
// through the device pointer.
func (m *cudaMeter) probeRegistered(path string, sum uint64, runs int) (r mapResult) {
	r.Mode = devicetable.ModeRegistered
	r.Method = mapMethod("mmap.MappedFile.Register (cuMemHostRegister), read through the device pointer it returns", runs)
	fail := func(stage string, err error) mapResult {
		r.Stage, r.Err = stage, err
		return r
	}
	mf, err := mmap.MapReadOnly(path)
	if err != nil {
		return fail(devicetable.StageMap, err)
	}
	defer func() {
		// Close unregisters and unmaps. A failure to do so is a failure
		// of the capability, and must not be lost behind a pass.
		if cerr := mf.Close(); cerr != nil && r.Err == nil {
			r.Read = nil
			r.Stage, r.Err = devicetable.StageRegister, cerr
		}
	}()
	if err := mf.Register(m.dev); err != nil {
		if errors.Is(err, cuda.ErrUnsupported) {
			return fail(devicetable.StageGate, err)
		}
		return fail(devicetable.StageRegister, err)
	}
	data, err := mf.DeviceSlice("probe")
	if err != nil {
		return fail(devicetable.StageReadback, err)
	}
	read, err := m.readMapping(driver.DevicePtr(data.Ptr()), uint64(data.Len()), sum, runs)
	if err != nil {
		return fail(devicetable.StageReadback, err)
	}
	r.Read = read
	return r
}

// probePageable registers nothing and reads the mapping through its host
// address. It tries that only on a device whose pageableMemoryAccess
// attribute says a kernel may: on any other, the read would fault the
// context.
func (m *cudaMeter) probePageable(path string, sum uint64, runs int) (r mapResult) {
	r.Mode = devicetable.ModePageable
	r.Method = mapMethod("no registration, read through the mapping's host address", runs)
	fail := func(stage string, err error) mapResult {
		r.Stage, r.Err = stage, err
		return r
	}
	pageable, err := m.dev.Attribute(driver.DevAttrPageableMemoryAccess)
	if err != nil {
		return fail(devicetable.StageGate, fmt.Errorf("query %v: %w", driver.DevAttrPageableMemoryAccess, err))
	}
	if pageable == 0 {
		return fail(devicetable.StageGate, fmt.Errorf("device lacks %v", driver.DevAttrPageableMemoryAccess))
	}
	mf, err := mmap.MapReadOnly(path)
	if err != nil {
		return fail(devicetable.StageMap, err)
	}
	defer func() {
		if cerr := mf.Close(); cerr != nil && r.Err == nil {
			r.Read = nil
			r.Stage, r.Err = devicetable.StageMap, cerr
		}
	}()
	host, _, err := mf.TensorBytes("probe")
	if err != nil {
		return fail(devicetable.StageMap, err)
	}
	src := driver.DevicePtr(uintptr(unsafe.Pointer(unsafe.SliceData(host))))
	read, err := m.readMapping(src, uint64(len(host)), sum, runs)
	if err != nil {
		return fail(devicetable.StageReadback, err)
	}
	r.Read = read
	return r
}

// readMapping sums the bytes bytes at src from a kernel, compares the sum
// with want, and returns the best streaming-read point over them.
func (m *cudaMeter) readMapping(src driver.DevicePtr, bytes, want uint64, runs int) (*devicetable.ReadPoint, error) {
	cubin, err := m.compile()
	if err != nil {
		return nil, err
	}
	if err := m.ctx.SetCurrent(); err != nil {
		return nil, err
	}
	mod, err := driver.ModuleLoadData(cubin)
	if err != nil {
		return nil, fmt.Errorf("load: %w", err)
	}
	defer mod.Close()
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return nil, err
	}
	defer s.Close()
	out, err := driver.MemAllocBytes(8)
	if err != nil {
		return nil, err
	}
	defer out.Free()
	if err := out.CopyFromHost([]uint64{0}); err != nil {
		return nil, err
	}
	fn, err := mod.Function("facts_sum_u32")
	if err != nil {
		return nil, err
	}
	n := bytes / 4
	args := []unsafe.Pointer{unsafe.Pointer(&src), unsafe.Pointer(&n), unsafe.Pointer(&out)}
	if err := fn.LaunchKernel(driver.Dim3{X: uint32(8 * m.sms), Y: 1, Z: 1}, driver.Dim3{X: 256, Y: 1, Z: 1}, 0, s, args); err != nil {
		return nil, fmt.Errorf("launch sum: %w", err)
	}
	if err := s.Synchronize(); err != nil {
		return nil, fmt.Errorf("run sum: %w", err)
	}
	got := make([]uint64, 1)
	if err := out.CopyToHost(got); err != nil {
		return nil, err
	}
	if got[0] != want {
		return nil, fmt.Errorf("a kernel summed the %d mapped bytes to %#x; the file holds %#x", bytes, got[0], want)
	}

	var best *devicetable.ReadPoint
	for _, c := range streamread.DefaultConfigs() {
		p, err := streamread.Time(mod, s, src, out, bytes, m.sms, c, runs)
		if err != nil {
			return nil, err
		}
		if best == nil || p.MedianGBps > best.MedianGBps {
			rp := readPoint(p)
			best = &rp
		}
	}
	return best, nil
}

// clusterSource is the kernel the cluster-size query asks about: it does
// nothing, and declares no cluster dims, so nothing but the device and the
// launch configuration limits the answer.
const clusterSource = `extern "C" __global__ void facts_cluster_probe() {}`

// clusterBlock is the block size, in threads, of the cluster-size query.
const clusterBlock = 32

// clusterGrid returns the grid of the cluster-size query on sms SMs: about
// four blocks per SM, rounded up to a multiple of 16, the largest cluster
// size any device allows, so that every size the device allows divides it.
func clusterGrid(sms int) int {
	return (4*sms + 15) / 16 * 16
}

func (m *cudaMeter) ClusterSizes() (portable, optin int, method string, err error) {
	if m.sms <= 0 {
		return 0, 0, "", errors.New("cluster sizes asked for before the SM count was read")
	}
	major, minor, err := m.dev.ComputeCapability()
	if err != nil {
		return 0, 0, "", err
	}
	cm, err := nvrtc.Compile(clusterSource, nvrtc.WithName("clusterprobe.cu"), nvrtc.WithPhysicalArch(major, minor), nvrtc.WithNoCache())
	if err != nil {
		return 0, 0, "", fmt.Errorf("compile cluster probe: %w", err)
	}
	if err := m.ctx.SetCurrent(); err != nil {
		return 0, 0, "", err
	}
	mod, err := driver.ModuleLoadData(cm.CUBIN())
	if err != nil {
		return 0, 0, "", fmt.Errorf("load cluster probe: %w", err)
	}
	defer mod.Close()
	fn, err := mod.Function("facts_cluster_probe")
	if err != nil {
		return 0, 0, "", err
	}
	grid := clusterGrid(m.sms)
	cfg := &driver.LaunchConfig{
		GridDim:  driver.Dim3{X: uint32(grid), Y: 1, Z: 1},
		BlockDim: driver.Dim3{X: clusterBlock, Y: 1, Z: 1},
	}
	p, err := fn.MaxPotentialClusterSize(cfg)
	if err != nil {
		return 0, 0, "", err
	}
	if err := fn.SetAttribute(driver.FuncAttributeNonPortableClusterSizeAllowed, 1); err != nil {
		return 0, 0, "", fmt.Errorf("allow non-portable cluster sizes: %w", err)
	}
	o, err := fn.MaxPotentialClusterSize(cfg)
	if err != nil {
		return 0, 0, "", err
	}
	method = fmt.Sprintf("cuOccupancyMaxPotentialClusterSize for an empty kernel compiled by NVRTC with no compile-time cluster dims, "+
		"%d-thread blocks, 0 bytes of dynamic shared memory, a %d-block grid on %d SMs", clusterBlock, grid, m.sms)
	return int(p), int(o), method, nil
}

// copyMethod describes timed copies made by call.
func copyMethod(call string, bytes uint64, runs int) string {
	return fmt.Sprintf("%s, %d MiB per copy, on one non-blocking stream, %d timed copies after 1 warmup, each between two CUDA events; "+
		"a rate is bytes over the event interval, and the median, minimum and maximum are kept", call, bytes>>20, runs)
}

func (m *cudaMeter) HostToDevice(bytes uint64, runs int) (string, []float64, error) {
	if err := m.ctx.SetCurrent(); err != nil {
		return "", nil, err
	}
	var host uintptr
	if err := driver.MemHostAlloc(&host, uint(bytes), 0); err != nil {
		return "", nil, fmt.Errorf("pin %d host bytes: %w", bytes, err)
	}
	defer driver.MemFreeHost(host)
	dst, err := driver.MemAllocBytes(uint(bytes))
	if err != nil {
		return "", nil, err
	}
	defer dst.Free()
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return "", nil, err
	}
	defer s.Close()
	src := *(*unsafe.Pointer)(unsafe.Pointer(&host)) // memory the driver owns, not Go
	gbps, err := timeCopies(s, bytes, runs, func() error {
		return dst.CopyFromHostAsyncPtr(src, uint(bytes), s)
	})
	if err != nil {
		return "", nil, err
	}
	return copyMethod("cuMemcpyHtoDAsync from a cuMemHostAlloc (pinned, flags 0) buffer to a cuMemAlloc buffer", bytes, runs), gbps, nil
}

func (m *cudaMeter) PeerCopy(ordinal int, bytes uint64, runs int) (name, method string, gbps []float64, err error) {
	if ordinal == m.dev.Ordinal() {
		return "", "", nil, fmt.Errorf("device %d is the device measured", ordinal)
	}
	dev := m.dev.Raw()
	peer, err := driver.DeviceGet(ordinal)
	if err != nil {
		return "", "", nil, fmt.Errorf("open device %d: %w", ordinal, err)
	}
	if name, err = peer.Name(); err != nil {
		return "", "", nil, err
	}
	name = fmt.Sprintf("%s (device %d)", name, ordinal)
	for _, d := range [][2]driver.Device{{dev, peer}, {peer, dev}} {
		ok, err := d[0].CanAccessPeer(d[1])
		if err != nil {
			return "", "", nil, err
		}
		if ok == 0 {
			return "", "", nil, fmt.Errorf("%w: cuDeviceCanAccessPeer says one of devices %d and %d cannot access the other's memory", errNoPeerAccess, m.dev.Ordinal(), ordinal)
		}
	}
	pctx, err := peer.PrimaryCtxRetain()
	if err != nil {
		return "", "", nil, fmt.Errorf("open device %d: %w", ordinal, err)
	}
	defer func() {
		peer.PrimaryCtxRelease()
		if cerr := m.ctx.SetCurrent(); err == nil {
			err = cerr
		}
	}()

	// Enable access from each context to the other's memory, and undo
	// only what this enabled.
	for _, c := range [][2]driver.Context{{m.ctx, pctx}, {pctx, m.ctx}} {
		from, to := c[0], c[1]
		if err := from.SetCurrent(); err != nil {
			return "", "", nil, err
		}
		switch err := to.EnablePeerAccess(0); {
		case errors.Is(err, driver.ErrPeerAccessAlreadyEnabled):
		case errors.Is(err, driver.ErrPeerAccessUnsupported):
			return "", "", nil, fmt.Errorf("%w: %v", errNoPeerAccess, err)
		case err != nil:
			return "", "", nil, fmt.Errorf("enable peer access: %w", err)
		default:
			defer func() {
				from.SetCurrent()
				to.DisablePeerAccess()
			}()
		}
	}

	if err := pctx.SetCurrent(); err != nil {
		return "", "", nil, err
	}
	dst, err := driver.MemAllocBytes(uint(bytes))
	if err != nil {
		return "", "", nil, fmt.Errorf("allocate on device %d: %w", ordinal, err)
	}
	defer func() {
		pctx.SetCurrent()
		dst.Free()
	}()
	if err := m.ctx.SetCurrent(); err != nil {
		return "", "", nil, err
	}
	src, err := driver.MemAllocBytes(uint(bytes))
	if err != nil {
		return "", "", nil, err
	}
	defer func() {
		m.ctx.SetCurrent()
		src.Free()
	}()
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return "", "", nil, err
	}
	defer func() {
		m.ctx.SetCurrent()
		s.Close()
	}()
	gbps, err = timeCopies(s, bytes, runs, func() error {
		return dst.CopyFromPeerAsync(pctx, src, m.ctx, uint(bytes), s)
	})
	if err != nil {
		return "", "", nil, err
	}
	method = copyMethod(fmt.Sprintf("cuMemcpyPeerAsync from a cuMemAlloc buffer on device %d to one on device %d, peer access enabled both ways", m.dev.Ordinal(), ordinal), bytes, runs)
	return name, method, gbps, nil
}

// timeCopies times runs calls of enqueue, each enqueueing a copy of bytes
// bytes on s, after one warmup copy that is not counted, and returns each
// copy's rate in GB/s. The current context must own s.
func timeCopies(s driver.Stream, bytes uint64, runs int, enqueue func() error) ([]float64, error) {
	start, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return nil, err
	}
	defer start.Close()
	stop, err := driver.NewEvent(driver.EventDefault)
	if err != nil {
		return nil, err
	}
	defer stop.Close()
	gbps := make([]float64, 0, runs)
	for i := -1; i < runs; i++ { // i == -1 is the warmup
		if err := start.Record(s); err != nil {
			return nil, err
		}
		if err := enqueue(); err != nil {
			return nil, fmt.Errorf("copy: %w", err)
		}
		if err := stop.Record(s); err != nil {
			return nil, err
		}
		if err := stop.Synchronize(); err != nil {
			return nil, fmt.Errorf("copy: %w", err)
		}
		ms, err := start.ElapsedTime(stop)
		if err != nil {
			return nil, err
		}
		if !(ms > 0) {
			return nil, fmt.Errorf("copy %d of %d bytes timed at %v ms", i, bytes, ms)
		}
		if i >= 0 {
			gbps = append(gbps, float64(bytes)/(float64(ms)*1e6))
		}
	}
	return gbps, nil
}
