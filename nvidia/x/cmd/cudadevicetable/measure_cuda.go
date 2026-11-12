package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudammap"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/cudaroofline/streamread"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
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
	major, minor, err := nvrtc.Version()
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
	cm, err := nvrtcx.Compile(streamread.Source+sumSource, nvrtcx.WithName("devicefacts.cu"), nvrtcx.WithPhysicalArch(major, minor), nvrtcx.WithNoCache())
	if err != nil {
		return nil, fmt.Errorf("compile measuring kernels: %w", err)
	}
	m.cubin = cm.CUBIN()
	return m.cubin, nil
}

func (m *cudaMeter) StreamRead(bytes uint64, runs int) (string, []cudadevicetable.ReadPoint, error) {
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
	out := make([]cudadevicetable.ReadPoint, len(pts))
	for i, p := range pts {
		out[i] = readPoint(p)
	}
	return streamread.Method(sw), out, nil
}

func readPoint(p cudaroofline.BandwidthPoint) cudadevicetable.ReadPoint {
	return cudadevicetable.ReadPoint{
		SMs: p.SMs, BytesInFlightPerSM: p.BytesInFlightPerSM, Runs: p.Runs,
		MedianGBps: p.MedianGBps, MinGBps: p.MinGBps, MaxGBps: p.MaxGBps,
	}
}

func (m *cudaMeter) MapProbe(path string, sum uint64, runs int) []mapResult {
	return []mapResult{m.probeRegistered(path, sum, runs), m.probePageable(path, sum, runs)}
}

// mapMethod describes a host-mapping probe that reaches the mapping by how.
func mapMethod(how string, runs int) string {
	return fmt.Sprintf("cudammap.MapReadOnly (mmap PROT_READ, MAP_SHARED) of a file just written, so in the page cache; %s; "+
		"a kernel sums every 32-bit word of the data and the sum is compared with the writer's; then the streamread kernels "+
		"read the data, %d timed launches per geometry after 1 warmup, CUDA events, the geometry with the best median "+
		"reported; source sha256 %x", how, runs, sha256.Sum256([]byte(streamread.Source+sumSource)))
}

// probeRegistered registers the mapping as cudammap does and reads it
// through the device pointer.
func (m *cudaMeter) probeRegistered(path string, sum uint64, runs int) (r mapResult) {
	r.Mode = cudadevicetable.ModeRegistered
	r.Method = mapMethod("cudammap.MappedFile.Register (cuMemHostRegister), read through the device pointer it returns", runs)
	fail := func(stage string, err error) mapResult {
		r.Stage, r.Err = stage, err
		return r
	}
	mf, err := cudammap.MapReadOnly(path)
	if err != nil {
		return fail(cudadevicetable.StageMap, err)
	}
	defer func() {
		// Close unregisters and unmaps. A failure to do so is a failure
		// of the capability, and must not be lost behind a pass.
		if cerr := mf.Close(); cerr != nil && r.Err == nil {
			r.Read = nil
			r.Stage, r.Err = cudadevicetable.StageRegister, cerr
		}
	}()
	if err := mf.Register(m.dev); err != nil {
		if errors.Is(err, cudaerrors.ErrUnsupported) {
			return fail(cudadevicetable.StageGate, err)
		}
		return fail(cudadevicetable.StageRegister, err)
	}
	data, err := mf.DeviceSlice("probe")
	if err != nil {
		return fail(cudadevicetable.StageReadback, err)
	}
	read, err := m.readMapping(driver.DevicePtr(data.Ptr()), uint64(data.Len()), sum, runs)
	if err != nil {
		return fail(cudadevicetable.StageReadback, err)
	}
	r.Read = read
	return r
}

// probePageable registers nothing and reads the mapping through its host
// address. It tries that only on a device whose pageableMemoryAccess
// attribute says a kernel may: on any other, the read would fault the
// context.
func (m *cudaMeter) probePageable(path string, sum uint64, runs int) (r mapResult) {
	r.Mode = cudadevicetable.ModePageable
	r.Method = mapMethod("no registration, read through the mapping's host address", runs)
	fail := func(stage string, err error) mapResult {
		r.Stage, r.Err = stage, err
		return r
	}
	pageable, err := m.dev.Attribute(driver.DevAttrPageableMemoryAccess)
	if err != nil {
		return fail(cudadevicetable.StageGate, fmt.Errorf("query %v: %w", driver.DevAttrPageableMemoryAccess, err))
	}
	if pageable == 0 {
		return fail(cudadevicetable.StageGate, fmt.Errorf("device lacks %v", driver.DevAttrPageableMemoryAccess))
	}
	mf, err := cudammap.MapReadOnly(path)
	if err != nil {
		return fail(cudadevicetable.StageMap, err)
	}
	defer func() {
		if cerr := mf.Close(); cerr != nil && r.Err == nil {
			r.Read = nil
			r.Stage, r.Err = cudadevicetable.StageMap, cerr
		}
	}()
	host, _, err := mf.TensorBytes("probe")
	if err != nil {
		return fail(cudadevicetable.StageMap, err)
	}
	src := driver.DevicePtr(uintptr(unsafe.Pointer(unsafe.SliceData(host))))
	read, err := m.readMapping(src, uint64(len(host)), sum, runs)
	if err != nil {
		return fail(cudadevicetable.StageReadback, err)
	}
	r.Read = read
	return r
}

// readMapping sums the bytes bytes at src from a kernel, compares the sum
// with want, and returns the best streaming-read point over them.
func (m *cudaMeter) readMapping(src driver.DevicePtr, bytes, want uint64, runs int) (*cudadevicetable.ReadPoint, error) {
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

	var best *cudadevicetable.ReadPoint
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
