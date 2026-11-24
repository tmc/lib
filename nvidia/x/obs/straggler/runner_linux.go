//go:build linux

package straggler

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cublaslt"
)

type puregoBackend struct {
	node   string
	nvmlOK bool
	mu     sync.Mutex
}

// NewPuregoBackend initializes the purego CUDA driver and (best-effort) NVML
// telemetry backend on Linux without cgo.
func NewPuregoBackend(node string) (WorkloadBackend, error) {
	if err := cuda.Init(); err != nil {
		return nil, fmt.Errorf("straggler: cuda init: %w", err)
	}
	if node == "" {
		if h, err := os.Hostname(); err == nil && h != "" {
			node = h
		} else {
			node = "local"
		}
	}
	b := &puregoBackend{node: node}
	if err := nvml.Init(); err == nil {
		b.nvmlOK = true
	}
	return b, nil
}

func (b *puregoBackend) Devices(ctx context.Context) ([]DeviceIdentity, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	devs, err := cuda.Devices()
	if err != nil {
		return nil, fmt.Errorf("straggler: cuda devices: %w", err)
	}
	out := make([]DeviceIdentity, 0, len(devs))
	for _, d := range devs {
		ord := d.Ordinal()
		name, _ := d.Name()
		id := DeviceIdentity{
			Node: b.node,
			GPU:  ord,
			Name: name,
		}
		if b.nvmlOK {
			b.populateNVMLIdentity(&id)
		}
		_ = d.Close()
		out = append(out, id)
	}
	return out, nil
}

func (b *puregoBackend) populateNVMLIdentity(id *DeviceIdentity) {
	dev, err := nvml.NewDeviceByIndex(uint32(id.GPU))
	if err != nil {
		return
	}
	if name, err := dev.Name(); err == nil && name != "" {
		id.Name = name
	}
	if uuid, err := dev.UUID(); err == nil {
		id.UUID = strings.TrimSpace(uuid)
	}
	if serial, err := dev.Serial(); err == nil {
		id.Serial = strings.TrimSpace(serial)
	}
	if pci, err := dev.PciInfo(); err == nil {
		id.PCIBusID = cBytesToString(pci.BusId[:])
	}
}

func (b *puregoBackend) sampleNVML(gpu int) (clockMHz uint32, powerW float64, tempC uint32, throttleMask uint64) {
	if !b.nvmlOK {
		return 0, 0, 0, 0
	}
	dev, err := nvml.NewDeviceByIndex(uint32(gpu))
	if err != nil {
		return 0, 0, 0, 0
	}
	if c, err := dev.ClockInfo(nvml.ClockSm); err == nil {
		clockMHz = c
	}
	if mw, err := dev.PowerUsage(); err == nil {
		powerW = float64(mw) / 1000.0
	}
	if t, err := dev.Temperature(nvml.TemperatureGpu); err == nil {
		tempC = t
	}
	if mask, err := readNVMLThrottleMask(dev); err == nil {
		throttleMask = mask
	}
	return clockMHz, powerW, tempC, throttleMask
}

func readNVMLThrottleMask(dev nvml.Device) (uint64, error) {
	mask, err := dev.CurrentClocksEventReasons()
	if err == nil || !nvml.IsUnsupported(err) {
		return mask, err
	}
	var legacy uint64
	if err2 := dev.CurrentClocksThrottleReasons(&legacy); err2 == nil {
		return legacy, nil
	}
	return 0, err
}

func (b *puregoBackend) openDevice(ordinal int) (*cuda.Device, error) {
	devs, err := cuda.Devices()
	if err != nil {
		return nil, fmt.Errorf("cuda devices: %w", err)
	}
	var target *cuda.Device
	for _, d := range devs {
		if d.Ordinal() == ordinal && target == nil {
			target = d
			continue
		}
		_ = d.Close()
	}
	if target == nil {
		return nil, fmt.Errorf("cuda device %d not found", ordinal)
	}
	return target, nil
}

func (b *puregoBackend) RunWorkload(ctx context.Context, devID DeviceIdentity, workload Workload, cfg RunConfig) (GPURun, error) {
	if cfg.Window <= 0 {
		cfg.Window = DefaultRunConfig().Window
	}
	dev, err := b.openDevice(devID.GPU)
	if err != nil {
		return GPURun{}, err
	}
	defer dev.Close()

	stream, err := dev.NewStream()
	if err != nil {
		return GPURun{}, fmt.Errorf("create stream: %w", err)
	}
	defer stream.Close()

	totalMem, _ := dev.TotalMem()

	var windows []WindowSample
	switch workload {
	case WorkloadStep:
		windows, err = b.runStep(ctx, dev, stream, devID.GPU, totalMem, cfg)
	case WorkloadMatmul:
		windows, err = b.runMatmul(ctx, dev, stream, devID.GPU, totalMem, cfg)
	case WorkloadCopy:
		windows, err = b.runCopy(ctx, dev, stream, devID.GPU, totalMem, cfg)
	case WorkloadStream:
		windows, err = b.runStream(ctx, dev, stream, devID.GPU, totalMem, cfg)
	default:
		return GPURun{}, fmt.Errorf("unsupported workload %q", workload)
	}
	if err != nil {
		return GPURun{}, err
	}
	return GPURun{
		Device:   devID,
		Workload: workload,
		Windows:  windows,
	}, nil
}

func (b *puregoBackend) runStep(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, gpu int, totalMem uint64, cfg RunConfig) ([]WindowSample, error) {
	layers := cfg.Layers
	if layers <= 0 {
		layers = DefaultRunConfig().Layers
	}
	hidden := cfg.Hidden
	if hidden <= 0 {
		hidden = DefaultRunConfig().Hidden
	}
	seqlen := cfg.SeqLen
	if seqlen <= 0 {
		seqlen = DefaultRunConfig().SeqLen
	}
	hidden, seqlen = scaleStepDims(hidden, seqlen, totalMem)

	eng, err := cublaslt.NewEngine(dev)
	if err != nil {
		return nil, fmt.Errorf("cublaslt engine: %w", err)
	}
	defer eng.Close()

	a, err := cuda.Alloc[uint16](dev, seqlen*hidden)
	if err != nil {
		return nil, fmt.Errorf("alloc step A: %w", err)
	}
	defer a.Close()
	w, err := cuda.Alloc[uint16](dev, hidden*hidden)
	if err != nil {
		return nil, fmt.Errorf("alloc step W: %w", err)
	}
	defer w.Close()
	d, err := cuda.Alloc[uint16](dev, seqlen*hidden)
	if err != nil {
		return nil, fmt.Errorf("alloc step D: %w", err)
	}
	defer d.Close()

	// Warmup one layer.
	if err := eng.MatMulRowMajorBF16(stream, a, seqlen, hidden, w, hidden, d); err != nil {
		return nil, fmt.Errorf("step warmup: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("step warmup sync: %w", err)
	}

	flopsPerStep := 2.0 * float64(seqlen) * float64(hidden) * float64(hidden) * float64(layers)
	return b.runWindowed(ctx, gpu, cfg.StepDuration, cfg.Window, func() (float64, float64, error) {
		t0 := time.Now()
		for i := 0; i < layers; i++ {
			if err := eng.MatMulRowMajorBF16(stream, a, seqlen, hidden, w, hidden, d); err != nil {
				return 0, 0, fmt.Errorf("step matmul: %w", err)
			}
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, 0, fmt.Errorf("step sync: %w", err)
		}
		computeDur := time.Since(t0)
		if cfg.IdleGap > 0 {
			timer := time.NewTimer(cfg.IdleGap)
			select {
			case <-ctx.Done():
				timer.Stop()
				return 0, 0, ctx.Err()
			case <-timer.C:
			}
		}
		durMS := float64(computeDur.Nanoseconds()) / 1e6
		tflops := flopsPerStep / computeDur.Seconds() / 1e12
		return durMS, tflops, nil
	})
}

func (b *puregoBackend) runMatmul(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, gpu int, totalMem uint64, cfg RunConfig) ([]WindowSample, error) {
	dim := cfg.MatmulSize
	if dim <= 0 {
		dim = DefaultRunConfig().MatmulSize
	}
	dim = scaleSquareMatmul(dim, totalMem)

	eng, err := cublaslt.NewEngine(dev)
	if err != nil {
		return nil, fmt.Errorf("cublaslt engine: %w", err)
	}
	defer eng.Close()

	a, err := cuda.Alloc[uint16](dev, dim*dim)
	if err != nil {
		return nil, fmt.Errorf("alloc matmul A: %w", err)
	}
	defer a.Close()
	bm, err := cuda.Alloc[uint16](dev, dim*dim)
	if err != nil {
		return nil, fmt.Errorf("alloc matmul B: %w", err)
	}
	defer bm.Close()
	d, err := cuda.Alloc[uint16](dev, dim*dim)
	if err != nil {
		return nil, fmt.Errorf("alloc matmul D: %w", err)
	}
	defer d.Close()

	for i := 0; i < 2; i++ {
		if err := eng.MatMulRowMajorBF16(stream, a, dim, dim, bm, dim, d); err != nil {
			return nil, fmt.Errorf("matmul warmup: %w", err)
		}
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("matmul warmup sync: %w", err)
	}

	flopsPerOp := 2.0 * float64(dim) * float64(dim) * float64(dim)
	return b.runWindowed(ctx, gpu, cfg.MatmulDuration, cfg.Window, func() (float64, float64, error) {
		t0 := time.Now()
		if err := eng.MatMulRowMajorBF16(stream, a, dim, dim, bm, dim, d); err != nil {
			return 0, 0, fmt.Errorf("matmul: %w", err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, 0, fmt.Errorf("matmul sync: %w", err)
		}
		el := time.Since(t0)
		return float64(el.Nanoseconds()) / 1e6, flopsPerOp / el.Seconds() / 1e12, nil
	})
}

func (b *puregoBackend) runCopy(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, gpu int, totalMem uint64, cfg RunConfig) ([]WindowSample, error) {
	nbytes := cfg.CopyBytes
	if nbytes <= 0 {
		nbytes = DefaultRunConfig().CopyBytes
	}
	nbytes = scaleBufferBytes(nbytes, 2, totalMem)

	src, err := cuda.Alloc[byte](dev, int(nbytes))
	if err != nil {
		return nil, fmt.Errorf("alloc copy src: %w", err)
	}
	defer src.Close()
	dst, err := cuda.Alloc[byte](dev, int(nbytes))
	if err != nil {
		return nil, fmt.Errorf("alloc copy dst: %w", err)
	}
	defer dst.Close()

	if err := dst.CopyDeviceToDeviceAsync(src, stream); err != nil {
		return nil, fmt.Errorf("copy warmup: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("copy warmup sync: %w", err)
	}

	trafficBytes := 2.0 * float64(nbytes)
	return b.runWindowed(ctx, gpu, cfg.CopyDuration, cfg.Window, func() (float64, float64, error) {
		t0 := time.Now()
		if err := dst.CopyDeviceToDeviceAsync(src, stream); err != nil {
			return 0, 0, fmt.Errorf("d2d copy: %w", err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, 0, fmt.Errorf("copy sync: %w", err)
		}
		el := time.Since(t0)
		return float64(el.Nanoseconds()) / 1e6, trafficBytes / el.Seconds() / 1e9, nil
	})
}

func (b *puregoBackend) runStream(ctx context.Context, dev *cuda.Device, stream *cuda.Stream, gpu int, totalMem uint64, cfg RunConfig) ([]WindowSample, error) {
	nbytes := cfg.StreamBytes
	if nbytes <= 0 {
		nbytes = DefaultRunConfig().StreamBytes
	}
	nbytes = scaleBufferBytes(nbytes, 3, totalMem)
	nElem := int(nbytes / 4)
	if nElem < 256 {
		nElem = 256
	}

	cm, err := nvrtc.Compile(streamAddKernelSource, nvrtc.WithDeviceArch(dev))
	if err != nil {
		return nil, fmt.Errorf("compile stream kernel: %w", err)
	}
	var ks struct {
		Add *cuda.Kernel `cuda:"straggler_stream_add"`
	}
	mod, err := cm.Bind(dev, &ks)
	if err != nil {
		return nil, fmt.Errorf("bind stream kernel: %w", err)
	}
	defer mod.Close()

	a, err := cuda.Alloc[float32](dev, nElem)
	if err != nil {
		return nil, fmt.Errorf("alloc stream A: %w", err)
	}
	defer a.Close()
	bufB, err := cuda.Alloc[float32](dev, nElem)
	if err != nil {
		return nil, fmt.Errorf("alloc stream B: %w", err)
	}
	defer bufB.Close()
	c, err := cuda.Alloc[float32](dev, nElem)
	if err != nil {
		return nil, fmt.Errorf("alloc stream C: %w", err)
	}
	defer c.Close()

	const blockSize = uint32(256)
	blocks := uint32((nElem + int(blockSize) - 1) / int(blockSize))
	if blocks > 65535 {
		blocks = 65535
	}

	if err := ks.Add.Grid(blocks, 1, 1).Block(blockSize, 1, 1).On(stream).Launch(a, bufB, c, uint64(nElem)); err != nil {
		return nil, fmt.Errorf("stream warmup: %w", err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, fmt.Errorf("stream warmup sync: %w", err)
	}

	trafficBytes := 3.0 * float64(nElem*4)
	return b.runWindowed(ctx, gpu, cfg.StreamDuration, cfg.Window, func() (float64, float64, error) {
		t0 := time.Now()
		if err := ks.Add.Grid(blocks, 1, 1).Block(blockSize, 1, 1).On(stream).Launch(a, bufB, c, uint64(nElem)); err != nil {
			return 0, 0, fmt.Errorf("stream launch: %w", err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			return 0, 0, fmt.Errorf("stream sync: %w", err)
		}
		el := time.Since(t0)
		return float64(el.Nanoseconds()) / 1e6, trafficBytes / el.Seconds() / 1e9, nil
	})
}

func (b *puregoBackend) runWindowed(ctx context.Context, gpu int, totalDur, winDur time.Duration, op func() (durMS, rate float64, err error)) ([]WindowSample, error) {
	deadline := time.Now().Add(totalDur)
	var samples []WindowSample
	winIdx := 0
	for time.Now().Before(deadline) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		winEnd := time.Now().Add(winDur)
		if winEnd.After(deadline) {
			winEnd = deadline
		}
		var sumDur, sumRate float64
		var count int
		for count == 0 || time.Now().Before(winEnd) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			d, r, err := op()
			if err != nil {
				return nil, err
			}
			sumDur += d
			sumRate += r
			count++
		}
		clk, pwr, tmp, mask := b.sampleNVML(gpu)
		samples = append(samples, WindowSample{
			WindowIndex:  winIdx,
			DurationMS:   sumDur / float64(count),
			Rate:         sumRate / float64(count),
			ClockMHz:     clk,
			PowerW:       pwr,
			TempC:        tmp,
			PowerCapped:  mask&ThrottleSwPowerCap != 0,
			ThrottleMask: mask,
		})
		winIdx++
	}
	return samples, nil
}

func scaleSquareMatmul(dim int, totalMem uint64) int {
	if totalMem == 0 {
		return dim
	}
	budget := totalMem / 3
	for dim > 512 && uint64(3)*uint64(dim)*uint64(dim)*2 > budget {
		dim /= 2
	}
	return dim
}

func scaleStepDims(hidden, seqlen int, totalMem uint64) (int, int) {
	if totalMem == 0 {
		return hidden, seqlen
	}
	budget := totalMem / 3
	for hidden > 512 && uint64(2*seqlen*hidden+hidden*hidden)*2 > budget {
		hidden /= 2
	}
	return hidden, seqlen
}

func scaleBufferBytes(nbytes int64, bufs int64, totalMem uint64) int64 {
	if totalMem == 0 {
		return nbytes
	}
	budget := int64(totalMem / 2)
	for nbytes > (16<<20) && nbytes*bufs > budget {
		nbytes /= 2
	}
	return nbytes
}

func cBytesToString(b []byte) string {
	if idx := bytes.IndexByte(b, 0); idx >= 0 {
		b = b[:idx]
	}
	return strings.TrimSpace(string(b))
}
