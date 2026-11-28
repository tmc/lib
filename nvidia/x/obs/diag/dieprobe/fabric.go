package dieprobe

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

var fabricMetrics = []string{
	"lts__t_sectors_srcunit_ltcfabric_op_read.sum",
	"lts__t_sectors_srcunit_ltcfabric_op_write.sum",
}

type fabricArm struct {
	Compute int     `json:"compute_domain"`
	Memory  int     `json:"memory_domain"`
	Kernel  string  `json:"kernel"`
	Reads   float64 `json:"read_sectors"`
	Writes  float64 `json:"write_sectors"`
}

func checkFabric(dev *cuda.Device, bound []lane) (_ []fabricArm, err error) {
	if err := cuptix.CheckNsightPerfCoexistence(); err != nil {
		return nil, err
	}
	chip, err := cuptix.DeviceChipName(uint32(dev.Ordinal()))
	if err != nil {
		return nil, err
	}
	plan, err := cuptix.NewPlan(chip, nil, fabricMetrics, 16<<20)
	if plan != nil {
		defer func() { err = errors.Join(err, plan.Close()) }()
	}
	if err != nil {
		return nil, err
	}
	var arms []fabricArm
	for compute, l := range bound {
		for _, memory := range []int{compute, 1 - compute} {
			for _, kernel := range []string{"chase", "write_latency"} {
				values, err := sampleFabric(dev, l, plan, memory, kernel)
				if err != nil {
					return nil, fmt.Errorf("compute %d memory %d %s: %w", compute, memory, kernel, err)
				}
				if len(values) != 2 || !validSectors(values[0]) || !validSectors(values[1]) {
					return nil, fmt.Errorf("invalid locality fabric sector values")
				}
				arms = append(arms, fabricArm{Compute: compute, Memory: memory, Kernel: kernel, Reads: values[0], Writes: values[1]})
			}
		}
	}
	return arms, nil
}

func validSectors(v float64) bool { return v >= 0 && !math.IsNaN(v) && !math.IsInf(v, 0) }

func sampleFabric(dev *cuda.Device, l lane, plan *cuptix.RangePlan, memory int, kernel string) (values []float64, err error) {
	const bytes = 64 << 10
	buf, err := cuda.AllocLocalized[uint32](dev, memory, bytes/4)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, buf.Close()) }()
	actual, err := buf.LocalityDomain()
	if err != nil {
		return nil, err
	}
	if actual != memory {
		return nil, fmt.Errorf("allocation reports domain %d, want %d", actual, memory)
	}
	err = l.run(func() (err error) {
		out, err := driver.MemAllocBytes(16)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, driver.CtxSynchronize(), out.Free()) }()
		ptr, n := buf.Ptr(), uint32(bytes/32)
		prepare := func() error {
			if err := driver.CtxResetPersistingL2Cache(); err != nil {
				return err
			}
			if err := l.launch("init_ring", uint32(l.sms), 256, unsafe.Pointer(&ptr), unsafe.Pointer(&n)); err != nil {
				return err
			}
			return l.stream.Synchronize()
		}
		run := func() error {
			if err := l.launch(kernel, 1, 1, unsafe.Pointer(&ptr), unsafe.Pointer(&n), unsafe.Pointer(&out)); err != nil {
				return err
			}
			return l.stream.Synchronize()
		}
		values, err = collectFabric(l.context, plan, prepare, run)
		return err
	})
	return values, err
}

// If the native object fails to disable, keep its referenced Go storage
// pinned until this disposable measurement process exits.
var failedFabricPins []*runtime.Pinner

func collectFabric(ctx driver.Context, plan *cuptix.RangePlan, prepare, run func() error) (_ []float64, err error) {
	config, passes := plan.Configuration()
	const maxPasses = 16
	if len(config) == 0 || passes == 0 || passes > maxPasses {
		return nil, fmt.Errorf("invalid fabric pass count %d", passes)
	}
	init := cupti.ProfilerInitializeParams{}
	init.StructSize = uint(unsafe.Offsetof(init.PPriv) + unsafe.Sizeof(init.PPriv))
	if err := cupti.ProfilerInitialize(&init); err != nil {
		return nil, err
	}
	enable := cupti.RangeProfilerEnableParams{Ctx: ctx}
	enable.StructSize = uint(unsafe.Offsetof(enable.PRangeProfilerObject) + unsafe.Sizeof(enable.PRangeProfilerObject))
	err = cupti.RangeProfilerEnable(&enable)
	obj := enable.PRangeProfilerObject
	if obj == 0 {
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("CUPTI returned no range profiler object")
	}
	pin := new(runtime.Pinner)
	defer func() {
		p := cupti.RangeProfilerDisableParams{PRangeProfilerObject: obj}
		p.StructSize = uint(unsafe.Offsetof(p.PRangeProfilerObject) + unsafe.Sizeof(p.PRangeProfilerObject))
		if e := cupti.RangeProfilerDisable(&p); e != nil {
			failedFabricPins = append(failedFabricPins, pin)
			err = errors.Join(err, e)
			return
		}
		pin.Unpin()
	}()
	if err != nil {
		return nil, err
	}
	names := make([]uintptr, len(fabricMetrics))
	for i, name := range fabricMetrics {
		str := append([]byte(name), 0)
		pin.Pin(&str[0])
		names[i] = uintptr(unsafe.Pointer(&str[0]))
	}
	pin.Pin(&names[0])
	const capacity = 2
	size := cupti.RangeProfilerGetCounterDataSizeParams{PRangeProfilerObject: obj, PMetricNames: uintptr(unsafe.Pointer(&names[0])), NumMetrics: uint(len(names)), MaxNumOfRanges: capacity, MaxNumRangeTreeNodes: capacity}
	size.StructSize = uint(unsafe.Offsetof(size.CounterDataSize) + unsafe.Sizeof(size.CounterDataSize))
	if err := cupti.RangeProfilerGetCounterDataSize(&size); err != nil {
		return nil, err
	}
	if size.CounterDataSize == 0 || size.CounterDataSize > 16<<20 {
		return nil, fmt.Errorf("invalid fabric counter image size %d", size.CounterDataSize)
	}
	image := make([]byte, size.CounterDataSize)
	pin.Pin(&image[0])
	pin.Pin(&config[0])
	imagePtr := uintptr(unsafe.Pointer(&image[0]))
	buf := cupti.RangeProfilerCounterDataImageInitializeParams{PRangeProfilerObject: obj, CounterDataSize: size.CounterDataSize, PCounterData: imagePtr}
	buf.StructSize = uint(unsafe.Offsetof(buf.PCounterData) + unsafe.Sizeof(buf.PCounterData))
	if err := cupti.RangeProfilerCounterDataImageInitialize(&buf); err != nil {
		return nil, err
	}
	set := cupti.RangeProfilerSetConfigParams{
		PRangeProfilerObject: obj, ConfigSize: uint(len(config)), PConfig: uintptr(unsafe.Pointer(&config[0])),
		CounterDataImageSize: uint(len(image)), PCounterDataImage: imagePtr,
		Range: cupti.AutoRange, ReplayMode: cupti.UserReplay, MaxRangesPerPass: capacity,
		NumNestingLevels: 1, MinNestingLevel: 1, TargetNestingLevel: 1,
	}
	set.StructSize = uint(unsafe.Offsetof(set.TargetNestingLevel) + unsafe.Sizeof(set.TargetNestingLevel))
	if err := cupti.RangeProfilerSetConfig(&set); err != nil {
		return nil, err
	}
	completed := false
	for range maxPasses {
		if err := prepare(); err != nil {
			return nil, err
		}
		start := cupti.RangeProfilerStartParams{PRangeProfilerObject: obj}
		start.StructSize = uint(unsafe.Offsetof(start.PRangeProfilerObject) + unsafe.Sizeof(start.PRangeProfilerObject))
		if err := cupti.RangeProfilerStart(&start); err != nil {
			return nil, err
		}
		runErr := run()
		stop := cupti.RangeProfilerStopParams{PRangeProfilerObject: obj, IsAllPassSubmitted: 255}
		stop.StructSize = uint(unsafe.Offsetof(stop.IsAllPassSubmitted) + unsafe.Sizeof(stop.IsAllPassSubmitted))
		if err := errors.Join(runErr, cupti.RangeProfilerStop(&stop)); err != nil {
			return nil, err
		}
		switch stop.IsAllPassSubmitted {
		case 1:
			completed = true
		case 0:
		default:
			return nil, fmt.Errorf("CUPTI did not report fabric pass completion")
		}
		if completed {
			break
		}
	}
	if !completed {
		return nil, fmt.Errorf("fabric collection exhausted %d passes", maxPasses)
	}
	decode := cupti.RangeProfilerDecodeDataParams{PRangeProfilerObject: obj}
	decode.StructSize = uint(unsafe.Offsetof(decode.NumOfRangeDropped) + unsafe.Sizeof(decode.NumOfRangeDropped))
	if err := cupti.RangeProfilerDecodeData(&decode); err != nil {
		return nil, err
	}
	if decode.NumOfRangeDropped != 0 {
		return nil, fmt.Errorf("fabric collection dropped %d ranges", decode.NumOfRangeDropped)
	}
	info := cupti.RangeProfilerGetCounterDataInfoParams{PCounterDataImage: imagePtr, CounterDataImageSize: uint(len(image))}
	info.StructSize = uint(unsafe.Offsetof(info.NumTotalRanges) + unsafe.Sizeof(info.NumTotalRanges))
	if err := cupti.RangeProfilerGetCounterDataInfo(&info); err != nil {
		return nil, err
	}
	if info.NumTotalRanges != 1 {
		return nil, fmt.Errorf("fabric collection got %d ranges, want 1", info.NumTotalRanges)
	}
	return plan.Evaluate(image, 0)
}
