//go:build linux && (amd64 || arm64)

package bpfprobe

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"unsafe"

	"github.com/tmc/lib/ebpfhost/bpfload"
)

func disablePerf(file *os.File) error {
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, file.Fd(), 0x2401, 0)
	if errno != 0 {
		return fmt.Errorf("bpf probe: disable: %w", errno)
	}
	return nil
}

func outputMaps(p *Probe) (int, int, []*os.File, error) {
	var files []*os.File
	for i, keySize := range []uint32{40, 32} {
		o, err := bpfload.CreateMap(bpfload.MapSpec{Type: 1, KeySize: keySize, ValueSize: 8, MaxEntries: 4096, Name: fmt.Sprintf("lib_output_%d", i)})
		if err != nil {
			for _, f := range files {
				f.Close()
			}
			return -1, -1, nil, err
		}
		p.extras = append(p.extras, o)
		f, err := o.File()
		if err != nil {
			for _, f := range files {
				f.Close()
			}
			return -1, -1, nil, err
		}
		files = append(files, f)
	}
	return int(files[0].Fd()), int(files[1].Fd()), files, nil
}

func stackMap(p *Probe) (int, *os.File, error) {
	o, err := bpfload.CreateStackMap(1024, 8)
	if err != nil {
		return -1, nil, err
	}
	p.stacks = o
	file, err := o.File()
	if err != nil {
		return -1, nil, err
	}
	return int(file.Fd()), file, nil
}

// AttachGroup creates one kernel ring for all configured attachments.
func AttachGroup(configs []Config) (_ *Group, err error) {
	if len(configs) == 0 || len(configs) > 256 {
		return nil, errors.New("bpf probe: attachment count outside 1..256")
	}
	validated := make([]Config, len(configs))
	for i, c := range configs {
		validated[i], err = validateConfig(c)
		if err != nil {
			return nil, err
		}
		if validated[i].Capacity != validated[0].Capacity {
			return nil, errors.New("bpf probe: inconsistent group ring capacity")
		}
	}
	processGeneration := false
	for _, c := range validated {
		processGeneration = processGeneration || c.ProcessGeneration
	}
	layout, err := taskGenerationLayoutWithProcess(processGeneration)
	if err != nil {
		return nil, err
	}
	for i := range validated {
		validated[i].generationOffset = layout.start
		validated[i].processLeaderOffset = layout.leader
		validated[i].execOffset = layout.exec
		validated[i].execSize = layout.execSize
	}
	g := &Group{capacity: validated[0].Capacity, Probe: &Probe{KernelBTFHash: layout.hash, TaskStartOffset: layout.start, TaskGroupLeaderOffset: layout.leader, TaskExecOffset: layout.exec, TaskExecSize: layout.execSize}}
	defer func() {
		if err != nil {
			err = errors.Join(err, g.Close())
		}
	}()
	g.events, err = bpfload.CreateRingMap(validated[0].Capacity)
	if err != nil {
		return nil, err
	}
	g.counts, err = bpfload.CreateMap(bpfload.MapSpec{Type: 2, KeySize: 4, ValueSize: 8, MaxEntries: identityCounterSize(processGeneration), Name: "lib_probe_count"})
	if err != nil {
		return nil, err
	}
	events, err := g.events.File()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, events.Close()) }()
	counts, err := g.counts.File()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, counts.Close()) }()
	g.ring, err = OpenRing(int(events.Fd()), uint32(validated[0].Capacity))
	if err != nil {
		return nil, err
	}
	stackFD := -1
	outputFD, depthFD := -1, -1
	for _, c := range validated {
		if usesOutputMaps(c) {
			var files []*os.File
			outputFD, depthFD, files, err = outputMaps(g.Probe)
			if err != nil {
				return nil, err
			}
			for _, f := range files {
				defer func() { err = errors.Join(err, f.Close()) }()
			}
			break
		}
	}
	for _, c := range validated {
		if c.UserStack {
			var file *os.File
			stackFD, file, err = stackMap(g.Probe)
			if err != nil {
				return nil, err
			}
			defer func() { err = errors.Join(err, file.Close()) }()
			break
		}
	}
	for _, c := range validated {
		p := &Probe{}
		g.probes = append(g.probes, p)
		if err = attachTo(c, p, int(events.Fd()), int(counts.Fd()), outputFD, depthFD, stackFD); err != nil {
			return nil, err
		}
	}
	return g, nil
}

// attachGroupMember borrows duplicate descriptors for existing maps. The new
// probe owns only its program and perf attachment, never the shared maps/ring.
func attachGroupMember(g *Group, c Config, p *Probe) (err error) {
	var files []*os.File
	defer func() {
		for _, f := range files {
			err = errors.Join(err, f.Close())
		}
	}()
	borrow := func(o *bpfload.Object) (int, error) {
		if o == nil {
			return -1, errors.New("bpf probe: missing group map")
		}
		f, e := o.File()
		if e != nil {
			return -1, e
		}
		files = append(files, f)
		return int(f.Fd()), nil
	}
	ring, err := borrow(g.events)
	if err != nil {
		return err
	}
	counts, err := borrow(g.counts)
	if err != nil {
		return err
	}
	stack, output, depth := -1, -1, -1
	if c.UserStack {
		stack, err = borrow(g.stacks)
		if err != nil {
			return err
		}
	}
	if usesOutputMaps(c) {
		if len(g.extras) != 2 {
			return errors.New("bpf probe: missing group output maps")
		}
		output, err = borrow(g.extras[0])
		if err != nil {
			return err
		}
		depth, err = borrow(g.extras[1])
		if err != nil {
			return err
		}
	}
	return attachTo(c, p, ring, counts, output, depth, stack)
}

// Attach loads and attaches an upstream Linux BPF uprobe on amd64 or arm64. It does
// not modify tracefs, attach GPU driver policies, or retry kernel refusals.
func Attach(config Config) (_ *Probe, err error) {
	c, err := validateConfig(config)
	if err != nil {
		return nil, err
	}
	layout, err := taskGenerationLayoutWithProcess(c.ProcessGeneration)
	if err != nil {
		return nil, err
	}
	c.generationOffset = layout.start
	c.processLeaderOffset = layout.leader
	c.execOffset = layout.exec
	c.execSize = layout.execSize
	p := &Probe{KernelBTFHash: layout.hash, TaskStartOffset: layout.start, TaskGroupLeaderOffset: layout.leader, TaskExecOffset: layout.exec, TaskExecSize: layout.execSize}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.Close())
		}
	}()
	p.events, err = bpfload.CreateRingMap(c.Capacity)
	if err != nil {
		return nil, err
	}
	p.counts, err = bpfload.CreateMap(bpfload.MapSpec{Type: 2, KeySize: 4, ValueSize: 8, MaxEntries: identityCounterSize(c.ProcessGeneration), Name: "lib_probe_count"})
	if err != nil {
		return nil, err
	}
	events, err := p.events.File()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, events.Close()) }()
	counts, err := p.counts.File()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, counts.Close()) }()
	p.ring, err = OpenRing(int(events.Fd()), uint32(c.Capacity))
	if err != nil {
		return nil, err
	}
	outputFD, depthFD := -1, -1
	if usesOutputMaps(c) {
		var files []*os.File
		outputFD, depthFD, files, err = outputMaps(p)
		if err != nil {
			return nil, err
		}
		for _, f := range files {
			defer func() { err = errors.Join(err, f.Close()) }()
		}
	}
	stackFD := -1
	if c.UserStack {
		var file *os.File
		stackFD, file, err = stackMap(p)
		if err != nil {
			return nil, err
		}
		defer func() { err = errors.Join(err, file.Close()) }()
	}
	if err = attachTo(c, p, int(events.Fd()), int(counts.Fd()), outputFD, depthFD, stackFD); err != nil {
		return nil, err
	}
	return p, nil
}

func attachTo(c Config, p *Probe, ringFD, countFD, outputFD, depthFD, stackFD int) error {
	return attachAt(c, p, ringFD, countFD, outputFD, depthFD, stackFD, c.PID, -1)
}

func attachAt(c Config, p *Probe, ringFD, countFD, outputFD, depthFD, stackFD, pid, cpu int) (err error) {
	if cpu >= 0 {
		c.cpuFilter, c.cpu = true, uint32(cpu)
	}
	p.program, _, err = bpfload.Load(bpfload.ProgramSpec{Type: 2, Instructions: programConfig(c, ringFD, countFD, outputFD, depthFD, stackFD)})
	if err != nil {
		return err
	}
	programFile, err := p.program.File()
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, programFile.Close()) }()
	raw, err := os.ReadFile("/sys/bus/event_source/devices/uprobe/type")
	if err != nil {
		return fmt.Errorf("bpf probe: uprobe pmu: %w", err)
	}
	pmu, err := strconv.ParseUint(strings.TrimSpace(string(raw)), 10, 32)
	if err != nil {
		return fmt.Errorf("bpf probe: uprobe pmu type: %w", err)
	}
	configBits := uint64(0)
	if c.Return {
		raw, err = os.ReadFile("/sys/bus/event_source/devices/uprobe/format/retprobe")
		if err != nil {
			return err
		}
		s := strings.TrimSpace(string(raw))
		if !strings.HasPrefix(s, "config:") {
			return fmt.Errorf("bpf probe: unsupported retprobe format %q", s)
		}
		bit, e := strconv.ParseUint(strings.TrimPrefix(s, "config:"), 10, 6)
		if e != nil {
			return e
		}
		configBits = 1 << bit
	}
	path, err := syscall.ByteSliceFromString(c.Path)
	if err != nil {
		return err
	}
	// perf_event_attr through config2; bit zero is disabled. The attribute
	// stays disabled until SET_BPF succeeds, so setup cannot silently lose events.
	attr := struct {
		Type, Size                                         uint32
		Config, SamplePeriod, SampleType, ReadFormat, Bits uint64
		Wakeup, BPType                                     uint32
		Config1, Config2                                   uint64
	}{Type: uint32(pmu), Size: 72, Config: configBits, Bits: 1, Config1: uint64(uintptr(unsafe.Pointer(&path[0]))), Config2: c.Offset}
	fd, _, errno := syscall.Syscall6(sysPerfEventOpen, uintptr(unsafe.Pointer(&attr)), uintptr(pid), uintptr(cpu), ^uintptr(0), 8, 0)
	runtime.KeepAlive(path)
	if errno != 0 {
		return fmt.Errorf("bpf probe: perf open: %w", errno)
	}
	p.perf = os.NewFile(fd, "bpf-uprobe")
	if _, _, errno = syscall.Syscall(syscall.SYS_IOCTL, fd, 0x40042408, programFile.Fd()); errno != 0 {
		return fmt.Errorf("bpf probe: attach program: %w", errno)
	}
	if _, _, errno = syscall.Syscall(syscall.SYS_IOCTL, fd, 0x2400, 0); errno != 0 {
		return fmt.Errorf("bpf probe: enable: %w", errno)
	}
	return nil
}

func program(ringFD, countFD int, tag uint64, returning, outputPointer bool, outputFD, depthFD int, pair uint64, tgid uint32, generationOffset, execOffset, execSize uint32, userStack bool, stackFD int) []byte {
	return programConfig(Config{Tag: tag, Return: returning, OutputPointer: outputPointer, CorrelationTag: pair, TGID: tgid, generationOffset: generationOffset, execOffset: execOffset, execSize: execSize, UserStack: userStack}, ringFD, countFD, outputFD, depthFD, stackFD)
}
func programConfig(c Config, ringFD, countFD, outputFD, depthFD, stackFD int) []byte {
	return buildProgram(c, ringFD, countFD, outputFD, depthFD, stackFD, registerABI{returnRegisterOffset, stackPointerOffset, instructionPointerOffset, stackArgumentOffset, argumentRegisterOffsets})
}

func identityCounterSize(process bool) uint32 {
	if process {
		return 10
	}
	return 9
}
