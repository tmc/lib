//go:build linux && (amd64 || arm64)

package bpfprobe

import (
	"errors"
	"fmt"
	"io"
	"os"
	"syscall"
	"unsafe"

	"github.com/tmc/lib/ebpfhost/bpfload"
)

func schedulerTracepointID(exit bool) (uint64, error) {
	name := "sched_process_exec"
	if exit {
		name = "sched_process_exit"
	}
	var errs []error
	for _, root := range []string{"/sys/kernel/tracing", "/sys/kernel/debug/tracing"} {
		file, err := os.Open(root + "/events/sched/" + name + "/id")
		if err != nil {
			errs = append(errs, err)
			continue
		}
		data, readErr := io.ReadAll(io.LimitReader(file, 65))
		err = errors.Join(readErr, file.Close())
		if err != nil {
			return 0, err
		}
		if len(data) > 64 {
			return 0, errors.New("bpf probe: tracepoint id exceeds read bound")
		}
		return parseTracepointID(data)
	}
	return 0, fmt.Errorf("bpf probe: scheduler tracepoint unavailable: %w", errors.Join(errs...))
}

func (b *linuxSystemBackend) attachLifecycle(tag uint64, exit bool, cpu int) (_ systemAttachment, err error) {
	if b.selectionFile == nil {
		return nil, errors.New("bpf probe: lifecycle tracking map unavailable")
	}
	id, err := schedulerTracepointID(exit)
	if err != nil {
		return nil, err
	}
	c := Config{Tag: tag, ProcessGeneration: true, lifecycle: true, lifecycleExit: exit, selectedProcesses: true, selectionFD: int(b.selectionFile.Fd()), generationOffset: b.probe.TaskStartOffset, execOffset: b.probe.TaskExecOffset, execSize: b.probe.TaskExecSize, processLeaderOffset: b.probe.TaskGroupLeaderOffset, signalOffset: b.probe.TaskSignalOffset, signalLiveOffset: b.probe.SignalLiveOffset, cpuFilter: true, cpu: uint32(cpu)}
	p := &Probe{}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.Close())
		}
	}()
	p.program, _, err = bpfload.Load(bpfload.ProgramSpec{Type: 5, Instructions: buildProgram(c, int(b.events.Fd()), int(b.counts.Fd()), -1, -1, -1, registerABI{})})
	if err != nil {
		return nil, err
	}
	program, err := p.program.File()
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, program.Close()) }()
	attr := struct {
		Type, Size                                         uint32
		Config, SamplePeriod, SampleType, ReadFormat, Bits uint64
		Wakeup, BPType                                     uint32
		Config1, Config2                                   uint64
	}{Type: 2, Size: 72, Config: id, SamplePeriod: 1, SampleType: 1024, Bits: 1, Wakeup: 1}
	fd, _, errno := syscall.Syscall6(sysPerfEventOpen, uintptr(unsafe.Pointer(&attr)), ^uintptr(0), uintptr(cpu), ^uintptr(0), 8, 0)
	if errno != 0 {
		return nil, fmt.Errorf("bpf probe: tracepoint perf open: %w", errno)
	}
	p.perf = os.NewFile(fd, "bpf-scheduler-tracepoint")
	if _, _, errno = syscall.Syscall(syscall.SYS_IOCTL, fd, 0x40042408, program.Fd()); errno != 0 {
		return nil, fmt.Errorf("bpf probe: tracepoint set BPF: %w", errno)
	}
	if _, _, errno = syscall.Syscall(syscall.SYS_IOCTL, fd, 0x2400, 0); errno != 0 {
		return nil, fmt.Errorf("bpf probe: tracepoint enable: %w", errno)
	}
	return p, nil
}
