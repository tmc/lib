//go:build linux && (amd64 || arm64)

package bpfprobe

import (
	"errors"
	"fmt"
	"os"
	"syscall"

	"github.com/tmc/lib/ebpfhost/bpfload"
)

type linuxSystemBackend struct {
	probe                         *Probe
	events, counts, output, depth *os.File
	selection                     *bpfload.Object
	selectionFile                 *os.File
	selector                      *processSelector
}

func newSystemBackend(c SystemConfig) (_ *Probe, _ systemBackend, err error) {
	layout, err := taskGenerationLayoutWithProcess(true)
	if err != nil {
		return nil, nil, err
	}
	p := &Probe{KernelBTFHash: layout.hash, TaskStartOffset: layout.start, TaskGroupLeaderOffset: layout.leader, TaskExecOffset: layout.exec, TaskExecSize: layout.execSize}
	b := &linuxSystemBackend{probe: p}
	defer func() {
		if err != nil {
			err = errors.Join(err, b.close())
		}
	}()
	p.events, err = bpfload.CreateRingMap(c.Capacity)
	if err != nil {
		return nil, nil, err
	}
	p.counts, err = bpfload.CreateMap(bpfload.MapSpec{Type: 2, KeySize: 4, ValueSize: 8, MaxEntries: 10, Name: "lib_probe_count"})
	if err != nil {
		return nil, nil, err
	}
	b.events, err = p.events.File()
	if err != nil {
		return nil, nil, err
	}
	b.counts, err = p.counts.File()
	if err != nil {
		return nil, nil, err
	}
	p.ring, err = OpenRing(int(b.events.Fd()), uint32(c.Capacity))
	if err != nil {
		return nil, nil, err
	}
	_, _, files, err := outputMaps(p)
	if err != nil {
		return nil, nil, err
	}
	b.output, b.depth = files[0], files[1]
	if c.SelectedProcesses {
		if layout.leader > 32767 {
			return nil, nil, errors.New("bpf probe: task leader offset exceeds typed-load bound")
		}
		b.selection, err = bpfload.CreateTaskStorage()
		if err != nil {
			return nil, nil, err
		}
		p.extras = append(p.extras, b.selection)
		b.selectionFile, err = b.selection.File()
		if err != nil {
			return nil, nil, err
		}
		b.selector = &processSelector{storage: b.selection, duplicate: duplicateProcessHandle}
	}

	return p, b, nil
}
func (b *linuxSystemBackend) attach(c Config, cpu int) (systemAttachment, error) {
	c.generationOffset = b.probe.TaskStartOffset
	c.ProcessGeneration = true
	c.processLeaderOffset = b.probe.TaskGroupLeaderOffset
	c.execOffset = b.probe.TaskExecOffset
	c.execSize = b.probe.TaskExecSize
	if b.selectionFile != nil {
		c.selectedProcesses = true
		c.selectionFD = int(b.selectionFile.Fd())
	}

	p := &Probe{}
	if err := attachAt(c, p, int(b.events.Fd()), int(b.counts.Fd()), int(b.output.Fd()), int(b.depth.Fd()), -1, -1, cpu); err != nil {
		return nil, errors.Join(err, p.Close())
	}
	return p, nil
}
func (b *linuxSystemBackend) close() error {
	var errs []error
	for _, f := range []*os.File{b.events, b.counts, b.output, b.depth, b.selectionFile} {
		if f != nil {
			errs = append(errs, f.Close())
		}
	}
	errs = append(errs, b.selector.close())
	errs = append(errs, b.probe.Close())
	return errors.Join(errs...)
}

func (b *linuxSystemBackend) forgetTask(pidtgid, generation, exec uint64) (int, error) {
	count := 0
	for i, keySize := range []int{40, 32} {
		n, err := forgetTaskMap(b.probe.extras[i], keySize, pidtgid, generation, exec)
		count += n
		if err != nil {
			return count, err
		}
	}
	return count, nil
}

func duplicateProcessHandle(pidfd int) (processHandle, error) {
	duplicate, _, errno := syscall.Syscall(syscall.SYS_FCNTL, uintptr(pidfd), syscall.F_DUPFD_CLOEXEC, 0)
	if errno != 0 {
		return nil, fmt.Errorf("bpf probe: duplicate pidfd: %w", errno)
	}
	return os.NewFile(duplicate, "bpf-process-pidfd"), nil
}
func (b *linuxSystemBackend) allowProcess(pidfd int, cookie uint64) error {
	if b.selector == nil {
		return errors.New("bpf probe: task selector unavailable")
	}
	return b.selector.allow(pidfd, cookie)
}
func (b *linuxSystemBackend) removeProcess(pidfd int, cookie uint64) error {
	if b.selector == nil {
		return errors.New("bpf probe: task selector unavailable")
	}
	return b.selector.remove(pidfd, cookie)
}

func (b *linuxSystemBackend) processCookie(pidfd int) (uint64, error) {
	if b.selector == nil {
		return 0, errors.New("bpf probe: task selector unavailable")
	}
	return b.selector.cookie(pidfd)
}
