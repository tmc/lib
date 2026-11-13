//go:build linux && (amd64 || arm64)

package bpfprobe

import (
	"errors"
	"github.com/tmc/lib/ebpfhost/bpfload"
	"os"
)

type linuxSystemBackend struct {
	probe                         *Probe
	events, counts, output, depth *os.File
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
	return p, b, nil
}
func (b *linuxSystemBackend) attach(c Config, cpu int) (systemAttachment, error) {
	c.generationOffset = b.probe.TaskStartOffset
	c.ProcessGeneration = true
	c.processLeaderOffset = b.probe.TaskGroupLeaderOffset
	c.execOffset = b.probe.TaskExecOffset
	c.execSize = b.probe.TaskExecSize
	p := &Probe{}
	if err := attachAt(c, p, int(b.events.Fd()), int(b.counts.Fd()), int(b.output.Fd()), int(b.depth.Fd()), -1, -1, cpu); err != nil {
		return nil, errors.Join(err, p.Close())
	}
	return p, nil
}
func (b *linuxSystemBackend) close() error {
	var errs []error
	for _, f := range []*os.File{b.events, b.counts, b.output, b.depth} {
		if f != nil {
			errs = append(errs, f.Close())
		}
	}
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
