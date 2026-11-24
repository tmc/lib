//go:build linux

package mmap

import (
	"context"
	"encoding/binary"
	"fmt"
	"strings"
	"unsafe"

	"github.com/tmc/lib/nvidia/cufile"
)

func probeGDS() (Transport, error) {
	if err := cufile.DriverOpen(); err != nil {
		return probeGDSResult(Transport{Detail: err.Error()}, err)
	}
	defer cufile.DriverClose()

	var t Transport
	var detail []string
	if v, err := cufile.GetVersion(); err == nil {
		detail = append(detail, fmt.Sprintf("libcufile %d.%d", v/1000, v%1000/10))
	}
	props, err := cufile.DriverGetProperties()
	if err != nil {
		return probeGDSResult(Transport{Detail: err.Error()}, err)
	}
	major, minor := uint32(props.Nvfs[0]), uint32(props.Nvfs[0]>>32)
	control := uint32(props.Nvfs[3] >> 32)
	detail = append(detail,
		fmt.Sprintf("nvidia-fs driver %d.%d", major, minor),
		fmt.Sprintf("allow_compat_mode=%t", control&(1<<cufile.AllowCompatMode) != 0),
	)
	t.DirectPossible = major != 0 || minor != 0
	var p2p []string
	for fs := cufile.DriverStatusFlags(0); fs < cufile.MaxTargetTypes; fs++ {
		flags, err := cufile.DriverGetP2PFlags(fs)
		if err != nil || flags == 0 {
			continue
		}
		t.DirectPossible = true
		p2p = append(p2p, fmt.Sprintf("%v=%#x", fs, uint32(flags)))
	}
	if len(p2p) == 0 {
		detail = append(detail, "no P2P flags on any file system")
	} else {
		detail = append(detail, "P2P flags "+strings.Join(p2p, " "))
	}
	t.Detail = strings.Join(detail, ", ")
	return probeGDSResult(t, nil)
}

// setIOParamsOffsets writes file_offset (byte 16) and devPtr_offset (byte 24)
// into CUfileIOParams_t, matching the 64-bit Linux ABI layout documented in
// nvidia/cufile/structs.gen.go.
func setIOParamsOffsets(p *cufile.IOParams, fileOff, devOff int64) {
	b := (*[64]byte)(unsafe.Pointer(&p.Data))
	binary.NativeEndian.PutUint64(b[16:], uint64(fileOff))
	binary.NativeEndian.PutUint64(b[24:], uint64(devOff))
}

// ReadBatch submits ops as a single cuFile batch via cuFileBatchIOSetUp and
// BatchHandle.IOSubmit, polling until every transfer completes or ctx is
// cancelled.
func (m *Memory) ReadBatch(ctx context.Context, ops []BatchRead) (retErr error) {
	if len(ops) == 0 {
		return nil
	}
	if err := m.openDriver(); err != nil {
		return err
	}
	base, _ := m.dst.Allocation()
	baseDelta := int64(m.dst.Ptr() - base)

	params := make([]cufile.IOParams, len(ops))
	for i, op := range ops {
		cf, ok := op.File.(*cuFile)
		if !ok || cf.m != m {
			return fmt.Errorf("cufile batch op %d: file %T is not from this Memory", i, op.File)
		}
		if op.Off < 0 || op.Len < 0 || op.Dst < 0 || op.Dst+op.Len > m.Size() {
			return fmt.Errorf("cufile batch op %d: read of %d bytes at %d to %d is outside destination", i, op.Len, op.Off, op.Dst)
		}
		p := &params[i]
		p.SetMode(cufile.CufileBatch)
		p.SetDevPtrBase(uintptr(base))
		setIOParamsOffsets(p, op.Off, baseDelta+op.Dst)
		p.SetSize(uint(op.Len))
		p.SetFh(cf.h)
		p.SetOpcode(cufile.CufileRead)
		p.SetCookie(uintptr(i))
	}

	var batch cufile.BatchHandle
	if err := m.dev.WithContext(func() error {
		var err error
		batch, err = cufile.BatchIOSetUp(uint32(len(ops)))
		return err
	}); err != nil {
		return fmt.Errorf("cuFileBatchIOSetUp(%d): %w", len(ops), err)
	}
	defer func() {
		if derr := m.dev.WithContext(batch.IODestroy); derr != nil && retErr == nil {
			retErr = fmt.Errorf("cuFileBatchIODestroy: %w", derr)
		}
	}()

	if err := m.dev.WithContext(func() error {
		return batch.IOSubmit(uint32(len(ops)), &params[0], 0)
	}); err != nil {
		return fmt.Errorf("cuFileBatchIOSubmit(%d): %w", len(ops), err)
	}

	events := make([]cufile.IOEvents, len(ops))
	completed := 0
	timeout := cufile.Timespec{Nsec: 10_000_000} // 10ms poll slice for ctx responsiveness
	for completed < len(ops) {
		if err := ctx.Err(); err != nil {
			_ = m.dev.WithContext(batch.IOCancel)
			return err
		}
		nr := uint32(len(ops) - completed)
		if err := m.dev.WithContext(func() error {
			return batch.IOGetStatus(1, &nr, &events[0], &timeout)
		}); err != nil {
			_ = m.dev.WithContext(batch.IOCancel)
			return fmt.Errorf("cuFileBatchIOGetStatus: %w", err)
		}
		for _, ev := range events[:nr] {
			idx := int(ev.Cookie)
			if idx < 0 || idx >= len(ops) {
				return fmt.Errorf("cuFileBatchIOGetStatus: invalid cookie %d", idx)
			}
			if ev.Status != cufile.CufileComplete {
				_ = m.dev.WithContext(batch.IOCancel)
				return fmt.Errorf("cufile batch op %d: status %v", idx, ev.Status)
			}
			if int64(ev.Ret) != ops[idx].Len {
				_ = m.dev.WithContext(batch.IOCancel)
				return fmt.Errorf("cufile batch op %d: got %d of %d bytes", idx, ev.Ret, ops[idx].Len)
			}
			completed++
		}
	}
	return nil
}

var _ BatchFileDevice = (*Memory)(nil)
