package cudabulkload

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"syscall"

	"github.com/tmc/lib/nvidia/cufile"
)

// cuFileState is the cuFile driver session of a Memory, opened by its
// first OpenFile.
type cuFileState struct {
	mu     sync.Mutex
	open   bool
	stats  error // why the level-3 counters are unavailable, or nil
	detail string
}

func (s *cuFileState) close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.open {
		return nil
	}
	s.open = false
	return cufile.DriverClose()
}

func (m *Memory) openDriver() error {
	s := &m.cufile
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.open {
		return nil
	}
	// The statistics level is staged before the driver opens; level 3 is
	// the one with the per-GPU counts of POSIX, nvidia-fs and P2PDMA reads.
	s.stats = cufile.SetStatsLevel(3)
	if err := m.dev.WithContext(cufile.DriverOpen); err != nil {
		return fmt.Errorf("open cuFile driver: %w", err)
	}
	s.open = true
	if s.stats == nil {
		s.stats = cufile.StatsStart()
	}
	return nil
}

// OpenFile opens the named file with O_DIRECT, as GPUDirect Storage
// requires, or without it where the file system refuses the flag, and
// registers it with cuFile.
func (m *Memory) OpenFile(name string) (DeviceFile, error) {
	if err := m.openDriver(); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(name, os.O_RDONLY|syscall.O_DIRECT, 0)
	if errors.Is(err, syscall.EINVAL) {
		f, err = os.Open(name)
	}
	if err != nil {
		return nil, err
	}
	h, err := cufile.HandleRegister(&cufile.Descr{Type: cufile.HandleTypeOpaqueFd, Handle: [1]uint64{uint64(f.Fd())}})
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("register with cuFile: %w", err)
	}
	return &cuFile{m: m, f: f, h: h}, nil
}

type cuFile struct {
	m *Memory
	f *os.File
	h cufile.Handle
}

func (c *cuFile) ReadToDevice(n, off, dst int64) (int64, error) {
	if dst < 0 || n < 0 || dst+n > c.m.Size() {
		return 0, fmt.Errorf("read of %d bytes to %d is outside the destination", n, dst)
	}
	base, _ := c.m.dst.Allocation()
	var got int64
	err := c.m.dev.WithContext(func() error {
		var err error
		got, err = c.h.Read(uintptr(base), uint(n), off, int64(c.m.dst.Ptr()-base)+dst)
		return err
	})
	return got, err
}

func (c *cuFile) Close() error {
	return errors.Join(c.h.Deregister(), c.f.Close())
}

// Transport reads cuFile's level-3 per-GPU read counters and its driver
// properties. The fields it decodes are those of CUfileDrvProps_t and
// CUfilePerGpuStats_t in cufile.h of cuFile 1.20.
func (m *Memory) Transport() (Transport, error) {
	if err := m.openDriver(); err != nil {
		return Transport{}, err
	}
	var t Transport
	var detail []string
	if v, err := cufile.GetVersion(); err == nil {
		detail = append(detail, fmt.Sprintf("libcufile %d.%d", v/1000, v%1000/10))
	}
	props, err := cufile.DriverGetProperties()
	if err != nil {
		return t, fmt.Errorf("cuFile driver properties: %w", err)
	}
	// CUfileDrvProps_t.nvfs is {unsigned major, minor; size_t poll
	// threshold, max direct I/O; unsigned dstatusflags, dcontrolflags}.
	major, minor := uint32(props.Nvfs[0]), uint32(props.Nvfs[0]>>32)
	control := uint32(props.Nvfs[3] >> 32)
	detail = append(detail, fmt.Sprintf("nvidia-fs driver %d.%d", major, minor),
		fmt.Sprintf("allow_compat_mode=%t", control&(1<<cufile.AllowCompatMode) != 0))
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
	if m.cufile.stats != nil {
		detail = append(detail, fmt.Sprintf("level-3 statistics unavailable: %v", m.cufile.stats))
	} else if st, err := cufile.GetStatsL3(); err != nil {
		detail = append(detail, fmt.Sprintf("level-3 statistics unavailable: %v", err))
	} else {
		t.Counted = true
		for _, g := range st.PerGpuStats[:min(int(st.NumGpus), len(st.PerGpuStats))] {
			t.DirectReads += g.NNvfsReads + g.NP2pReads
			t.CompatReads += g.NPosixReads
		}
	}
	t.Detail = strings.Join(detail, ", ")
	return t, nil
}
