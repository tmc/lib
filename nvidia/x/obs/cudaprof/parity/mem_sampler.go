package parity

import (
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

const kibPerGiB = 1024.0 * 1024.0

// MemSampler samples /proc/meminfo and /proc/<pid>/{status,stat} on Linux.
type MemSampler struct {
	pid                                      int
	interval                                 time.Duration
	stopCh, doneCh                           chan struct{}
	mu                                       sync.Mutex
	started, stopped, hasMem, hasRss, hasFlt bool
	minMem, rss0, rss1                       float64
	flt0, flt1                               int64
}

// NewMemSampler constructs a sampler for pid (default interval 50ms).
func NewMemSampler(pid int, interval time.Duration) *MemSampler {
	return &MemSampler{pid: pid, interval: max(interval, 50*time.Millisecond), stopCh: make(chan struct{}), doneCh: make(chan struct{})}
}

// Start begins periodic /proc sampling on Linux (no-op on other OSes).
func (s *MemSampler) Start() {
	s.mu.Lock()
	already := s.started
	s.started = true
	s.mu.Unlock()
	if already || !procSupported {
		return
	}
	s.sample()
	go func() {
		defer close(s.doneCh)
		t := time.NewTicker(s.interval)
		defer t.Stop()
		for {
			select {
			case <-s.stopCh:
				return
			case <-t.C:
				s.sample()
			}
		}
	}()
}

// Stop stops sampling and returns the measured MemoryInput (or StatusUnsupported off Linux).
func (s *MemSampler) Stop() diff.MemoryInput {
	s.mu.Lock()
	run := procSupported && s.started && !s.stopped
	s.stopped = true
	s.mu.Unlock()
	if run {
		close(s.stopCh)
		<-s.doneCh
		s.sample()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !procSupported {
		return diff.MemoryInput{MinMemAvailStatus: diff.StatusUnsupported, RssFileStatus: diff.StatusUnsupported, MajFltStatus: diff.StatusUnsupported, TopAllocsStatus: diff.StatusUnmeasured, HowToMeasure: "run on Linux with /proc/meminfo and /proc/<pid>/{status,stat}"}
	}
	out := diff.MemoryInput{MinMemAvailStatus: diff.StatusUnmeasured, RssFileStatus: diff.StatusUnmeasured, MajFltStatus: diff.StatusUnmeasured, TopAllocsStatus: diff.StatusUnmeasured}
	if s.hasMem {
		out.MinMemAvailStatus, out.MinMemAvailGiB = diff.StatusMeasured, s.minMem
	}
	if s.hasRss {
		out.RssFileStatus, out.RssFileDeltaGiB = diff.StatusMeasured, s.rss1-s.rss0
	}
	if s.hasFlt {
		out.MajFltStatus, out.MajFlt = diff.StatusMeasured, s.flt1-s.flt0
	}
	if !s.hasMem || !s.hasRss || !s.hasFlt {
		out.HowToMeasure = "ensure /proc/meminfo and /proc/<pid>/{status,stat} are readable"
	}
	return out
}

func (s *MemSampler) sample() {
	memAvail, rssFile, majFlt := readProcSample(s.pid)
	s.mu.Lock()
	defer s.mu.Unlock()
	if memAvail != nil && (!s.hasMem || *memAvail < s.minMem) {
		s.minMem, s.hasMem = *memAvail, true
	}
	if rssFile != nil {
		if !s.hasRss {
			s.rss0, s.hasRss = *rssFile, true
		}
		s.rss1 = *rssFile
	}
	if majFlt != nil {
		if !s.hasFlt {
			s.flt0, s.hasFlt = *majFlt, true
		}
		s.flt1 = *majFlt
	}
}

func parseProcKiB(data, prefix string) (float64, error) {
	for line := range strings.SplitSeq(data, "\n") {
		if rest, ok := strings.CutPrefix(line, prefix); ok {
			if f := strings.Fields(rest); len(f) > 0 {
				v, err := strconv.ParseFloat(f[0], 64)
				return v / kibPerGiB, err
			}
		}
	}
	return 0, fmt.Errorf("field %s not found", prefix)
}

func parseProcStatMajFlt(data string) (int64, error) {
	if idx := strings.LastIndexByte(data, ')'); idx >= 0 && idx+1 < len(data) {
		if f := strings.Fields(data[idx+1:]); len(f) > 9 {
			return strconv.ParseInt(f[9], 10, 64)
		}
	}
	return 0, fmt.Errorf("malformed /proc/<pid>/stat")
}

// MemoryObservations converts a diff.MemoryInput (for example from
// MemSampler.Stop) into capture metric descriptors and observations suitable
// for embedding in a cudaprof.Capture. Measured fields carry Availability
// "collected"; unsupported or unmeasured fields carry "unsupported" or
// "not_observed" with no value.
func MemoryObservations(m diff.MemoryInput) ([]cudaprof.MetricDescriptor, []cudaprof.Observation) {
	descs := []cudaprof.MetricDescriptor{
		{
			ID:          "host.min_mem_avail_gib",
			Namespace:   "host",
			Name:        "min_mem_avail_gib",
			Unit:        "GiB",
			NumericType: "float64",
			Aggregation: "min",
			Scope:       "host",
			Collector:   "proc_meminfo",
		},
		{
			ID:          "host.rss_file_delta_gib",
			Namespace:   "host",
			Name:        "rss_file_delta_gib",
			Unit:        "GiB",
			NumericType: "float64",
			Aggregation: "delta",
			Scope:       "process",
			Collector:   "proc_status",
		},
		{
			ID:          "host.maj_flt",
			Namespace:   "host",
			Name:        "maj_flt",
			Unit:        "faults",
			NumericType: "int64",
			Aggregation: "delta",
			Scope:       "process",
			Collector:   "proc_stat",
		},
	}
	obs := []cudaprof.Observation{
		floatMemObservation("host.min_mem_avail_gib", m.MinMemAvailStatus, m.MinMemAvailGiB),
		floatMemObservation("host.rss_file_delta_gib", m.RssFileStatus, m.RssFileDeltaGiB),
		intMemObservation("host.maj_flt", m.MajFltStatus, m.MajFlt),
	}
	return descs, obs
}

func floatMemObservation(id string, status diff.Status, val float64) cudaprof.Observation {
	switch status {
	case diff.StatusMeasured:
		if !math.IsNaN(val) && !math.IsInf(val, 0) {
			return cudaprof.Observation{
				DescriptorID: id,
				Availability: "collected",
				Value:        json.RawMessage(strconv.FormatFloat(val, 'f', -1, 64)),
			}
		}
		return cudaprof.Observation{DescriptorID: id, Availability: "not_observed"}
	case diff.StatusUnsupported:
		return cudaprof.Observation{DescriptorID: id, Availability: "unsupported"}
	default:
		return cudaprof.Observation{DescriptorID: id, Availability: "not_observed"}
	}
}

func intMemObservation(id string, status diff.Status, val int64) cudaprof.Observation {
	switch status {
	case diff.StatusMeasured:
		return cudaprof.Observation{
			DescriptorID: id,
			Availability: "collected",
			Value:        json.RawMessage(strconv.FormatInt(val, 10)),
		}
	case diff.StatusUnsupported:
		return cudaprof.Observation{DescriptorID: id, Availability: "unsupported"}
	default:
		return cudaprof.Observation{DescriptorID: id, Availability: "not_observed"}
	}
}
