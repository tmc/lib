package streamread

import (
	"crypto/sha256"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// A Host is the identity a record is stamped with.
type Host struct {
	Name         string // host name
	Device       string // product name as NVML reports it
	DeviceUUID   string
	Architecture string // sm_XY
	Driver       int    // cuDriverGetVersion
	TotalSMs     int
	Commit       string // revision of the measuring code
}

// Method describes how sw measures, for [cudaroofline.BandwidthRecord.Method].
// It names the source by hash, so two records with the same method string
// ran the same kernel.
func Method(sw Sweep) string {
	return fmt.Sprintf("streamread: uint4 __ldcs grid-stride read of a %d MiB cudaMalloc buffer, "+
		"%d timed launches per point after 1 warmup, CUDA events, median per point; "+
		"k-SM points in green contexts checked by cudagreen.Partitions.Verify; source sha256 %x",
		sw.BufferBytes>>20, sw.Runs, sha256.Sum256([]byte(Source)))
}

// NewRecord returns the device-resident bandwidth record for points
// measured on h by sw at date. Its GBps is the best full-device median, and
// it is validated before it is returned.
func NewRecord(h Host, sw Sweep, date time.Time, points []cudaroofline.BandwidthPoint) (cudaroofline.BandwidthRecord, error) {
	r := cudaroofline.BandwidthRecord{
		Version:      cudaroofline.BandwidthRecordVersion,
		Host:         h.Name,
		Device:       h.Device,
		DeviceUUID:   h.DeviceUUID,
		Architecture: h.Architecture,
		Residency:    cudaroofline.DeviceResident,
		Driver:       h.Driver,
		Commit:       h.Commit,
		Date:         date.UTC(),
		Method:       Method(sw),
		TotalSMs:     h.TotalSMs,
		BufferBytes:  sw.BufferBytes,
		Sweep:        points,
	}
	r.GBps = r.BestFullDevice()
	if err := r.Validate(); err != nil {
		return cudaroofline.BandwidthRecord{}, fmt.Errorf("streamread: %w", err)
	}
	return r, nil
}
