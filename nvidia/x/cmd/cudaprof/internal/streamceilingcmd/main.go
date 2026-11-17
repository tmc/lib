// Command streamceiling measures this host's streaming-read bandwidth
// ceiling on GPU 0, on the whole device and on k-SM green contexts, and
// writes it as a cudaroofline.BandwidthRecord.
//
// Usage:
//
//	streamceiling [-o file] [-bytes N] [-runs N] [-commit rev] [-sms list]
//
// The record goes to -o, or by default to
// <cudaroofline.BandwidthRecordDir>/<host>-<device>-device.json, where
// cudaroofline.NewHostModel reads it. -commit names the revision of the
// measuring code; it defaults to the binary's VCS stamp, and a command
// with neither refuses to run, because a record without a commit cannot
// be traced to the kernel that produced it. -sms is a comma-separated list
// of SM counts; by default every partition size the driver can make, then
// the whole device.
//
// The process must inherit a GPU lock (GPU_LOCK_HELD), as from gpu-lock.
package streamceilingcmd

import (
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/diag/streamread"
)

func Run(args []string) int {
	log.SetFlags(0)
	log.SetPrefix("streamceiling: ")
	fs := flag.NewFlagSet("streamceiling", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	out := fs.String("o", "", "record `file` (default: in cudaroofline.BandwidthRecordDir)")
	bytes := fs.Uint64("bytes", 4<<30, "bytes read per timed launch")
	runs := fs.Int("runs", 5, "timed launches per point")
	commit := fs.String("commit", "", "revision of the measuring code (default: the binary's VCS stamp)")
	sms := fs.String("sms", "", "comma-separated SM counts (default: every partition size, then the device)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	if err := run(*out, *bytes, *runs, *commit, *sms); err != nil {
		log.Print(err)
		return 1
	}
	return 0
}

func run(out string, bytes uint64, runs int, commit, smsFlag string) error {
	if commit == "" {
		commit = vcsCommit()
	}
	if commit == "" {
		return errors.New("no -commit and no VCS stamp in the binary")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		return err
	}
	runtime.LockOSThread()
	if err := driver.Init(0); err != nil {
		return err
	}
	dev, err := driver.DeviceGet(0)
	if err != nil {
		return err
	}
	h, err := identify(dev, commit)
	if err != nil {
		return err
	}
	total, g, err := graph.DeviceGranularity(dev)
	if err != nil {
		return err
	}
	if g.Min == 0 || g.Alignment == 0 {
		if g, err = graph.DefaultGranularity(h.Architecture); err != nil {
			return err
		}
	}
	if g, err = graph.DeviceSplit(dev, g); err != nil {
		return err
	}
	ks, err := streamread.SMCounts(total, g.Granule(), g.Groups)
	if err != nil {
		return err
	}
	if smsFlag != "" {
		if ks, err = parseSMs(smsFlag); err != nil {
			return err
		}
	}
	major, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		return err
	}
	minor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		return err
	}
	cm, err := nvrtc.Compile(streamread.Source, nvrtc.WithName("streamread.cu"), nvrtc.WithPhysicalArch(int(major), int(minor)), nvrtc.WithNoCache())
	if err != nil {
		return err
	}
	sw := streamread.Sweep{BufferBytes: bytes, Runs: runs, Configs: streamread.DefaultConfigs(), SMs: ks, Granularity: g}
	log.Printf("%s %s (%s, %d SMs, driver %d): SM counts %v, %d configs each", h.Name, h.Device, h.Architecture, h.TotalSMs, h.Driver, ks, len(sw.Configs))
	date := time.Now()
	pts, err := streamread.Run(dev, cm.CUBIN(), sw)
	if err != nil {
		return err
	}
	for _, p := range pts {
		log.Printf("%2d SMs %4d KiB/SM in flight: median %7.1f GB/s (min %.1f, max %.1f)", p.SMs, p.BytesInFlightPerSM>>10, p.MedianGBps, p.MinGBps, p.MaxGBps)
	}
	rec, err := streamread.NewRecord(h, sw, date, pts)
	if err != nil {
		return err
	}
	if k, ok := rec.SaturatingSMs(0.95); ok {
		log.Printf("ceiling %.1f GB/s; %d SMs reach 95%% of it", rec.GBps, k)
	}
	data, err := rec.Encode()
	if err != nil {
		return err
	}
	if out == "" {
		dir, err := diag.BandwidthRecordDir()
		if err != nil {
			return err
		}
		out = filepath.Join(dir, fileName(h))
	}
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(out, data, 0o644); err != nil {
		return err
	}
	log.Printf("wrote %s", out)
	return nil
}

// identify returns the host and device identity a record is stamped with.
func identify(dev driver.Device, commit string) (streamread.Host, error) {
	host, err := os.Hostname()
	if err != nil {
		return streamread.Host{}, err
	}
	name, err := dev.Name()
	if err != nil {
		return streamread.Host{}, err
	}
	uuid, err := dev.Uuid()
	if err != nil {
		return streamread.Host{}, err
	}
	arch, err := streamread.Arch(dev)
	if err != nil {
		return streamread.Host{}, err
	}
	drv, err := driver.DriverGetVersion()
	if err != nil {
		return streamread.Host{}, err
	}
	total, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return streamread.Host{}, err
	}
	u := uuid.Bytes
	return streamread.Host{
		Name:         host,
		Device:       name,
		DeviceUUID:   fmt.Sprintf("GPU-%x-%x-%x-%x-%x", u[0:4], u[4:6], u[6:8], u[8:10], u[10:16]),
		Architecture: arch,
		Driver:       drv,
		TotalSMs:     int(total),
		Commit:       commit,
	}, nil
}

// vcsCommit returns the binary's VCS revision, marked +dirty when the tree
// it was built from had uncommitted changes.
func vcsCommit() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	var rev string
	dirty := false
	for _, s := range bi.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value
		case "vcs.modified":
			dirty = s.Value == "true"
		}
	}
	if rev != "" && dirty {
		rev += "+dirty"
	}
	return rev
}

func parseSMs(s string) ([]int, error) {
	var out []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("-sms %q: bad count %q", s, f)
		}
		out = append(out, n)
	}
	return out, nil
}

// fileName returns the default record file name for h.
func fileName(h streamread.Host) string {
	dev := strings.ReplaceAll(strings.ToLower(strings.Join(strings.Fields(h.Device), "-")), "/", "-")
	return fmt.Sprintf("%s-%s-device.json", h.Name, dev)
}
