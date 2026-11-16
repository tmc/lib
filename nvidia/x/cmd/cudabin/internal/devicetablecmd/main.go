// Cudadevicetable reads GPU device facts from an attached device and writes
// them into x/cudadevicetable/devices.json.
//
// It exists so that device specifics are generated rather than hand-typed.
// A hand-maintained architecture table fails silently: a wrong shared-memory
// capacity yields a plausible occupancy number, not an error.
//
// Usage:
//
//	cudadevicetable                                  print the record for device 0
//	cudadevicetable -update x/cudadevicetable/devices.json
//	cudadevicetable -device 1 -host gpu-host -update path
//	cudadevicetable -ptxas /usr/local/cuda/bin/ptxas -update path
//	cudadevicetable -measure -o device.json          measure device 0 and write its record
//	numactl --cpunodebind=1 --membind=1 cudadevicetable -measure -host-locality remote -peer 1 -o device.json
//
// # Measuring a device
//
// With -measure the tool writes a cudadevicetable.Facts record instead of
// a table record. This is the whole procedure for a device the table does
// not list; nothing in this module needs to change for it.
//
//	cudadevicetable -measure -o device.json
//	CUDADEVICETABLE_FACTS=device.json your-program
//
// Build the command for the device's host (it needs no cgo and no Go
// toolchain there, only the CUDA driver and NVRTC libraries), and run it
// with nothing else using the GPU: on a shared host, under that host's GPU
// lock. A run takes a few seconds once it has the device, allocates -bytes
// of device memory (4 GiB), then -copy-bytes (1 GiB) of pinned host memory
// and as much device memory, on the -peer device too when there is one,
// and writes one -map-bytes file (1 GiB) under -map-dir, which it removes
// before it exits, whatever happened. The record carries no host name:
// -host sets a label for the machine, and without it the record has none.
//
// The record holds:
//
//   - the device's name and compute capability, and each driver attribute
//     in this file's probes table, the SM count among them, with the
//     driver.DevAttr constant it was read through;
//   - total memory, from cuDeviceTotalMem, and what cuMemGetInfo reported
//     free before anything was allocated;
//   - the streaming-read rate: x/cudaroofline/streamread's kernel reads a
//     -bytes device allocation once per launch with __ldcs, in 10 launch
//     geometries that keep 16 KiB to 512 KiB of loads in flight per SM, on
//     every SM. Each geometry is timed -runs times with CUDA events on the
//     device after one warmup launch that is not counted; a rate is bytes
//     read over the event interval, in GB/s of 10⁹ bytes. The record keeps
//     the median, minimum and maximum of every geometry, and its headline
//     is the best median;
//   - the host-mapping probe: the file is mapped PROT_READ with
//     x/cudammap, and read from a kernel in two ways, registered with
//     cuMemHostRegister through cudammap's Register, and with nothing
//     registered through the mapping's host address where the device's
//     pageableMemoryAccess attribute allows it. A way works only if a
//     kernel's sum of every 32-bit word equals the sum the writer computed;
//     then its streaming-read rate is timed as above. A way that fails is
//     recorded with the stage it failed at and the driver's status. The
//     file was written a moment earlier, so it is read from the page cache,
//     not from disk;
//   - the cluster sizes, on a device whose clusterLaunch attribute is
//     set: cuOccupancyMaxPotentialClusterSize for an empty kernel compiled
//     with NVRTC with no compile-time cluster dims, in 32-thread blocks
//     with no dynamic shared memory on a grid of a multiple of 16 blocks,
//     about four per SM; once as compiled, recorded as clusterSize, and
//     once after cuFuncSetAttribute allows non-portable cluster sizes,
//     recorded as clusterSizeOptin. Each attribute's note gives the
//     launch configuration. A device without cluster launch records
//     neither;
//   - the host-to-device copy rate: cuMemcpyHtoDAsync of a -copy-bytes
//     cuMemHostAlloc buffer into a device allocation, on one stream, timed
//     -runs times with CUDA events after one warmup copy that is not
//     counted; a rate is bytes copied over the event interval. The record
//     keeps the median, minimum and maximum. The host buffer is wherever
//     the process's memory policy puts it, and the tool cannot tell which
//     NUMA node that is: bind the run with numactl, as above, and say with
//     -host-locality whether the node is the GPU's own (local, the
//     default) or another (remote). One run records one locality;
//   - with -peer N, the peer copy rate: cuMemcpyPeerAsync of -copy-bytes
//     from this device to device N, timed the same way, after peer access
//     is enabled both ways. Two devices that cannot access each other's
//     memory record no peer copy, and the tool says why;
//   - the conditions: date, the commit of this command (-commit, or the
//     binary's VCS stamp; without either it refuses to run), the CUDA
//     driver, kernel module and NVRTC versions, and the host's load.
//
// What was not measured is absent from the record, never zero: -bytes 0,
// -map-bytes 0 and -copy-bytes 0 leave their sections out, and -copy-bytes
// 0 skips the peer copy too. After writing the record the
// tool prints each measured value that differs from the built-in table's
// for the same device. It does not change the table.
//
// The procedure has been run on the GB10 only; that record is
// x/cudadevicetable/testdata/facts-gb10.json.
//
// With -ptxas the tool records instruction-set facts instead of device
// attributes: it assembles the fixtures in x/cudadevicetable/ptxprobe for each
// target and records what ptxas accepted. That needs no device, which is why
// the table can describe targets this project cannot attach.
//
// With -update the device's architecture record is replaced and every other
// architecture is left alone. Values that no instrument can read -- the
// register and shared-memory allocation granularities -- are carried across
// from the existing record rather than dropped, since a probe cannot produce
// them and losing them on every regeneration would defeat the point.
package devicetablecmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// probes maps a table attribute name to the driver attribute that reads it.
// Adding a row here is the only thing needed to start recording a new fact.
var probes = []struct {
	name string
	attr driver.DeviceAttribute
}{
	{"multiprocessorCount", driver.DevAttrMultiprocessorCount},
	{"warpSize", driver.DevAttrWarpSize},
	{"maxThreadsPerBlock", driver.DevAttrMaxThreadsPerBlock},
	{"maxThreadsPerMultiprocessor", driver.DevAttrMaxThreadsPerMultiprocessor},
	{"maxBlocksPerMultiprocessor", driver.DevAttrMaxBlocksPerMultiprocessor},
	{"maxRegistersPerMultiprocessor", driver.DevAttrMaxRegistersPerMultiprocessor},
	{"maxRegistersPerBlock", driver.DevAttrMaxRegistersPerBlock},
	{"maxSharedMemoryPerMultiprocessor", driver.DevAttrMaxSharedMemoryPerMultiprocessor},
	{"maxSharedMemoryPerBlock", driver.DevAttrMaxSharedMemoryPerBlock},
	{"maxSharedMemoryPerBlockOptin", driver.DevAttrMaxSharedMemoryPerBlockOptin},
	{"l2CacheSize", driver.DevAttrL2CacheSize},
	{"reservedSharedMemoryPerBlock", driver.DevAttrReservedSharedMemoryPerBlock},
	{"globalMemoryBusWidth", driver.DevAttrGlobalMemoryBusWidth},
	{"memoryClockRate", driver.DevAttrMemoryClockRate},
	{"clockRate", driver.DevAttrClockRate},
	{"totalConstantMemory", driver.DevAttrTotalConstantMemory},
	{"pageableMemoryAccess", driver.DevAttrPageableMemoryAccess},
	{"pageableMemoryAccessUsesHostPageTables", driver.DevAttrPageableMemoryAccessUsesHostPageTables},
	{devicetable.AttrLocalityDomainCount, driver.DevAttrLocalityDomainCount},
	{devicetable.AttrLocalityDomainSMs, driver.DevAttrLocalityDomainMultiprocessorCount},
}

// owned names the attributes this tool reads, so update can tell a value it
// failed to read from one it was never responsible for.
var owned = func() map[string]bool {
	m := make(map[string]bool, len(probes))
	for _, p := range probes {
		m[p.name] = true
	}
	return m
}()

func Run(args []string) int {
	fs := flag.NewFlagSet("cudadevicetable", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	ordinal := fs.Int("device", 0, "CUDA device ordinal to probe")
	update := fs.String("update", "", "devices.json to update in place; empty prints to stdout")
	host := fs.String("host", "", "label for the machine: with -ptxas, recorded in the probe (default the system host name); with -measure, recorded in the record (default none)")
	ptxas := fs.String("ptxas", "", "probe instruction-set features with this ptxas instead of reading a device")
	targets := fs.String("targets", "sm_75,sm_80,sm_86,sm_87,sm_89,sm_90,sm_90a,sm_100,sm_100a,sm_103a,sm_107,sm_107a,sm_110a,sm_120,sm_120a,sm_121,sm_121a", "comma-separated PTX targets for -ptxas")
	measureMode := fs.Bool("measure", false, "measure the device and write a cudadevicetable.Facts record instead of a table record")
	out := fs.String("o", "", "with -measure: record file (default standard output)")
	bytes := fs.Uint64("bytes", 4<<30, "with -measure: bytes of the device buffer the stream read reads per launch; 0 skips the stream read")
	runs := fs.Int("runs", 5, "with -measure: timed launches per launch geometry, and timed copies of each kind")
	mapBytes := fs.Uint64("map-bytes", 1<<30, "with -measure: size of the file the host-mapping probe maps; 0 skips the probe")
	mapDir := fs.String("map-dir", "", "with -measure: directory to create the probe file's directory in (default the system temporary directory)")
	copyBytes := fs.Uint64("copy-bytes", 1<<30, "with -measure: bytes per timed host-to-device and peer copy; 0 skips the copies")
	hostLocality := fs.String("host-locality", devicetable.LocalityLocal, "with -measure: where the pinned host buffer's NUMA node is relative to the GPU, local or remote, as the run was bound")
	peer := fs.Int("peer", -1, "with -measure: ordinal of a device to time peer copies to; negative skips them")
	commit := fs.String("commit", "", "with -measure: revision of the measuring code (default the binary's VCS stamp)")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	// The two modes read different instruments and share only the output
	// file, so -ptxas replaces the device probe rather than adding to it.
	runFn := func() error { return run(*ordinal, *update, *host) }
	if *ptxas != "" {
		runFn = func() error { return runFeatures(*ptxas, *targets, *update, *host) }
	}
	if *measureMode {
		runFn = func() error {
			return runMeasure(*ordinal, *out, measureOptions{
				Host: *host, Commit: *commit, Bytes: *bytes &^ 15, Runs: *runs, MapBytes: *mapBytes, MapDir: *mapDir,
				CopyBytes: *copyBytes, HostLocality: *hostLocality, Peer: *peer,
			})
		}
	}
	if err := runFn(); err != nil {
		fmt.Fprintln(os.Stderr, "cudadevicetable:", err)
		return 1
	}
	return 0
}

func run(ordinal int, update, host string) error {
	arch, err := probe(ordinal, host)
	if err != nil {
		return err
	}
	if update == "" {
		return writeJSON(os.Stdout, devicetable.Table{
			Schema:        1,
			Architectures: map[string]devicetable.Architecture{arch.Architecture: arch},
		})
	}
	return updateFile(update, arch)
}

func probe(ordinal int, host string) (devicetable.Architecture, error) {
	var zero devicetable.Architecture
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		return zero, fmt.Errorf("open device %d: %w", ordinal, err)
	}
	defer dev.Close()

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return zero, fmt.Errorf("compute capability: %w", err)
	}
	name, err := dev.Name()
	if err != nil {
		return zero, fmt.Errorf("device name: %w", err)
	}
	if host == "" {
		host, _ = os.Hostname()
	}
	if host == "" {
		host = "unknown"
	}

	attrs := make(map[string]devicetable.Value, len(probes))
	for _, p := range probes {
		v, err := dev.Attribute(p.attr)
		if err != nil {
			// A driver that does not know an attribute is a fact about the
			// driver, not a reason to write a plausible number. Skip it;
			// the absence is visible in the output.
			fmt.Fprintf(os.Stderr, "cudadevicetable: %s unavailable: %v\n", p.name, err)
			continue
		}
		attrs[p.name] = devicetable.Value{
			Value:      int64(v),
			Source:     devicetable.Probed,
			Instrument: attrName(p.attr),
		}
	}
	if len(attrs) == 0 {
		return zero, fmt.Errorf("device %d returned no attributes", ordinal)
	}

	arch := fmt.Sprintf("sm_%d%d", major, minor)
	return devicetable.Architecture{
		Architecture: devicetable.Normalize(arch),
		Probe: &devicetable.Probe{
			Device:            name,
			ComputeCapability: fmt.Sprintf("%d.%d", major, minor),
			DriverVersion:     driverVersion(),
			Host:              host,
			ProbedAt:          time.Now().UTC().Format("2006-01-02"),
			Tool:              "cmd/cudadevicetable",
		},
		Attributes: attrs,
	}, nil
}

// attrName renders a driver.DeviceAttribute as the "DevAttrX" constant name
// the table records as the instrument. The String method is the source of
// truth; a bare number would not be reproducible by a reader.
func attrName(a driver.DeviceAttribute) string {
	s := fmt.Sprintf("%v", a)
	if !strings.HasPrefix(s, "DevAttr") {
		return "DevAttr" + s
	}
	return s
}

// driverVersion reports the installed driver, or "" when it cannot be read.
// An empty string records that it is unknown; a guess would not.
func driverVersion() string {
	out, err := telemetry.RunSMI(context.Background(), []string{"--query-gpu=driver_version", "--format=csv,noheader"})
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

// updateFile replaces arch's record in path, preserving values that no
// instrument can read.
func updateFile(path string, arch devicetable.Architecture) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var t devicetable.Table
	if err := json.Unmarshal(b, &t); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if t.Architectures == nil {
		t.Architectures = map[string]devicetable.Architecture{}
	}
	if t.Schema == 0 {
		t.Schema = 1
	}

	// Carry across what this tool does not produce. Dropping it on every
	// regeneration would make the generator lossy, which is how people end
	// up back at hand-editing.
	//
	// The distinction is ownership, not source. This tool reads the
	// attributes in probes and nothing else, so a value recorded through
	// some other instrument -- a runtime device property, say -- is not
	// stale merely because this run did not produce it. Only an attribute
	// this tool owns and failed to read is dropped, because that one really
	// has gone unconfirmed.
	if prev, ok := t.Architectures[arch.Architecture]; ok {
		for name, v := range prev.Attributes {
			if _, fresh := arch.Attributes[name]; fresh {
				continue
			}
			if owned[name] {
				fmt.Fprintf(os.Stderr, "cudadevicetable: dropping %q: this tool reads it and the device did not report it\n", name)
				continue
			}
			arch.Attributes[name] = v
		}
	}

	t.Architectures[arch.Architecture] = arch
	if err := t.Validate(); err != nil {
		return fmt.Errorf("%s: refusing to write: %w", path, err)
	}
	f, err := os.CreateTemp(filepath.Dir(path), "devices-*.json")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if err := writeJSON(f, t); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func writeJSON(w *os.File, t devicetable.Table) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(t)
}
