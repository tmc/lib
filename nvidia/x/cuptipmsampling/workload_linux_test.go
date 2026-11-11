//go:build linux && cupti_physical

package cuptipmsampling_test

import (
	"crypto/sha256"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestPhysicalWorkload measures device-wide intervals, not per-kernel metrics.
// The build tag explicitly requests hardware qualification; failures never skip.
func TestPhysicalWorkload(t *testing.T) {
	d, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := d.Close(); err != nil {
			t.Error(err)
		}
	})
	const source = `extern "C" __global__ void pm_work(unsigned *out) {
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x, x=i;
 for(unsigned j=0;j<100000;j++) x=x*1664525u+1013904223u;
 out[i]=x;
 }`
	cm, err := nvrtcx.Compile(source, nvrtcx.WithDeviceArch(d), nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	cubin := cm.CUBIN()
	if len(cubin) == 0 {
		t.Fatal("missing native artifact")
	}
	if parent := os.Getenv("CUPTI_QUALIFICATION_DIR"); parent != "" {
		dir, err := os.MkdirTemp(parent, "pm-workload-")
		if err != nil {
			t.Fatal(err)
		}
		flags, err := nvrtcx.CompileFlags(nvrtcx.WithDeviceArch(d), nvrtcx.WithNoCache())
		if err != nil {
			t.Fatal(err)
		}
		for name, data := range map[string][]byte{"kernel.cu": []byte(source), "kernel.cubin": cubin, "kernel.ptx": []byte(cm.PTX()), "flags.txt": []byte(strings.Join(flags, "\n") + "\n")} {
			if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("retained source, PTX, loaded CUBIN and compiler flags: %s", dir)
	}

	mod, err := cm.LoadModule(d)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := mod.Close(); err != nil {
			t.Error(err)
		}
	})
	kernel, err := mod.Function("pm_work")
	if err != nil {
		t.Fatal(err)
	}
	out, err := cudamem.Alloc[uint32](d, 256)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := out.Free(); err != nil {
			t.Error(err)
		}
	})
	chip, err := cuptipmsampling.ChipName(0)
	if err != nil {
		t.Fatal(err)
	}
	availability, err := cuptipmsampling.CounterAvailability(0)
	if err != nil {
		t.Fatal(err)
	}
	const metric = "sm__cycles_elapsed.avg"
	host, err := cuptipmsampling.NewHostConfig(chip, availability, []string{metric})
	if host != nil {
		t.Cleanup(func() {
			if err := host.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	sess, err := cuptipmsampling.NewSession(cuptipmsampling.Config{ConfigImage: host.ConfigImage(), MetricNames: []string{metric}, MaxSamples: 65536, SamplingInterval: 100000, TriggerMode: cuptipmsampling.TriggerModeTimeInterval, AppendMode: cuptipmsampling.AppendModeKeepOldest})
	if sess != nil {
		t.Cleanup(func() {
			if err := sess.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	if err := sess.Start(); err != nil {
		t.Fatal(err)
	}
	start, err := cuptipmsampling.Timestamp()
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 20; i++ {
		if err := cudalaunch.OwnedKernel(kernel).Block(256, 1, 1).Launch(out); err != nil {
			t.Fatal(err)
		}
	}
	values := make([]uint32, 256)
	if err := out.CopyToHost(values); err != nil {
		t.Fatal(err)
	}
	end, err := cuptipmsampling.Timestamp()
	if err != nil {
		t.Fatal(err)
	}
	if err := sess.Stop(); err != nil {
		t.Fatal(err)
	}
	for i, v := range values {
		x := uint32(i)
		for j := 0; j < 100000; j++ {
			x = x*1664525 + 1013904223
		}
		if v != x {
			t.Fatalf("output[%d]=%d want %d", i, v, x)
		}
	}
	decoded, err := sess.Decode()
	if err != nil {
		t.Fatal(err)
	}
	if decoded.Overflow || decoded.StopReason != cuptipmsampling.DecodeStopReasonEndOfRecords || decoded.Info.NumCompletedSamples == 0 {
		t.Fatalf("incomplete capture: %+v", decoded)
	}
	image := sess.CounterData()
	var overlap uint
	var total float64
	var previous uint64
	for i := uint(0); i < decoded.Info.NumCompletedSamples; i++ {
		span, err := sess.SampleInfo(i)
		if err != nil {
			t.Fatal(err)
		}
		if span.StartTimestamp == 0 || span.EndTimestamp <= span.StartTimestamp || span.StartTimestamp < previous {
			t.Fatalf("invalid interval %+v previous end=%d", span, previous)
		}
		previous = span.EndTimestamp
		values, err := host.Evaluate(image, i)
		if err != nil {
			t.Fatal(err)
		}
		v := values[0]
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			t.Fatalf("invalid cycles %g", v)
		}
		if span.StartTimestamp < end && span.EndTimestamp > start {
			overlap++
			total += v
		}
	}
	if overlap == 0 || total <= 0 {
		t.Fatalf("no nonempty measurements overlap workload: intervals=%d cycles=%g", overlap, total)
	}
	t.Logf("chip=%s source_sha256=%x cubin_sha256=%x launches=20 samples=%d overlap=%d cycles=%g window=[%d,%d] overflow=false; device-wide intervals overlapping submission-through-copy window, NOT per-kernel attribution", chip, sha256.Sum256([]byte(source)), sha256.Sum256(cubin), decoded.Info.NumCompletedSamples, overlap, total, start, end)
}
