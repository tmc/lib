package devicetablecmd

import (
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// clusterLaunchSource is the kernel a cluster launch runs: thread 0 of each
// block writes the size of the cluster the hardware placed it in and its
// rank there, so a launch the driver accepted is checked against what ran.
const clusterLaunchSource = `extern "C" __global__ void facts_cluster_launch(unsigned int* out) {
	if (threadIdx.x != 0) {
		return;
	}
	unsigned int rank, n;
	asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
	asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(n));
	out[blockIdx.x] = (n << 16) | rank;
}
`

// clusterUnwritten is what a block that did not run leaves in its slot.
const clusterUnwritten = 0xffffffff

// A clusterLaunch is the outcome of one launch with a given cluster size.
type clusterLaunch struct {
	Size        int    // blocks per cluster asked for
	NonPortable bool   // whether cudaFuncAttributeNonPortableClusterSizeAllowed was set
	Grid        int    // blocks launched
	Err         string // the launch or synchronize error, if the driver refused it
}

// LaunchCluster launches facts_cluster_launch with clusters of size blocks,
// clusters clusters in all, with the non-portable attribute set or not. A
// refused launch is reported in the result, not as an error; err is for
// failures of the measurement itself, among them a launch that ran but
// whose blocks did not report the cluster asked for.
func (m *cudaMeter) LaunchCluster(size, clusters int, nonPortable bool) (clusterLaunch, error) {
	r := clusterLaunch{Size: size, NonPortable: nonPortable, Grid: size * clusters}
	major, minor, err := m.dev.ComputeCapability()
	if err != nil {
		return r, err
	}
	cm, err := nvrtc.Compile(clusterLaunchSource, nvrtc.WithName("clusterlaunch.cu"), nvrtc.WithPhysicalArch(major, minor), nvrtc.WithNoCache())
	if err != nil {
		return r, fmt.Errorf("compile cluster launch: %w", err)
	}
	if err := m.ctx.SetCurrent(); err != nil {
		return r, err
	}
	mod, err := driver.ModuleLoadData(cm.CUBIN())
	if err != nil {
		return r, fmt.Errorf("load cluster launch: %w", err)
	}
	defer mod.Close()
	fn, err := mod.Function("facts_cluster_launch")
	if err != nil {
		return r, err
	}
	if nonPortable {
		if err := fn.SetAttribute(driver.FuncAttributeNonPortableClusterSizeAllowed, 1); err != nil {
			return r, fmt.Errorf("allow non-portable cluster sizes: %w", err)
		}
	}
	out, err := driver.MemAllocBytes(uint(4 * r.Grid))
	if err != nil {
		return r, err
	}
	defer out.Free()
	got := make([]uint32, r.Grid)
	for i := range got {
		got[i] = clusterUnwritten
	}
	if err := out.CopyFromHost(got); err != nil {
		return r, err
	}
	s, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return r, err
	}
	defer s.Close()
	attr := driver.LaunchAttribute{Id: driver.LaunchAttributeClusterDimension}
	*attr.Value.ClusterDim() = driver.Dim3{X: uint32(size), Y: 1, Z: 1}
	cfg := &driver.LaunchConfig{
		GridDim:  driver.Dim3{X: uint32(r.Grid), Y: 1, Z: 1},
		BlockDim: driver.Dim3{X: clusterBlock, Y: 1, Z: 1},
		HStream:  s,
		Attrs:    []driver.LaunchAttribute{attr},
	}
	if err := fn.LaunchKernelEx(cfg, []unsafe.Pointer{unsafe.Pointer(&out)}); err != nil {
		r.Err = err.Error()
		return r, nil
	}
	if err := s.Synchronize(); err != nil {
		r.Err = err.Error()
		return r, nil
	}
	if err := out.CopyToHost(got); err != nil {
		return r, err
	}
	return r, checkClusters(got, size)
}

// checkClusters checks the slots a cluster launch wrote: every block ran,
// every block saw a cluster of size blocks, and each run of size
// consecutive blocks holds the ranks 0 to size-1 once each.
func checkClusters(got []uint32, size int) error {
	if size <= 0 || len(got)%size != 0 {
		return fmt.Errorf("%d slots do not divide into clusters of %d", len(got), size)
	}
	for c := 0; c < len(got); c += size {
		seen := make([]bool, size)
		for i, v := range got[c : c+size] {
			b := c + i
			if v == clusterUnwritten {
				return fmt.Errorf("block %d did not run", b)
			}
			n, rank := int(v>>16), int(v&0xffff)
			if n != size {
				return fmt.Errorf("block %d ran in a cluster of %d blocks, want %d", b, n, size)
			}
			if rank >= size || seen[rank] {
				return fmt.Errorf("block %d has cluster rank %d, a rank its cluster of %d already holds or cannot hold", b, rank, size)
			}
			seen[rank] = true
		}
	}
	return nil
}
