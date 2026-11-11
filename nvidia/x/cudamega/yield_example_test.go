package cudamega_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamega"
)

// The pause seam on the device, run here under cudahostemu: CTA 0 is a
// foreground that pauses, waits for the acks, and resumes; CTA 1 runs the
// background role with its ack word.
func Example_pauseSeam() {
	const kernel = `
__global__ void seam(unsigned int* words, unsigned int* acks, unsigned int* out) {
    CUDAHOSTEMU_SHARED(unsigned int, stop, [1]);
    unsigned int* progress = words + 0;
    unsigned int* yield = words + 1;
    unsigned int* abort = words + 2;
    if (blockIdx.x == 0u) {
        if (threadIdx.x != 0u) return;
        while (cudamega_load_acquire_yield(progress) < 2u) __nanosleep(100);
        const unsigned int w = cudamega_pause(yield);                     // raise the epoch
        out[0] = cudamega_wait_acks(acks + 1, 1u, w, abort, 1ull << 30);   // wait for acks
        out[1] = cudamega_load_acquire_yield(progress);
        out[2] = cudamega_wait_acks(acks + 1, 1u, cudamega_resume(yield), abort, 1ull << 30); // resume
        while (cudamega_load_acquire_yield(progress) < out[1] + 2u) __nanosleep(100);
        cudamega_raise_yield(yield);                                         // and leave
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(cudamega_bg_pad, progress, yield, nullptr, abort, acks + 1, 1ull << 20, 8u,
                             1000000000ull, acc, stop);
}`
	dir, err := os.MkdirTemp("", "cudamega-seam")
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(dir)
	out, err := cudahostemu.Run(context.Background(), dir, cudahostemu.Program{
		Source: cudamega.BackgroundKernelSource() + kernel,
		Launch: "eg_emu_launch_cluster(dim3(2), dim3(32), 0, 2, seam, words, acks, out)",
		Buffers: []cudahostemu.Buffer{
			{Name: "words", CType: "unsigned int", Data: make([]byte, 4*4)},
			{Name: "acks", CType: "unsigned int", Data: make([]byte, 4*2)},
			{Name: "out", CType: "unsigned int", Data: make([]byte, 4*3)},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	u := func(name string, i int) uint32 { return binary.LittleEndian.Uint32(out[name][4*i:]) }
	fmt.Printf("pause wait %d, resume wait %d\n", u("out", 0), u("out", 2))
	fmt.Printf("ack %#x: left after epoch %d\n", u("acks", 1), u("acks", 1)>>1)
	// Output:
	// pause wait 0, resume wait 0
	// ack 0x5: left after epoch 2
}

// A host engine pauses a running partitioned launch's background role
// around work that needs its SMs. The policy of when to pause is the
// engine's; the launch only does what it is asked.
func ExamplePartitionedLaunch() {
	ctx := context.Background()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	stream, err := dev.NewStream()
	if err != nil {
		log.Fatal(err)
	}
	defer stream.Close()
	split := cudamega.RoleSplit{TrainSMs: 36, ServeSMs: 8, SimSMs: 2, BackgroundSMs: 2, BlocksPerSM: 1, ThreadsPerCTA: 128}
	prog, err := cudamega.DefaultPartitionedProgram(split, 24, 16, 12)
	if err != nil {
		log.Fatal(err)
	}
	weights, data, prompt := make([]float32, 64), make([]int32, 32), []int32{3, 11, 7, 19}
	l, err := cudamega.StartPartitionedProgram(ctx, dev, stream, "sm_121a", prog, weights, data, prompt)
	if err != nil {
		log.Fatal(err)
	}
	if err := l.Pause(ctx); err != nil { // the background role has stopped at a block boundary
		log.Fatal(err)
	}
	// ... work that needs the background SMs ...
	if err := l.Resume(ctx); err != nil {
		log.Fatal(err)
	}
	r, err := l.Wait(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(r.BackgroundBlocks > 0)
}
