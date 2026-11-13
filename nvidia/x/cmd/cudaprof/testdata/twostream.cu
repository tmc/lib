// twostream runs kernels on two streams so that their device time overlaps
// by a known amount, for checking a profiler's per-stream busy, idle and
// overlap figures against the schedule that produced them.
//
// Usage:
//
//	twostream ROUNDS
//
// Each round launches spin_a on stream a and spin_b on stream b, each a
// single block that busy-waits 4 ms on the device's global timer, so the two
// overlap by up to 4 ms. It then launches spin_a alone for 2 ms on stream a,
// synchronizes, and sleeps 5 ms on the host, which leaves the device idle.
// Per round that is at most 4 ms of overlap, 6 ms of stream a busy and 4 ms of
// stream b busy.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

__device__ unsigned long long globaltimer() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

__device__ void busy(unsigned long long ns) {
	unsigned long long t0 = globaltimer();
	while (globaltimer() - t0 < ns) {
	}
}

__global__ void spin_a(unsigned long long ns) { busy(ns); }
__global__ void spin_b(unsigned long long ns) { busy(ns); }

static void check(cudaError_t err, const char *what) {
	if (err != cudaSuccess) {
		fprintf(stderr, "twostream: %s: %s\n", what, cudaGetErrorString(err));
		exit(1);
	}
}

int main(int argc, char **argv) {
	if (argc != 2 || atoi(argv[1]) <= 0) {
		fprintf(stderr, "usage: twostream ROUNDS\n");
		return 2;
	}
	int rounds = atoi(argv[1]);
	const unsigned long long ms = 1000000ULL;
	cudaStream_t a, b;
	check(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking), "stream a");
	check(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking), "stream b");
	struct timespec pause = {0, 5 * 1000000L};
	for (int i = 0; i < rounds; i++) {
		spin_a<<<1, 32, 0, a>>>(4 * ms);
		spin_b<<<1, 32, 0, b>>>(4 * ms);
		spin_a<<<1, 32, 0, a>>>(2 * ms);
		check(cudaStreamSynchronize(a), "synchronize a");
		check(cudaStreamSynchronize(b), "synchronize b");
		nanosleep(&pause, NULL);
	}
	check(cudaGetLastError(), "launch");
	printf("twostream: %d rounds\n", rounds);
	return 0;
}
