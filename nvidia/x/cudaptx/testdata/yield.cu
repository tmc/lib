// Background tile kernels for StopRuns: each does bounded work against a
// small pad, adds to a progress word, and reads a yield flag, or fails to
// in one way.

#define WORK(i) acc = acc * pad[(threadIdx.x + (i)) & 255] + 1.0f

// A counted inner loop of 1000 trips, then one flag read per tile.
extern "C" __global__ void tile_counted(float* out, const float* pad, unsigned long long* progress, const unsigned* yield) {
	float acc = 0;
	for (;;) {
#pragma unroll 1
		for (int i = 0; i < 1000; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*(const volatile unsigned*)yield) break;
	}
	out[threadIdx.x] = acc;
}

// The same tile fully unrolled: no inner loop at all.
extern "C" __global__ void tile_unrolled(float* out, const float* pad, unsigned long long* progress, const unsigned* yield) {
	float acc = 0;
	for (;;) {
#pragma unroll
		for (int i = 0; i < 64; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*(const volatile unsigned*)yield) break;
	}
	out[threadIdx.x] = acc;
}

// A counted loop that counts down by 3 and compares signed.
extern "C" __global__ void tile_down(float* out, const float* pad, unsigned long long* progress, const unsigned* yield) {
	float acc = 0;
	for (;;) {
#pragma unroll 1
		for (int i = 300; i > 0; i -= 3) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*(const volatile unsigned*)yield) break;
	}
	out[threadIdx.x] = acc;
}

// Reads the flag twice per tile, between two halves of the work.
extern "C" __global__ void tile_two_stops(float* out, const float* pad, unsigned long long* progress, const unsigned* yield) {
	float acc = 0;
	for (;;) {
#pragma unroll 1
		for (int i = 0; i < 500; i++) WORK(i);
		if (*(const volatile unsigned*)yield) break;
#pragma unroll 1
		for (int i = 0; i < 500; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*(const volatile unsigned*)yield) break;
	}
	out[threadIdx.x] = acc;
}

// Never reads the flag: the tile loop runs forever.
extern "C" __global__ void tile_no_flag(float* out, const float* pad, unsigned long long* progress, const unsigned* yield) {
	float acc = 0;
	for (;;) {
#pragma unroll 1
		for (int i = 0; i < 1000; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, (unsigned long long)acc);
	}
}

// Reads the flag with a weak load, which the compiler hoists out of the
// loop, so the loop never reads it again.
extern "C" __global__ void tile_weak_flag(float* out, const float* pad, unsigned long long* progress, const unsigned* yield) {
	float acc = 0;
	for (;;) {
#pragma unroll 1
		for (int i = 0; i < 1000; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*yield) break;
	}
	out[threadIdx.x] = acc;
}

// The inner loop runs n times, which no instruction bounds.
extern "C" __global__ void tile_runtime(float* out, const float* pad, unsigned long long* progress, const unsigned* yield, int n) {
	float acc = 0;
	for (;;) {
#pragma unroll 1
		for (int i = 0; i < n; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*(const volatile unsigned*)yield) break;
	}
	out[threadIdx.x] = acc;
}

// Waits on a ready word until a %globaltimer deadline, as a stepwait
// bounded wait does, without reading the flag: bounded in time, not in
// instructions.
extern "C" __global__ void tile_clock_wait(float* out, const float* pad, unsigned long long* progress, const unsigned* yield, const unsigned* ready, unsigned long long deadline) {
	float acc = 0;
	for (;;) {
		unsigned long long now;
		do {
			asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
		} while (*(const volatile unsigned*)ready == 0u && now < deadline);
#pragma unroll 1
		for (int i = 0; i < 1000; i++) WORK(i);
		if (threadIdx.x == 0) atomicAdd(progress, 1ull);
		if (*(const volatile unsigned*)yield) break;
	}
	out[threadIdx.x] = acc;
}
