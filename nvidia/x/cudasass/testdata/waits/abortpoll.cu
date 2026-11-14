// The serve megakernel's grid-barrier wait, cut down to the loop: thread 0
// polls the ready epoch, reads the abort word on every 64th poll only, and
// gives up when %globaltimer passes the budget, recording why through a
// noinline call (grid_sync). grid_sync_nodeadline is the same loop with the
// deadline deleted. Its only exits test loads, so it is unbounded: the
// spin count gates the abort-word read but is not itself an exit, and must
// not read as a counted wait.

static __device__ __forceinline__ unsigned long long globaltimer()
{
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

__device__ __noinline__ void record_stop(unsigned int *abort_code, unsigned long long *ready, unsigned int bar)
{
	if (atomicCAS(abort_code, 0u, 3u) == 0u) {
		volatile unsigned int *vabort = abort_code;
		vabort[1] = bar;
		vabort[2] = (unsigned int)*(volatile unsigned long long *)ready;
	}
}

extern "C" __global__ void grid_sync(unsigned long long *ready_epoch, unsigned int *abort_code, unsigned long long budget, unsigned int *out)
{
	volatile unsigned int *vabort = abort_code;
	unsigned int stop = 0u;
	if (threadIdx.x == 0u) {
		unsigned long long prev = atomicAdd(ready_epoch, 1ULL);
		unsigned int cur_epoch = (unsigned int)(prev >> 32);
		volatile unsigned long long *vready = ready_epoch;
		const unsigned long long t0 = globaltimer();
		for (unsigned int spins = 1u; (unsigned int)(*vready >> 32) == cur_epoch; ++spins) {
			if ((spins & 63u) == 0u && (stop = *vabort) != 0u)
				break;
			if (globaltimer() - t0 > budget) {
				record_stop(abort_code, ready_epoch, cur_epoch);
				stop = *vabort;
				break;
			}
			__nanosleep(32);
		}
	}
	out[threadIdx.x] = stop;
}

extern "C" __global__ void grid_sync_nodeadline(unsigned long long *ready_epoch, unsigned int *abort_code, unsigned int *out)
{
	volatile unsigned int *vabort = abort_code;
	unsigned int stop = 0u;
	if (threadIdx.x == 0u) {
		unsigned long long prev = atomicAdd(ready_epoch, 1ULL);
		unsigned int cur_epoch = (unsigned int)(prev >> 32);
		volatile unsigned long long *vready = ready_epoch;
		for (unsigned int spins = 1u; (unsigned int)(*vready >> 32) == cur_epoch; ++spins) {
			if ((spins & 63u) == 0u && (stop = *vabort) != 0u)
				break;
			__nanosleep(32);
		}
	}
	out[threadIdx.x] = stop;
}
