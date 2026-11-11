// The CS2R witness for DefsUses. CS2R reads a 64-bit special register into
// a register pair; this kernel reads %globaltimer and %clock64 as 64 bits,
// keeps both halves live across a loop, and reads the low half alone once,
// so nvdisasm's life ranges show how many registers each CS2R writes.
extern "C" __global__ void cs2r_probe(unsigned long long *out, const unsigned *in, int n)
{
	unsigned long long t0, c0, t1;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
	asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
	unsigned lo;
	asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(lo));
	unsigned long long acc = 0;
	for (int i = 0; i < n; i++)
		acc += in[i] ^ lo;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
	out[threadIdx.x] = (t1 - t0) + c0 + acc;
}
