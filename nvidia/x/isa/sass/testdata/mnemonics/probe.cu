// The control kernel for the mnemonic table in ../../gridwait.go. Each
// instruction the table spells appears once: a global load before the
// grid-dependency wait, the wait, a non-coherent load after it, and the
// trigger that lets the dependent grid launch.
extern "C" __global__ void mnemonic_probe(const int *meta, const float *__restrict__ in, float *out)
{
	int i = meta[threadIdx.x];
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float v = __ldg(&in[i]);
	out[i] = v;
	asm volatile("griddepcontrol.launch_dependents;");
}
