// corpus.h: the shim every corpus kernel is written against, so one
// source runs under detsched (EG_DET), CheckHazards (EG_HOST_EMU) and
// on the device. LD and ST are the shared memory accesses; FIX_SYNC is
// the barrier that fixes a seeded race, which CORPUS_MUTATE=1 removes.

#if defined(EG_DET)
#define LD(a, i) eg_det_load(&(a)[i])
#define ST(a, i, v) eg_det_store(&(a)[i], (v))
#elif defined(EG_HOST_EMU)
#define LD(a, i) ((a)[i])
#define ST(a, i, v) ((a)[i] = (v))
#else
#define LD(a, i) (((volatile float*)(a))[i])
#define ST(a, i, v) (((volatile float*)(a))[i] = (v))
#endif

// Kernels use dynamic shared memory through eg_emu_dynamic_smem(), which
// both host engines define: detsched gives a static __shared__ array to
// each fiber, and CheckHazards tracks a pointer only in the declaration
// form "T* s = (T*)eg_emu_dynamic_smem();".
#if !defined(EG_DET) && !defined(EG_HOST_EMU)
extern __shared__ __align__(16) unsigned char corpus_smem[];
__device__ inline unsigned char* eg_emu_dynamic_smem() { return corpus_smem; }
#endif

#ifndef CORPUS_MUTATE
#define CORPUS_MUTATE 0
#endif
#if CORPUS_MUTATE == 1
#define FIX_SYNC()
#else
#define FIX_SYNC() __syncthreads()
#endif
