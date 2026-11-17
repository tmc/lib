package attn

// MHCBF16PostSource holds the BF16 mHC post-mix CUDA C++ kernel.
const MHCBF16PostSource = `
__device__ float mhc_expand_bf16(unsigned short x) { union {unsigned int u;float f;} v;v.u=((unsigned int)x)<<16;return v.f; }
__device__ unsigned short mhc_round_bf16(float x) {
    union {unsigned int u;float f;} v;v.f=x;
    if ((v.u&0x7f800000u)==0x7f800000u) return (unsigned short)((v.u>>16)|((v.u&0x7fffffu)?0x40u:0u));
    return (unsigned short)((v.u+0x7fffu+((v.u>>16)&1u))>>16);
}
extern "C" __global__ void mhc_post_bf16(const unsigned short *x,const float *post,const unsigned short *residual,const float *mix,unsigned short *out,int count) {
    if (blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1) return;
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (count<=0||i>=(unsigned int)count) return;
    unsigned int c=i%MHC_WIDTH,n=(i/MHC_WIDTH)%4,b=i/(4*MHC_WIDTH);
    float v=mhc_expand_bf16(x[b*MHC_WIDTH+c])*post[b*4+n];
    for (int m=0;m<4;++m) v+=mix[b*16+m*4+n]*mhc_expand_bf16(residual[b*4*MHC_WIDTH+m*MHC_WIDTH+c]);
    out[i]=mhc_round_bf16(v);
}
`
