package attn

import (
	"errors"
	"strings"
)

// EmitMHCFusedCUDA splices the Sinkhorn normalization body from normSource into a single fused mHC kernel.
func EmitMHCFusedCUDA(normSource string) (string, error) {
	head, body, ok := strings.Cut(normSource, "extern \"C\" __global__ void mhc_sinkhorn_fp32")
	if !ok {
		return "", errors.New("cudafuse: missing mhc normalization entry")
	}
	start := strings.Index(body, "    float a[16];")
	end := strings.Index(body, "    for (int k=0;k<16;++k) mix[b*16+k]=a[k];")
	if start < 0 || end < start {
		return "", errors.New("cudafuse: missing mhc normalization body")
	}
	source := head + `extern "C" __global__ void mhc_fused_fp32(const float *logits,const float *x,const float *post,const float *residual,float *out,int count) {
    if (blockDim.y!=1||blockDim.z!=1||gridDim.y!=1||gridDim.z!=1) return;
    unsigned int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (count<=0||i>=(unsigned int)count) return;
    unsigned int c=i%MHC_WIDTH,n=(i/MHC_WIDTH)%4,b=i/(4*MHC_WIDTH);
` + body[start:end] + `
    float v=x[b*MHC_WIDTH+c]*post[b*4+n];
    for (int m=0;m<4;++m) v+=a[m*4+n]*residual[b*4*MHC_WIDTH+m*MHC_WIDTH+c];
    out[i]=v;
}
`
	return source, nil
}
