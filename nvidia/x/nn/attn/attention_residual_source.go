package attn

// AttentionResidualCUDA holds the composed and fused attention-residual CUDA C++ kernels.
const AttentionResidualCUDA = `
#define AR_ARGS const float *v,const float *g,const float *w,float *scores,float *p,float *tmp,int *status
__device__ bool ar_geometry() { return blockDim.x==32&&blockDim.y==1&&blockDim.z==1&&gridDim.x==AR_R&&gridDim.y==1&&gridDim.z==1; }
__device__ void ar_validate_row(const float *v,const float *g,const float *w,int *status,int r,float *scratch) {
    int lane=threadIdx.x;float bad=0.0f;
    for(int d=lane;d<AR_D;d+=32) { if(!isfinite(g[d])||!isfinite(w[d]))bad=1.0f; for(int c=0;c<AR_C;++c)if(!isfinite(v[(c*AR_R+r)*AR_D+d]))bad=1.0f; }
    float total=block_reduce_sum<float,32>(bad,scratch);
    if(lane==0)status[r]=total==0.0f?0:1;
    __syncthreads();
}
__device__ void ar_scores(const float *v,const float *g,const float *w,float *scores,int *status,int r,float *scratch,float *scalar) {
    int lane=threadIdx.x;
    for(int c=0;c<AR_C;++c) {
        float squares=0.0f;for(int d=lane;d<AR_D;d+=32) {float x=v[(c*AR_R+r)*AR_D+d];squares=__fadd_rn(squares,__fmul_rn(x,x));}
        float sum=block_reduce_sum<float,32>(squares,scratch);
        if(lane==0) {scalar[0]=sqrtf(__fadd_rn(sum/(float)AR_D,AR_EPS));if(!isfinite(sum)||!isfinite(scalar[0])||scalar[0]<=0.0f)status[r]=2;}
        __syncthreads();
        float dot=0.0f;for(int d=lane;d<AR_D;d+=32) {float multiplier=AR_MUTANT==3?__fadd_rn(g[d],-1.0f):g[d];float term=__fmul_rn(__fmul_rn(w[d],multiplier),v[(c*AR_R+r)*AR_D+d]/scalar[0]);dot=__fadd_rn(dot,term);}
        sum=block_reduce_sum<float,32>(dot,scratch);
        if(lane==0) {if(AR_MUTANT==4)sum/=sqrtf((float)AR_D);if(!isfinite(sum))status[r]=2;scores[c*AR_R+r]=sum;}
        __syncthreads();
    }
}
__device__ void ar_probs(const float *scores,float *p,int *status,int r) {
    if(threadIdx.x==0) {
        int count=AR_MUTANT==5&&AR_C>1?AR_C-1:AR_C;
        float mx=scores[r];for(int c=1;c<count;++c)mx=fmaxf(mx,scores[c*AR_R+r]);float sum=0.0f;
        for(int c=0;c<count;++c) {float delta=__fadd_rn(scores[c*AR_R+r],-mx);if(!isfinite(delta))status[r]=2;float x=expf(delta);p[c*AR_R+r]=x;sum=__fadd_rn(sum,x);}
        for(int c=0;c<AR_C;++c)p[c*AR_R+r]=c<count?p[c*AR_R+r]/sum:0.0f;
        if(AR_MUTANT==2) {for(int c=0;c<AR_C;++c) {float mx=scores[c*AR_R],den=0.0f;for(int q=1;q<AR_R;++q)mx=fmaxf(mx,scores[c*AR_R+q]);for(int q=0;q<AR_R;++q)den+=expf(scores[c*AR_R+q]-mx);p[c*AR_R+r]=expf(scores[c*AR_R+r]-mx)/den;}}
        if(!isfinite(sum)||sum<=0.0f)status[r]=2;
    }
    __syncthreads();
}
__device__ void ar_values(const float *v,const float *p,float *tmp,int *status,int r) {
    for(int d=threadIdx.x;d<AR_D;d+=32) {
        if(AR_C==1&&AR_MUTANT==0){tmp[r*AR_D+d]=v[r*AR_D+d];continue;}
        float result=0.0f;for(int c=0;c<AR_C;++c) {float x=v[(c*AR_R+r)*AR_D+d];if(AR_MUTANT==1) {float squares=0.0f;for(int k=0;k<AR_D;++k){float a=v[(c*AR_R+r)*AR_D+k];squares=__fadd_rn(squares,__fmul_rn(a,a));}x/=sqrtf(squares/(float)AR_D+AR_EPS);}result=__fadd_rn(result,__fmul_rn(p[c*AR_R+r],x));}
        if(!isfinite(result))atomicExch(&status[r],2);tmp[r*AR_D+d]=result;
    }
    __syncthreads();
}
extern "C" __global__ void ar_validate(AR_ARGS) {if(!ar_geometry())return;__shared__ float scratch[1];ar_validate_row(v,g,w,status,blockIdx.x,scratch);}
extern "C" __global__ void ar_score(AR_ARGS) {if(!ar_geometry())return;int r=blockIdx.x;if(status[r]!=0)return;__shared__ float scratch[1],scalar[1];ar_scores(v,g,w,scores,status,r,scratch,scalar);}
extern "C" __global__ void ar_softmax(AR_ARGS) {if(!ar_geometry())return;int r=blockIdx.x;if(status[r]!=0)return;ar_probs(scores,p,status,r);}
extern "C" __global__ void ar_contract(AR_ARGS) {if(!ar_geometry())return;int r=blockIdx.x;if(status[r]!=0)return;ar_values(v,p,tmp,status,r);}
extern "C" __global__ void ar_fused(AR_ARGS) {if(!ar_geometry())return;int r=blockIdx.x;__shared__ float scratch[1],scalar[1],s[AR_C*AR_R],prob[AR_C*AR_R];__shared__ int localstatus[AR_R];ar_validate_row(v,g,w,status,r,scratch);if(status[r]!=0)return;ar_scores(v,g,w,s,status,r,scratch,scalar);if(status[r]!=0)return;if(AR_MUTANT==2){if(threadIdx.x==0)for(int q=0;q<AR_R;++q)localstatus[q]=0;__syncthreads();for(int q=0;q<AR_R;++q)if(q!=r)ar_scores(v,g,w,s,localstatus,q,scratch,scalar);}ar_probs(s,prob,status,r);if(status[r]!=0)return;ar_values(v,prob,tmp,status,r);}
`
