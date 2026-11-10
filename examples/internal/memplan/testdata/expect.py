# Independent arithmetic for memplan's table tests, from the allocation
# sites read in examples/llama-infer (not from memplan's Go code).
def comp(H,I,L,Hq,Hkv,hd,V,tied,slots,seq,R=512,out=128):
    q=Hq*hd; kv=Hkv*hd; qkv=q+2*kv; g=Hq//Hkv
    w = V*H*2 + H*2 + (0 if tied else V*H*2) + L*(2*H*2 + (q*H+2*kv*H+H*q+3*I*H)*2)
    sp = 4*(3*H+2*q+2*kv+3*I+V+3)
    ekv = 2*L*seq*kv*4
    skv = 2*slots*L*seq*kv*2
    act = 4*(hd//2) + R*H*4 + R*H*2 + R*qkv*4 + R*q*2 + R*2*I*4 + R*I*2 + out*V*4 + 512*(q//Hkv+g+1)*4 + 7*R*4
    sw = L*qkv*H*2 + L*2*I*H*2
    ws = 32<<20
    samp = out*32 + out*1088*4
    pp = 2*256*L*16*kv*2 + 16*max(256, slots*max(1,seq//16))
    return dict(weights=w, scratch=sp, ekv=ekv, skv=skv, act=act, sw=sw, ws=ws, samp=samp, pp=pp, total=w+sp+ekv+skv+act+sw+ws+samp+pp)
print("1B", comp(2048,8192,16,32,8,64,128256,True,64,2048))
print("8B", comp(4096,14336,32,32,8,128,128256,False,16,8192))
# 1B variants
H,I,L,Hq,Hkv,hd,V=2048,8192,16,32,8,64,128256
q=Hq*hd; kv=Hkv*hd; qkv=q+2*kv; seq=2048; R=512
scales=4+L*(qkv+2*H+2*I)+V
fp8w = L*qkv*H + L*H*q + L*2*I*H + L*H*I + V*H + 4*scales + V*H*2 + H*2 + 2*L*H*2 + max(q*H,kv*H,I*H)*2
print("fp8 weights", fp8w)
fp8act_extra = R*H + R*q + R*I + 2*R*4
print("fp8 act extra", fp8act_extra)
qsw = 4*scales + qkv*H*2 + 2*I*H*2 + L*qkv*H + L*H*q + L*2*I*H + L*H*I + V*H
print("quantize serve weights", qsw)
seqs, rows = 8, 32
perSeq=(seq+15)//16; ms=max(seqs,rows)
paged = 2*L*perSeq*(seqs+1)*16*kv*4 + ms*perSeq*4 + 2*ms*seq*4 + ms*4 + 4 + ms*q*4
print("paged", paged)
fp8kv = 2*seq*kv*4 + 2*L*seq*kv + 2*L*Hkv*4
print("fp8kv", fp8kv)
