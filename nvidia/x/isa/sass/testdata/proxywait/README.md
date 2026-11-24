These controls were assembled for SM100a, SM103a, and SM121a with CUDA 13.5.37
(build compiler.39125733_0). They are compile only.

```sh
for sm in sm_100a sm_103a sm_121a; do
    nvcc -arch="$sm" -ptx -o "$sm.ptx" proxywait.cu
    ptxas -arch="$sm" -o "$sm.cubin" "$sm.ptx"
    nvdisasm -c -hex "$sm.cubin" | sed 's/[[:blank:]]*$//' > "$sm.sass"
done
```

In all three targets, the unfenced write has STS.128 at 0xd0 and UBLKCP.G.S
at 0xe0. The fenced write puts MEMBAR.ALL.CTA between the same memory
operands. The wait controls both use DEPBAR.LE. The unrestricted wait
also emits CCTL.IVALL in these kernels. Since the generic load rereads
the source of the bulk copy, these controls do not establish ordering
for a generic read of an async destination.

The destination controls are in read.cu. Run the same commands with that
source and write the listings to `$sm.read.sass`. All four controls load the
global copy destination. On all three targets, a direct constant slot supplies
the copy's uniform address and the generic load's 64-bit address.

The unrestricted wait adds CCTL.IVALL before the load. The restricted wait
with a global proxy fence adds FENCE.VIEW.ASYNC.G there. The restricted
control and the shared-fence control have neither instruction before the
load. The shared fence is scheduled after the load.
