# Native qualification

`TestNativeInjectionFixture` checks on the host that full-warp (32 threads)
and partial-warp (17 threads) stub candidates are produced and parseable by
`cudaptx`. It does not prove native assembly or GPU behavior.

`TestNativeInjection` includes the same stub attach cases alongside the
original/candidate output comparison. It derives each expected map and miss
count from `Evaluate` for one active warp, then scales by the launched warp
count. The test is gated by `CUDABPFDEV_NATIVE=1` and acquires a `cudalock`
lease. It has not been run; native assembly and GPU behavior remain
unqualified.

After device ordinal, target, and workload authorization are granted, run only
this command from the `nvidia/` module directory:

```sh
GOWORK=off CUDABPFDEV_NATIVE=1 CUDABPFDEV_DEVICE=<authorized-ordinal> CUDABPFDEV_TARGET=<sm_100a-or-sm_121a> /home/tmc/ml-explore/bin/gpu-lock go test -count=1 ./x/cudabpfdev -run '^TestNativeInjection$'
```

## Compiler gates

`TestPTXAssembler`, `TestInjectionAssembler` and
`TestStubInjectionAssembler` are compile-only gates. The last compiles both
original and rewritten stub kernels for sm_100a and sm_121a, logging image
digests and compiler commands. The original stub definition precedes its call;
no unresolved forward-call prototype is emitted. These tests skip when ptxas
is absent. PTX 9.0 requires CUDA 13; CUDA 12.9 is not a qualification backend.
Compiler acceptance and physical numerical/guard/overhead qualification remain
open. No sm_89 native admission was added for the available L4 host.

Nonzero shared staging remains explicitly unsupported. Device bytecode is the
package's bounded v1 dialect, not arbitrary Linux eBPF or general bpftime
bytecode. Stub forward declarations remain unsupported; only a single defined
empty function is admitted. Duplicate bodies, predicates and hidden body
storage/directives are rejected.
