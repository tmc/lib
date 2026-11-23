# Native disassembly fixture

nvdisasm-13.0-sm121.json is actual output from nvdisasm V13.0.85 on
gpu-host, generated on 2026-09-05 from this CUDA source:

    extern "C" __global__ void addone(float *x) { x[threadIdx.x] += 1; }

Compiled with CUDA 13.0 nvcc using `-cubin -arch=sm_121`, then passed through
Disassembler with JSON mode. The producer and ptxas identities are retained
in the JSON metadata. This fixture tests real schema parsing; it does not
replace live invocation or GPU execution tests.

# Toolchain note fixture

tkinfo-ptxas-13.0-sm121.cubin.hex is a hex-encoded ELF64 CUDA image whose only
content section is the .note.nv.tkinfo section copied byte-for-byte out of
../../cudaoccupancy/testdata/kernels.cubin.hex, a real cubin ptxas produced for
sm_121 under CUDA 13.0. The ELF header and section table around it are
synthesized so the fixture stays under a kilobyte; the 176 note bytes under
test are unmodified ptxas output, as is e_flags.

The stamp it carries reads:

    tki_toolName     ptxas
    tki_toolVersion  Cuda compilation tools, release 13.0, V13.0.88
    tki_toolBranch   Build system must define TOOLS_VERSION_EXTENDED
    tki_toolOptions  -lineinfo  -arch sm_121

tki_toolBranch is the unexpanded placeholder shown above in this image, while
nvdisasm-13.0-sm121.json records a real branch string for a differently built
cubin of the same release. The field is not parsed for that reason.

# Instruction encoding fixture

sm121a-encoding.sass is actual output from nvdisasm V13.0.85 on gpu-host,
generated on 2026-09-14 from this CUDA source:

    extern "C" __global__ void addk(const float* a, const float* b, float* c, int n) {
      int i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i < n) c[i] = a[i] * b[i] + 1.0f;
    }

Compiled with CUDA 13.0 nvcc using `-cubin -arch=sm_121a`, then disassembled
with `--print-code --print-instruction-encoding`. It carries the two encoding
words of every instruction, which TestEncodingRoundTrip feeds back through
`nvdisasm --binary SM121a` where nvdisasm is installed.

tkinfo-mixed-13.0-13.1.cubin.hex is the same image with the note section
carrying that descriptor twice, the second copy's release digits edited to
13.1 / V13.1.55 in place. It stands in for an image linked from objects two
toolkits produced, which is the condition ReadToolchains exists to detect. No
such image was available on this host to capture directly.

# Loop fixture (backward branches)

sm121a-loop-13.3.sass and sm121a-loop-13.4.sass are actual output from nvdisasm
V13.4.49 on gpu-host, generated on 2026-09-14 from this CUDA source:

    extern "C" __global__ void k4(const double* a, double* b, int n){
      int i = blockIdx.x*blockDim.x + threadIdx.x;
      double s = 0.0;
      for (int j=0;j<n;j++) s = fma(s, a[i+j], 1.0);
      if (i<n) b[i] = s;
    }

Compiled with `-cubin -arch=sm_121a` under two toolkits, then disassembled with
`--print-code --print-instruction-encoding`. The ptxas identity in each image:

    sm121a-loop-13.3.sass   release 13.3, V13.3.73   -arch sm_121a -m 64
    sm121a-loop-13.4.sass   release 13.4, V13.4.59   -arch sm_121a -m 64

These exist because every other SASS fixture in the repository has **no backward
branch**: across the seven that carry labels, all 37 branches are either
self-branches (27) or forward (10). Loop-membership logic tested only against
those passes an implementation that reports "not in a loop" unconditionally.

Each of these files carries all four label shapes in one kernel:

    2  backward branches  (.L_x_2 at 0x170, .L_x_5) — real loops
    7  forward branches
    1  self-branch        (.L_x_6, the post-EXIT trap idiom)
    1  trailing label     (.L_x_7, no following instruction)

`BSSY` does not appear here, but note it takes a label operand in the
x/cudalowering fixtures while not being a control transfer; match branches on
opcode, not on the presence of a label operand.

The pair is also the reproduction of the hot-loop padding result. Over the main
loop body (backward branch at 0x760 targeting 0x170 under 13.3, 0x3c0 targeting
0x170 under 13.4):

    toolkit  body  NOP  LDG.E.64  DFMA  other
    13.3       96   58        16    16      6
    13.4       38    0        16    16      6

13.4 removes every NOP from the hot loop — 58 of 96 instructions, 60% of issue
slots per iteration — while leaving all 16 loads and all 16 DFMAs in place.
Whole-.text totals go 232/110 NOP to 136/14 NOP with LDG and DFMA unchanged at
29 each. A section-level census reports this as a 41% instruction-count drop and
attributes it to the wrong thing; the loop-scoped census is the claim that
survives. This is why the corpus diff has to be taken over the non-NOP stream
and why loop membership has to be computed rather than assumed.

# Reconvergence fixture (non-branch label operands)

sm121a-reconvergence.sass is actual output from nvdisasm V13.4.49 on gpu-host,
generated on 2026-09-14 from this CUDA source:

    extern "C" __global__ void reconv(const int* c, float* b, int n){
      int i = blockIdx.x*blockDim.x + threadIdx.x;
      float s = 0.0f;
      int m = c[i];
      for (int j=0;j<m;j++){ s += j; if (s > 100.0f) { b[i+j] = s; s = 0.0f; } }
      b[i] = s;
    }

Compiled with `-cubin -arch=sm_121a` under ptxas 13.4.59 (release 13.4, V13.4.59)
and disassembled with `--print-code --print-instruction-encoding`.

It exists as the negative control the loop fixtures lack. Those contain only
BRA and BRA.U, so every label operand in them is a branch and a classifier that
matches any instruction carrying a label operand scores perfectly. Here the
census is:

    branches      8 forward, 1 backward, 1 self
    non-branches  6 forward  (BSSY.RECONVERGENT, BSSY.RELIABLE)
    trailing      1 (.L_x_13)

BSSY takes a label operand and is not a control transfer; it sets up the
reconvergence point for a divergent region. A classifier must match on opcode.
The per-thread loop bound and the conditional store are both load-bearing: a
predicable if/else is compiled without any reconvergence instruction at all.

One limit to state plainly, because it decides what this fixture can and cannot
prove. Across every fixture available here — these, the loop pair, and the six
in x/cudalowering/testdata — all 14 non-branch label operands point **forward**,
and none points backward. That is structural: BSSY names a reconvergence point
ahead of the divergence it guards. A forward target never creates a loop, so
misclassifying BSSY as a branch does not change a backward-branch-derived
InLoop result on any input we can produce. This fixture therefore discriminates
only against an assertion made on the branch classification itself. An InLoop
table alone cannot fail on it, and should not be claimed to cover it.

# 2-CTA tcgen05 fixture

sm100a-cta2-13.4.sass is a byte-for-byte copy of
tcgen05.cta2.mxf4.sm_100a.sass: nvdisasm -c
output for tcgen05.cu built with
-DCTA_GROUP=2 -DBLOCK_SCALE=2 by CUDA 13.4 (V13.4.59) ptxas for sm_100a, on
the GB10 host on 2026-11-09 (gen-tcgen05.sh in that directory). It records
the spellings ptxas uses for cta_group::2: UTCHMMA.2CTA, UTCOMMA.2CTA,
UTCCP.T.S.2CTA.4x32dp128bit and UTCBAR.2CTA.MULTICAST, with tensor memory
operands written tmem[URn] and operand A first.

# Mnemonic controls

mnemonics/<arch>.ptx and mnemonics/<arch>.sass are nvcc, ptxas and nvdisasm
13.5 output for mnemonics/probe.cu, compiled for sm_90, sm_100a, sm_120a and
sm_121a, made by mnemonics/gen.sh (`go generate`). That script runs the
toolkit in the CUDA image whose digest it pins; nothing is launched.
mnemonics/tool-versions.txt records the toolkit and the image. The listings
are the controls for the spellings in gridwait.go's mnemonics table, and two
runs of the script produce identical files.

# Life-range witnesses

liverange/cs2r.<arch>.life.sass is nvdisasm 13.5 --print-life-ranges
--life-range-mode count output for liverange/cs2r.cu, compiled for sm_90
and sm_121a by liverange/gen.sh in the same pinned CUDA image as the
mnemonic controls. TestDefsUsesAgreesWithLifeRanges holds DefsUses to the
counts. ptxas reads the 64-bit timers with CS2R on sm_90 and CS2UR on
sm_121a, and the sm_121a listing has no predicate column, which is why
ParseLifeRangeCount reads the header row.

The test also holds DefsUses to cudalowering's rr24 builds of lowering.cu:
lowering.sm90.rr24.life.sass from that directory's gen.sh, and
lowering.sm121a.rr24.life.sass from its gen-life.sh, which runs ptxas and
nvdisasm 13.5 in the same pinned image and records their versions in
lowering.sm121a.rr24.life.tool-version.txt. Its columns are GPR, PRED and
UGPR, with no UPRED.

liverange/defsuses.sm_90.wide.sass and defsuses.sm_121a.wide.sass are
defsuses.cu disassembled by nvdisasm 13.5 with --life-range-mode wide,
which marks each register an instruction reads (v), writes (^) or both
(x). TestDefsUsesAgreesWithWideLifeRanges holds DefsUses to those marks
instruction by instruction. The kernels exercise the opcodes the wait
classifier most often met outside the covered subset: LEA, ULEA, FSETP,
FSEL, FMNMX, MUFU, FCHK, HADD2, VIMNMX, IMNMX and USHF. div64_probe's
64-bit division subroutines add the forms of IADD, IMAD and SEL that write
a carry-out or name register pairs, USEL, and RET, which reads the pair
holding its return address. mulhi_probe adds IMAD.HI.U32 without a
carry-out, whose addend is a pair too: ptxas loads c into its high
register and zeroes the low one. liverange/defsuses.sm_121a.bbcfg.dot is
nvdisasm -bbcfg -poff of the same sm_121a build, which draws each
subroutine as a cluster of its own; TestSubroutineMatchesNvdisasm holds
the blocks a CALL enters to those clusters. gen.sh records them, and
liverange/tcgen05.cta1.sm_100a.wide.sass, the same listing of
tcgen05.cta1.sm_100a.ptx assembled by ptxas
13.5 for sm_100a, the only witness for R2UR. These were recorded with the
commands in gen.sh on a linux/arm64 host with CUDA 13.5 (V13.5.37)
installed, not in the image; rerunning those commands there reproduces
them byte for byte. The image itself has not been run on them.

liverange/convert.sm_90.wide.sass, convert.sm_121a.wide.sass and
convert.sm_121a.ftz.wide.sass are convert.cu recorded the same way, the
last built with -ftz=true. Their kernels hold the opcodes the wait census
next met outside the covered subset in our kernels: F2FP, F2F, F2I, I2F,
I2FP, FRND, IABS, FLO, BREV, IDP.4A, VOTE, VOTEU, UPOPC, MATCH, REDUX,
ATOMS, LDGSTS, LDGDEPBAR, DEPBAR.LE, R2P, CGAERRBAR, and the
WARPSYNC.COLLECTIVE and ENDCOLLECTIVE around a vote in divergent code. Each is covered only with
the modifiers these listings show. nvdisasm marks no predicate R2P PR
writes, so TestR2PDefinesItsMaskPredicates checks those against how
bits_probe reads them. HMMA stays outside the subset: covering it would also
let the reordering model move tensor instructions. They were recorded on
the same host as defsuses.cu, with the same commands.

liverange/f2i64.sm_90.wide.sass and f2i64.sm_121a.wide.sass are f2i64.cu
recorded the same way, on the same host. They hold F2I.U64.TRUNC and
F2I.S64.TRUNC, which write a register pair from one source register;
building with -ftz=true changes neither spelling. Those two spellings are
the whole of the 64-bit coverage: F2I to a 64-bit integer with another
rounding (F2I.U64, F2I.U64.FLOOR, F2I.U64.CEIL and the signed forms, which
the _rn, _rd and _ru intrinsics give), with FTZ or NTZ, or with a second
type stays outside the subset, as does F2I with a 64-bit float source. The unsigned form is also what the 64-bit
division subroutine of div64/div64.cu converts with: div64/div64.cubin.hex
and div64/div64.sass are that kernel built by div64/build.sh with CUDA
13.5 on the same host, the cubin as hex text and the listing from
nvdisasm -hex.

liverange/batchargmax.sm_121a.wide.sass is BatchArgmax, from
examples/llama-infer/forward.cu, as NVRTC built it for a Llama-3.2-1B f32
serving capture on GB10 (sm_121, CUDA 13.5): module 0000 of the capture,
SHA-256 63b4a21a086eae5e84e2f1e2f94ab7662546c0c651230af7bc5d84134ff636a7.
It is the listing's header and BatchArgmax's whole text section from

	nvdisasm -c --print-life-ranges --life-range-mode wide module.cubin

with nothing changed. It holds WARPSYNC.ALL and BREAK.RELIABLE, with and
without a predicate operand.

# Wait fixtures

waits/causalflashattentiondecode.sm_121.sass is `nvdisasm -c` of module
0001 of the same capture (SHA-256
c8e82bb2bb9e47b90334fb1b0968656af82e1cc2a9cf34d25dd282279377293f), which
holds CausalFlashAttentionDecode alone. waits/spin.sm_121a.sass is spin.cu
built for sm_121a and disassembled by nvdisasm 13.5; waits/gen.sh records
it, and it was recorded as the life-range witnesses were.
waits/call.sm_121a.sass is call.cu, whose waits call subroutines, recorded
the same way, and waits/call.sm_121a.bbcfg.dot is nvdisasm -bbcfg -poff of
the same build. TestWaitsOfRealKernels classifies the loops of all three
and of BatchArgmax; TestSubroutineMatchesNvdisasm checks the subroutines
of call.cu against the graph.

waits/bounded.sm_121a.sass is bounded.cu, one kernel per wait class,
recorded the same way with nvcc 13.5 (V13.5.37) -O3.
waits/bounded.mutant.sm_121a.sass is nvdisasm -c of that cubin after
waits/mutate.py overwrote two instructions of bounded: the UISETP that
compares %globaltimer with the deadline became the cubin's own NOP, and
the back edge BRA.U !UP0 became BRA.U, taken always. The two listings
differ in those two lines alone.
waits/bounded.sm_121a.cubin.hex (SHA-256
178a1fe37150be42442edde4e50380ea43f3868b9e9d77d104e1477f5bf00c24) and
waits/bounded.mutant.sm_121a.cubin.hex (SHA-256
dd626bf220c9e651d1a6db65339b9fb7876b8836f56362d4565b4cca3cea6795) are
the two cubins, xxd -p encoded; TestContractWaits derives the waits clause
from them.
waits/abortpoll.sm_121a.sass is abortpoll.cu, the serve megakernel's
grid-barrier loop cut down, recorded as bounded.cu was but on a
linux/arm64 host with CUDA 13.5 (V13.5.37) installed, not in the image.
In both kernels the compiler folds the every-64th-poll read of the abort
word into one exit predicate, set false or from that read; with the
deadline deleted, no exit depends on the spin count alone, and
TestWaitsAbortPoll holds the wait to unbounded, not counted.
waits/jumptable.sm_121a.sass is jumptable.cu, recorded the same way: a
spin in each case of a switch that ptxas compiles to a jump table, an
indirect BRX or BRXU whose targets nvdisasm names in a BRANCH_TARGETS
annotation, as the serve megakernel's switch on its row count does.
TestWaitsJumpTable holds its six waits to bounded, and to unbounded with
the deadline deleted.

# Effect fixtures

effects-sm90.cu, effects-sm90.cubin.hex and effects-sm90.sass are copies of
../../../obs/cudaprof/testdata/kernels.{cu,cubin.hex,sass}, which that
directory's gen.sh builds for sm_90 with CUDA 13.4. TestParamLayout reads the
cubin's EIATTR_PARAM_CBANK and EIATTR_KPARAM_INFO records against the
signatures in the source.

effects-sm90-ds4.sass holds four functions (ds4_moe_expert_dispatch,
ds4_smem_stage_matvec, ds4_q8_0_matvec, ds4_iq2_scalar) cut from
../../../../../examples/nvidia/ptx-sass-trace/testdata/kernels.sass, and effects-sm121.sass
four (FusedRMSNormQKV, SwiGLU, LinearGEMV, EmbeddingLookup) from
examples/nvidia/llama-infer/forward.sass in the repository root, which
gen.go there compiles with NVRTC. Each keeps
its listing's header and whole text sections; the "//##" line-info comments
were dropped and nothing else changed. The sm_121 listing predates the bias
parameters forward.cu now gives FusedRMSNormQKV, so its parameters are the
older ones.

# Loaded-image target fixtures

target-13.5-sm_120.cubin.hex is the cubin nvcc 13.5 builds from

    extern "C" __global__ void k(int *p) { *p = 42; }

with `-cubin -arch=sm_120`. target-13.5-sm_120-loaded-cc121.cubin.hex and
target-13.5-sm_120f-loaded-cc121.cubin.hex are the module images a CUDA 13.5
driver (580.173.02) held after cuModuleLoadData of the sm_120 and sm_120f
builds on a compute capability 12.1 device (NVIDIA GB10), as cudaprof capture
recorded them on 2026-11-14. Each differs from its input in one byte, the
e_flags SM byte at offset 49 (120 on disk, 121 loaded). sm_121 and sm_121a
images loaded unchanged; sm_120a, sm_110 and sm_100f did not load. cuBLASLt
13.10's sm_120 images show the same one-byte rewrite in a serving capture.

# Toolkit note fixtures from library images

Each of these is a synthesized ELF64 CUDA image whose only content section is
a .note.nv.tkinfo section copied byte for byte from a real image, with that
image's e_ident, e_machine, e_version and e_flags:

- tkinfo-ptxas-12.9-finalizer-loaded-cc121.cubin.hex: a CUTLASS kernel
  cuBLASLt 13.10 loaded during a Llama-3.2-1B bf16 serving capture on a
  compute capability 12.1 device: a finalizer 13.4 note with no -arch option and a ptxas
  12.9 note with version word 129 and -arch sm_120. e_flags is as loaded
  (SM 121; see the loaded-image target fixtures).
- tkinfo-nvjet-127-sm121.cubin.hex and tkinfo-nvjet-unpadded-sm121.cubin.hex:
  two nvjet kernels from the same capture. The notes are written by "cublas"
  "12.x", carry version word 127 and no -arch option. In the second the
  descriptor is 0x6a bytes and ends unpadded at the section's end.
- tkinfo-ptxas-12.7-finalizer-sm120.cubin.hex: ELF 1263 of
  libcublas.so.13.10.0.20 (cuobjdump -xelf): a finalizer 13.4 note and a
  ptxas 12.7 note with version word 127 and -arch sm_120.

Across the 7810 ELF images of libcublas and libcublasLt 13.10 and the two
captures (9345 notes), the version word is 2, 127 or 129, and every note
has the six fields this package reads.

tkinfo-nvasm-13.0-sm75.cubin.hex is built the same way from ELF 6284 of
libcublasLt.so.13.10.0.20 (cuobjdump -xelf, named sm_75): one note by
"nvasm_internal" 13.0 whose options read "-typ elf64 -arch SM75 -novliw
-opext none -smode none". All 60 such notes in libcublasLt 13.10 spell the
target SM75 or SM80, on images whose header and cuobjdump name agree.
