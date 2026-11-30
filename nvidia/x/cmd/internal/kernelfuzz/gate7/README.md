# Gate 7 native evidence

## Separate-process correctness

**PASS** for the pinned A/B/A probe at signed revision `f65acd8169`. Route A
and NVBit ran the same fixture cubin in fresh, separate processes. All three
launch identities matched the pinned plan and joined across both receipts.
Every output matched the FP64 reference. NVBit recorded distinct basic-block
coverage for A and B and reproduced A's coverage on the final launch.

## Timing qualification

**UNMEASURED** on `sm_121`. The timing attempt at `fa60fd6921` used the
[worker runtime PATH](scored/process.go), which resolved NVBit's
`cuobjdump` invocation to CUDA 12.0. A CUDA 13.4 installation was outside
that PATH. The selected `cuobjdump` rejected `sm_121` before the NVBit worker
reported Ready.

One of ten planned arms was attempted. Zero arms were validated, zero
launches joined, and the null pair did not run. No scoring or retry occurred.
