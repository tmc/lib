# Third-Party Fixture Sources and Licenses

This directory holds `sm_121a` cubin fixtures (stored as hex text `*.cubin.hex`)
and `nvdisasm -hex` listings (`*.sass`) compiled offline from public open-source
Triton and CuTeDSL kernel sources. No cuBLAS, cuDNN, or proprietary NVIDIA SDK
library binaries are included.

- **Triton fixtures (`triton_add_*`):** Redistributable under the MIT License
  (both source and `triton` compiler).
- **CuTeDSL source (`cutedsl_add.py`):** The Python source (`cutedsl_add.py`)
  is BSD-3-Clause, while compiled `.cubin.hex` and `.sass` outputs produced by
  `nvidia-cutlass-dsl` under the NVIDIA Software License Agreement (SLA) are
  **not distributed** here pending EULA review (run `./gen.sh` locally on a host
  with `nvidia-cutlass-dsl` installed to materialize them).

## 1. Triton Fixtures (`triton_add_vec4`, `triton_add_scalar`)

- **Source:** [triton_add.py](triton_add.py), from `https://github.com/triton-lang/triton`
  tag `v3.7.1` (`python/tutorials/01-vector-add.py`, `add_kernel`).
- **Source & Compiler License:** MIT License (`triton` compiler and tutorial source; redistributable).

```text
Copyright 2018-2020 Philippe Tillet
Copyright 2020-2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software,
and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## 2. CuTeDSL Fixtures (`cutedsl_add_vec4`, `cutedsl_add_scalar`)

- **Source:** [cutedsl_add.py](cutedsl_add.py), adapted from
  `https://github.com/NVIDIA/cutlass` commit `dc45f97`
  (`examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_apply.py`,
  with `coalesced_ldst_bytes` parameterized as a `Constexpr` argument).
- **Source License:** BSD-3-Clause (`SPDX-License-Identifier: BSD-3-Clause`).
- **Compiler Toolchain & Redistribution Status:** Compiled offline
  (`CUDA_VISIBLE_DEVICES=""`) for NVIDIA GPU target `sm_121a` using
  `nvidia-cutlass-dsl`, which is governed by the NVIDIA Software License
  Agreement for NVIDIA CUTLASS DSLs (output targets NVIDIA GPUs only, and no
  `nvidia-cutlass-dsl` package files or runtime libraries are included here).
  Redistribution of the compiled `cutedsl_add_*.{cubin.hex,sass}` outputs is
  pending EULA review; keep them out of any Lane 229 release until decided.

```text
Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
