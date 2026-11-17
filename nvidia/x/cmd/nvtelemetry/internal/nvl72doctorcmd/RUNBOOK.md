# Rack cubin preflight runbook

This runbook checks, on one GB300 NVL72 compute tray, that every rack
kernel cubin built on our side loads on every GPU of the tray, and that
cubins built for other architectures are refused. It launches no kernel.
It is the device step of lane 84 and the preflight of the first rack run
(lane 86).

It takes under five minutes. It needs one compute tray (4 GPUs) with a
CUDA 13.x driver, a POSIX shell and `sha256sum` or `shasum`. It installs
nothing and needs no CUDA toolkit on the tray. Run it under the site's
GPU reservation, as any GPU job.

## 1. Build the bundle (build host, no GPU)

On a Linux host with the CUDA 13.5 toolkit, from a clean checkout of the
commit to test, in the `nvidia` module:

    go run ./x/cmd/nvl72doctor -build-cubins ../rack-cubins -nvcc /usr/local/cuda-13.5/bin/nvcc
    go run ./x/cmd/runbook pack -plan ../rack-cubins/plan.json -o ../rack-bundle -module . -platform linux/arm64
    go run ./x/cmd/runbook validate -bundle ../rack-bundle/bundle-*

Expected from the first command, and exit status 0:

    pass sm_103a: 21 cubins, Cuda compilation tools, release 13.5, V13.5.37
      declared waits: 16 kernels
      not_run contract: 21 kernels
      no device build rack_fanout: host emulation only: ...

and the same three-line summary for sm_100a and sm_121a. Expected from
`validate`: five `pass bundle ...` lines and no `fail`.

The bundle is `bundle-<commit>-<date>/`, about 34 MB. Copy that directory
to the tray.

## 2. Run it (one GB300 compute tray)

    cd bundle-<commit>-<date>
    RUNBOOK_LABEL="gb300 tray" RUNBOOK_DENY=/path/to/site-terms.txt sh run.sh --results ../rack-cubin-results

`RUNBOOK_DENY` is optional: a file of site terms, one per line, that must
not appear in the results. Keep it out of the bundle and the results.
The results directory must not exist yet.

Expected output:

    PASS 00-cubins
    PASS 01-control-sm100a
    PASS 02-control-sm121a
    redaction pass ...

and exit status 0.

## 3. What the results say

`rack-cubin-results/preflight/cubins.json`:

- `status`: `PASS`.
- `cuda_driver_version`: 13000 or higher (13000 is CUDA 13.0).
- `devices`: `["10.3", "10.3", "10.3", "10.3"]`.
- `toolkit`: `Cuda compilation tools, release 13.5, V13.5.37`.
- `records`: 84, one per cubin (21) and GPU (4). Each has `target`
  `sm_103a`, `target_ok` true and `load` `"ok"`.

`rack-cubin-results/steps/01-control-sm100a/cubins.json` and
`.../02-control-sm121a/cubins.json`: `status` `PASS`, every record
`target_ok` false. Their `load` fields are what the driver did with the
other architecture's cubin. For sm_121a we expect
`CUDA_ERROR_NO_BINARY_FOR_GPU`. For sm_100a on a 10.3 GPU we do not know:
NVIDIA documents that `sm_100a` code runs only on 10.0, but ptxas writes
the same ELF header for sm_100 and sm_100a, so the driver may load it.
Either answer is useful; neither fails the run.

## 4. If it fails

| Output | Meaning | What to do |
|---|---|---|
| `run.sh: manifest check failed; not starting` | the bundle changed in transit | copy it again |
| `FAIL 00-cubins` with `driver supports CUDA 12.x` | the driver is older than CUDA 13 | send the results; we rebuild with an older toolkit |
| `FAIL 00-cubins` with `may not run on compute capability` | the GPUs are not 10.3 | check that the job landed on a GB300 tray |
| `FAIL 00-cubins` with `load: ...` | the driver refused a cubin it should run | send the results: this is the finding |
| `FAIL 01-...` or `02-...` with `was not refused` | the target check did not fire | send the results |
| `NOT_RUN` on a step | an earlier preflight step failed | read that step's reason |
| `redaction fail` | a site term or identifier is left | do not send; tell us the class from `redaction.json` |

## 5. What to send back

The whole `rack-cubin-results/` directory, as a tar file, after
`redaction pass` and your own review of `redaction.json`. It holds no
host names, addresses, GPU UUIDs or paths. Nothing else is needed: the
driver version, compute capabilities and every load result are in the
JSON files.

On our side, `runbook validate -bundle <bundle> -results <results>`
checks the returned tree.
