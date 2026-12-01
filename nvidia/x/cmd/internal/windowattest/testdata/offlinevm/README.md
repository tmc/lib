# Offline paired replay guest

This command runs the paired-window adapter in a disposable Linux guest. The
service owner pins the hypervisor, firmware, read-only boot image, bootstrap,
bound adapter, job manifest, and input media independently before launch.
Launch with no default configuration or devices, no NIC, a disposable overlay,
read-only input block devices, and a private serial log. Do not attach host
filesystems, GPU devices, a control socket, a network, or signing keys. The
bootstrap also refuses visible network links other than loopback and known GPU
or vsock device nodes. The host must independently check the actual VM device
graph and close the guest before accepting its result.

## Build and bind

From the command module with the normal local Go workspace configured:

```sh
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -o "$scratch/offlinevm" ./internal/windowattest/testdata/offlinevm
python3 ./internal/windowattest/testdata/offlinevm/bind-profile.py \
  "$reviewed_template" "$reviewed_template_sha256" "$reviewed_config" "$scratch/adapter.py"
```

The input template is the independently reviewed paired-load snapshot adapter
`site-window-verifier.py.in`. The configuration uses that adapter's existing
observer, approval, verifier UID, evidence roots, tool and runtime fields.
Omit the nested Bubblewrap tool from the offline configuration. The binder
checks the template bytes and expected substitution sites, retains signed
envelope, observer, coverage and closure checks, and replaces only snapshot
presentation and subprocess plumbing. The environment and bounded scratch come
from the guest. The adapter still runs OpenSSH signature verification, exact
`cudaprof campaign-evidence`, and exact `cudavet evaluate paired-evidence-digest`
in that order. The adapter refuses the signed operator UID as the verifier UID.

Mount the media read-only inside the guest. Give the trusted bootstrap the
mount directory, the relative job filename, and its externally supplied
lowercase SHA-256. The `agy-offline-replay-job/v1` JSON object has:

- Positive dedicated `uid` and `gid`.
- Absolute canonical `interpreter`, `adapter`, `campaign`, and `signed_window`
  destinations, plus the exact physical `gpu_uuid` declared by the job.
- `files`, an array with a relative `source` on the input media, an absolute
  canonical `target` in the guest root, a lowercase `sha256`, and an
  `executable` boolean for each file. Include the pinned Python interpreter
  and its standard library and ELF runtime closure, the adapter, the original
  campaign and signed window, all signed evidence at its original paths,
  the public allowed-signers file, and independently pinned runtime
  dependencies and tools. Project the tools at both the configured paths
  and at `/replay-tools/ssh_keygen`, `/replay-tools/cudaprof`, and
  `/replay-tools/cudavet` when those paths differ. Duplicate source bytes are
  allowed under different targets. Provide library files at the actual
  loader paths.

The bootstrap opens inputs beneath the read-only media without following
symlinks or crossing mounts. It verifies the bytes it copies to an isolated
staging root. It creates new mount, PID, network, IPC, and UTS namespaces,
makes the projected root read-only, and gives the child a namespace-only
read-only proc, a minimal read-only dev, and a private bounded tmpfs. Mount
setup occurs before dropping the real, effective, and saved IDs and groups.
The child has empty capability sets, no-new-privileges, and only the standard
descriptors at exec. Replay output is bounded on disk and at the result pipe.
Refusals emit `OFFLINE_REPLAY_FAILED` with a nonzero status.

After the VM has shut down, run the existing independently reviewed serial
checker with the observed QEMU exit code, independently computed expected
canonical result bytes, and exact retained serial log. The expected five-field
result binds the campaign, plan, GPU UUID, and evidence digest. The guest
emits one `AGY_OFFLINE_RESULT` line only after the bound adapter accepts its
inputs and exits successfully. Sign only outside the guest.

## Tests

```sh
go test -race -count=1 ./internal/windowattest/testdata/offlinevm
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go vet ./internal/windowattest/testdata/offlinevm ./internal/windowattest/testdata/offlinevm/fixture
```

The included CPU-only guest probe stands in for the interpreter and checks
the kernel-enforced UID, groups, capabilities, proc view, read-only
projections, writable scratch and canonical output. Its fixture intentionally
substitutes a synthetic interpreter and carries no valid signed window.
An approved original signed capture and exact independently pinned replay
tools are required for production evidence.
