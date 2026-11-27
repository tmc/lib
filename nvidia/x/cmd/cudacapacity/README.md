# CUDA capacity probe

Run `cudacapacity -uuid "$GPU_UUID" -capability 12.1` for GB10 or use
`-capability 10.3` for GB300. The command requires an existing Linux
`gpu-lock` lease and `CUDA_VISIBLE_DEVICES` set to the exact assigned UUID.

The command verifies the inherited lease and the device before retaining
a primary CUDA context. It prints one line with free and total ordinary
CUDA memory in bytes, after popping the context, releasing its reference
and verifying the lease again. Treat any nonzero exit as a failed
preflight. The operator chooses the minimum free-memory threshold.
