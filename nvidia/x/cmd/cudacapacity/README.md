# CUDA capacity probe

Run `cudacapacity -uuid "$GPU_UUID" -capability 12.1` for GB10 or use
`-capability 10.3` for GB300. The command requires an existing Linux
`gpu-lock` lease and `CUDA_VISIBLE_DEVICES` set to the exact assigned UUID.

The command verifies the inherited lease and the device before retaining
a primary CUDA context. It prints one line with free and total ordinary
CUDA memory in bytes, after popping the context, releasing its reference
and verifying the lease again. Treat any nonzero exit as a failed
preflight. The operator chooses the minimum free-memory threshold.

Older canonical gpu-lock versions omit the process group from the owner
record. This layout requires the probe to be a descendant of the holder's
direct command child, whose PID must be the probe's actual process-group ID.
The command and probe must stay in the holder's session and the holder must
be outside that process group. The probe checks live process start times and
the exact owner record again before creating the CUDA context and after
releasing it. An explicit invalid process group or an orphaned owner fails
preflight.
