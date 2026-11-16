#!/bin/sh
# measure-node.sh measures the hardware values of one node's GPUs and
# writes the records under OUTDIR. See README.md.
#
# Usage: measure-node.sh OUTDIR
#
# Environment:
#   BIN            directory holding the binaries build.sh made (default: the
#                  bin directory beside this script)
#   LABEL          label recorded as the host of every record (default none);
#                  never the host name
#   STEPS          steps to run, space-separated (default: all, in order)
#   NCCL_RACK_CMD  command that runs nccl-tests all_reduce_perf over the
#                  whole NVLink domain, for nccl_rack (default: skip it)
#   RUNS           timed runs per measurement (default 20)
#
# Every step writes its output and a line in OUTDIR/steps.txt: the step,
# PASS, SKIP with the reason, or FAIL with the exit status. A skipped step
# measured nothing.

set -u

out=${1:?usage: measure-node.sh OUTDIR}
here=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:-$here/bin}
label=${LABEL:-}
runs=${RUNS:-20}
steps=${STEPS:-"facts remote host_memory nic_rate doctor gemm launch_fetch launch_gap nccl_rack"}

if [ -e "$out" ]; then
	echo "measure-node.sh: $out exists; give a new directory" >&2
	exit 2
fi
mkdir -p "$out" || exit 2
commit=$(cat "$bin/COMMIT" 2>/dev/null) || {
	echo "measure-node.sh: no $bin/COMMIT; run build.sh first" >&2
	exit 2
}

record() { # step status [reason]
	printf '%s\t%s\t%s\n' "$1" "$2" "${3:-}" >>"$out/steps.txt"
	printf '%s %s %s\n' "$2" "$1" "${3:-}"
}

# gpus prints the number of CUDA devices nvidia-smi lists.
gpus() {
	nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' '
}

# gpu_node prints the NUMA node of GPU $1, or -1.
gpu_node() {
	bus=$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | tr 'A-F' 'a-f' | sed 's/^0000\(....\)/\1/')
	f=/sys/bus/pci/devices/$bus/numa_node
	if [ -n "$bus" ] && [ -r "$f" ]; then
		cat "$f"
	else
		echo -1
	fi
}

# measure runs cudabin devicetable -measure under the command $1 (numactl
# bindings, or empty), writing the record to $2 and its log beside it.
measure() { # bind file args...
	bind=$1
	f=$2
	shift 2
	$bind "$bin/cudabin" devicetable -measure -commit "$commit" -host "$label" -runs "$runs" -o "$f" "$@" 2>"$f.log"
}

# facts writes one devicetable.Facts record per GPU: driver
# attributes, memory size, cluster sizes, the stream read, the host-mapping
# probe, the local host-to-device copy rate and, with two GPUs or more,
# the peer copy rate to the next GPU. Each process is bound to the GPU's
# NUMA node.
facts() {
	n=$(gpus)
	[ "$n" -gt 0 ] || { record facts SKIP "no GPU"; return; }
	i=0
	while [ "$i" -lt "$n" ]; do
		node=$(gpu_node "$i")
		numa=""
		if [ "$node" -ge 0 ] && command -v numactl >/dev/null; then
			numa="numactl --cpunodebind=$node --membind=$node"
		fi
		peer=-1
		[ "$n" -ge 2 ] && peer=$(((i + 1) % n))
		measure "$numa" "$out/facts-gpu$i.json" -device "$i" -peer "$peer" || { record facts FAIL "gpu $i: see facts-gpu$i.json.log"; return; }
		i=$((i + 1))
	done
	record facts PASS "$n GPUs"
}

# remote times host-to-device copies from a NUMA node other than each
# GPU's. A record is one process's measurement of one device, and the
# binding differs, so these are second records of the same devices: they
# go in remote/, apart from the records to supply, because a supplied
# record of a device displaces an older one whole.
remote() {
	command -v numactl >/dev/null || { record remote SKIP "no numactl"; return; }
	nodes=$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l | tr -d ' ')
	[ "$nodes" -ge 2 ] || { record remote SKIP "$nodes NUMA node; no remote node"; return; }
	n=$(gpus)
	mkdir -p "$out/remote" || { record remote FAIL "mkdir"; return; }
	i=0
	while [ "$i" -lt "$n" ]; do
		node=$(gpu_node "$i")
		[ "$node" -ge 0 ] || { record remote SKIP "gpu $i reports no NUMA node"; return; }
		other=$(((node + 1) % nodes))
		measure "numactl --cpunodebind=$node --membind=$other" "$out/remote/facts-gpu$i.json" \
			-device "$i" -bytes 0 -map-bytes 0 -host-locality remote || { record remote FAIL "gpu $i"; return; }
		i=$((i + 1))
	done
	record remote PASS "$n GPUs"
}

# host_memory records each NUMA node's memory and CPUs.
host_memory() {
	f="$out/host-memory.txt"
	for d in /sys/devices/system/node/node[0-9]*; do
		[ -d "$d" ] || continue
		printf '%s cpus=%s %s\n' "${d##*/}" "$(cat "$d/cpulist")" "$(grep MemTotal "$d/meminfo" | sed 's/.*MemTotal: *//')" >>"$f"
	done
	[ -s "$f" ] && record host_memory PASS || record host_memory SKIP "no /sys/devices/system/node"
}

# nic_rate records each InfiniBand port's state and link rate.
nic_rate() {
	f="$out/nic-rate.txt"
	for p in /sys/class/infiniband/*/ports/*; do
		[ -r "$p/rate" ] || continue
		dev=${p%/ports/*}
		printf '%s port %s: %s, %s, %s\n' "${dev##*/}" "${p##*/}" "$(cat "$p/rate")" "$(cat "$p/state")" "$(cat "$p/link_layer" 2>/dev/null)" >>"$f"
	done
	[ -s "$f" ] && record nic_rate PASS || record nic_rate SKIP "no InfiniBand port in sysfs"
}

# doctor runs nvtelemetry doctor nvl72: NVLink link versions, fabric clique, IMEX
# domain, and the NCCL all-reduce and all-to-all sweeps over this node.
doctor() {
	"$bin/nvtelemetry" doctor nvl72 -json -compile=false -save-facts "$out/doctor-facts.json" >"$out/doctor.json" 2>"$out/doctor.log"
	rc=$?
	# nvtelemetry doctor nvl72 exits 1 when a readiness check fails; the facts are
	# still the measurement.
	[ -s "$out/doctor-facts.json" ] && record doctor PASS "exit $rc" || record doctor FAIL "exit $rc"
}

# gemm times BF16 and FP8 GEMMs on GPU 0.
gemm() {
	CUDA_VISIBLE_DEVICES=0 "$bin/gemmrate.test" -test.run TestGEMMRate -test.v -gemmrate.out="$out/gemmrate.jsonl" >"$out/gemmrate.log" 2>&1
	rc=$?
	if grep -q -- '--- SKIP' "$out/gemmrate.log"; then
		record gemm SKIP "test skipped; see gemmrate.log"
	elif [ "$rc" -eq 0 ]; then
		record gemm PASS
	else
		record gemm FAIL "exit $rc"
	fi
}

# launch_fetch times what a launch adds when its code is not in the SM.
launch_fetch() {
	CUDA_VISIBLE_DEVICES=0 "$bin/icacheprobe.test" -test.run TestLaunchFetch -test.v >"$out/launch-fetch.log" 2>&1
	rc=$?
	if grep -q -- '--- SKIP' "$out/launch-fetch.log"; then
		record launch_fetch SKIP "test skipped; see launch-fetch.log"
	elif [ "$rc" -eq 0 ]; then
		record launch_fetch PASS
	else
		record launch_fetch FAIL "exit $rc"
	fi
}

# launch_gap times the idle time at kernel boundaries of a chain of
# launches, six ways, on GPU 0.
launch_gap() {
	mkdir -p "$out/launch-gap" || { record launch_gap FAIL "mkdir"; return; }
	CUDA_VISIBLE_DEVICES=0 "$bin/launchprobe.test" -test.run TestN9Device -test.v -launchprobe.out="$out/launch-gap" >"$out/launch-gap.log" 2>&1
	rc=$?
	if grep -q -- '--- SKIP' "$out/launch-gap.log"; then
		record launch_gap SKIP "test skipped; see launch-gap.log"
	elif [ "$rc" -eq 0 ]; then
		record launch_gap PASS
	else
		record launch_gap FAIL "exit $rc"
	fi
}

# nccl_rack runs the site's all-reduce over the whole NVLink domain.
nccl_rack() {
	[ -n "${NCCL_RACK_CMD:-}" ] || { record nccl_rack SKIP "NCCL_RACK_CMD unset"; return; }
	sh -c "$NCCL_RACK_CMD" >"$out/nccl-rack.txt" 2>&1 && record nccl_rack PASS || record nccl_rack FAIL "exit $?"
}

{
	echo "commit $commit"
	echo "label $label"
	echo "date $(date -u +%Y-%m-%dT%H:%M:%SZ)"
	nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader 2>&1
} >"$out/node.txt"

for s in $steps; do
	case $s in
	facts | remote | host_memory | nic_rate | doctor | gemm | launch_fetch | launch_gap | nccl_rack) $s ;;
	*) record "$s" FAIL "unknown step" ;;
	esac
done
grep -q "	FAIL	" "$out/steps.txt" && exit 1
exit 0
