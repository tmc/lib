# numa.sh holds the NUMA helpers measure-node.sh sources. SYSNODE names
# the sysfs node directory (default /sys/devices/system/node); tests point
# it at a fixture.

# remote_node prints the first NUMA node with CPUs other than $1, or
# nothing and a nonzero status if there is none. A node without CPUs, such
# as a GPU's memory exposed as a node, cannot be a remote host node.
remote_node() {
	for d in "${SYSNODE:-/sys/devices/system/node}"/node[0-9]*; do
		[ -d "$d" ] || continue
		n=${d##*/node}
		[ "$n" = "$1" ] && continue
		[ -n "$(tr -d ' \n' <"$d/cpulist" 2>/dev/null)" ] || continue
		echo "$n"
		return 0
	done
	return 1
}
