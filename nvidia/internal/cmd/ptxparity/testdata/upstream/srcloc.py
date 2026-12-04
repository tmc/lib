# srcloc.py PATTERN FILE...: print source file:line (from the last .loc)
# and count of instructions matching PATTERN, per PTX file. Detector-free;
# used to write site locators before any rule runs.
import collections, os, re, sys

pat = re.compile(sys.argv[1])
for path in sys.argv[2:]:
    files, loc, counts = {}, "-", collections.Counter()
    for line in open(path):
        s = line.strip()
        m = re.match(r'\.file\s+(\d+)\s+"([^"]*)"', s)
        if m:
            files[m.group(1)] = os.path.basename(m.group(2))
    for line in open(path):
        s = line.strip()
        m = re.match(r'\.loc\s+(\d+)\s+(\d+)', s)
        if m:
            loc = f"{files.get(m.group(1), m.group(1))}:{m.group(2)}"
        elif pat.search(s):
            counts[loc] += 1
    print(f"== {os.path.basename(path)[:90]}")
    for k, n in sorted(counts.items()):
        print(f"  {n:4d} {k}")
