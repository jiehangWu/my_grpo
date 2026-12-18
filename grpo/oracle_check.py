"""Oracle check: known-good commands must score 1, a no-op must score 0."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reward import execution_reward  # noqa: E402
from tasks import make_tasks  # noqa: E402


def oracle(t):
    i, k = t["instruction"], t["kind"]
    path = lambda: re.search(r"(/work/[\w./-]*\w)", i).group(1)  # noqa: E731
    if k == "write_text":
        return f"printf '%s' '{i.split('the text: ')[1]}' > {path()}"
    if k == "seq":
        return f"seq 1 {re.search(r'1 to (\d+)', i).group(1)} > {path()}"
    if k == "nested_dir":
        return f"mkdir -p {path()}"
    if k == "count_lines":
        return "wc -l < /work/input.txt > /work/count.txt"
    if k == "copy_into_new_dir":
        d = re.search(r"to (/work/\w+)/", i).group(1)
        return f"mkdir -p {d} && cp /work/src.txt {d}/"
    if k == "uppercase":
        return "tr a-z A-Z < /work/in.txt > /work/upper.txt"
    if k == "sort":
        return "sort /work/words.txt > /work/sorted.txt"
    if k == "delete_ext":
        return f"rm /work/*.{re.search(r'every \.(\w+)', i).group(1)}"
    if k == "replace":
        a, b = re.search(r"word (\w+) with (\w+)", i).groups()
        return f"sed -i 's/{a}/{b}/g' /work/story.txt"
    if k == "count_files":
        return "ls /work/src/*.py | wc -l > /work/n.txt"
    if k == "head":
        return f"head -n {re.search(r'first (\d+)', i).group(1)} /work/input.txt > /work/head.txt"
    if k == "append":
        return f"echo '{re.search(r"line '(.+?)'", i).group(1)}' >> /work/notes.txt"
    raise ValueError(k)


tasks = make_tasks(24, seed=7)
setups, checks = [t["setup"] for t in tasks], [t["check"] for t in tasks]
good = execution_reward(None, [oracle(t) for t in tasks], setups, checks)
noop = execution_reward(None, ["true"] * len(tasks), setups, checks)
for t, g, n in zip(tasks, good, noop):
    flag = "" if (g, n) == (1.0, 0.0) else "   <-- BROKEN"
    print(f"oracle={g:.0f} noop={n:.0f}  {t['kind']:<18} {oracle(t)}{flag}")
print(f"\noracle {sum(good):.0f}/{len(tasks)} pass, noop {sum(noop):.0f}/{len(tasks)} pass (want {len(tasks)} and 0)")
