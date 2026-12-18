"""Tiny shell tasks, each a mini Harbor task: instruction + setup + verifier.

Every task is a dict:
    instruction: what we ask the model to do (one bash command)
    setup:       bash run in a fresh container *before* the model's command
    check:       bash run *after* the model's command; exit code 0 == success

All tasks operate inside /work, which starts empty in every container.
"""

import random

WORDS = ["apple", "banana", "cherry", "delta", "echo", "falcon", "grape",
         "harbor", "igloo", "jungle", "kiwi", "lemon", "mango", "nectar"]
NAMES = ["notes", "data", "report", "log", "output", "result", "info", "todo"]


def _t_write_text(r):
    name, text = r.choice(NAMES), " ".join(r.sample(WORDS, r.randint(1, 3)))
    return dict(
        instruction=f"Create the file /work/{name}.txt containing exactly the text: {text}",
        setup="",
        check=f'[ "$(cat /work/{name}.txt)" = "{text}" ]',
    )


def _t_seq(r):
    n, name = r.randint(3, 12), r.choice(NAMES)
    return dict(
        instruction=f"Create /work/{name}.txt containing the numbers 1 to {n}, one per line.",
        setup="",
        check=f'[ "$(cat /work/{name}.txt)" = "$(seq 1 {n})" ]',
    )


def _t_nested_dir(r):
    path = "/".join(r.sample(WORDS, r.randint(2, 4)))
    return dict(
        instruction=f"Create the directory /work/{path} (including any missing parent directories).",
        setup="",
        check=f"[ -d /work/{path} ]",
    )


def _t_count_lines(r):
    k = r.randint(3, 20)
    return dict(
        instruction="Write the number of lines in /work/input.txt into /work/count.txt (just the number).",
        setup=f"seq 1 {k} > /work/input.txt",
        check=f'[ "$(tr -d " \\n" < /work/count.txt)" = "{k}" ]',
    )


def _t_copy_into_new_dir(r):
    d = r.choice(WORDS)
    return dict(
        instruction=f"Copy /work/src.txt to /work/{d}/src.txt. The directory /work/{d} does not exist yet.",
        setup=f'echo "{r.choice(WORDS)} {r.randint(0, 999)}" > /work/src.txt',
        check=f"cmp -s /work/src.txt /work/{d}/src.txt",
    )


def _t_uppercase(r):
    text = " ".join(r.sample(WORDS, 3))
    return dict(
        instruction="Write an uppercase copy of /work/in.txt to /work/upper.txt.",
        setup=f'echo "{text}" > /work/in.txt',
        check=f'[ "$(cat /work/upper.txt)" = "{text.upper()}" ]',
    )


def _t_sort(r):
    words = r.sample(WORDS, r.randint(4, 8))
    return dict(
        instruction="Sort the lines of /work/words.txt alphabetically and save the result to /work/sorted.txt.",
        setup=f"printf '%s\\n' {' '.join(words)} > /work/words.txt",
        check=f'[ "$(cat /work/sorted.txt)" = "$(printf \'%s\\n\' {" ".join(sorted(words))})" ]',
    )


def _t_delete_ext(r):
    ext, keep = r.choice([("log", "txt"), ("tmp", "md"), ("bak", "csv")])
    files = r.sample(WORDS, 3)
    mk = " ".join(f"/work/{f}.{ext} /work/{f}.{keep}" for f in files)
    gone = " && ".join(f"[ ! -e /work/{f}.{ext} ]" for f in files)
    kept = " && ".join(f"[ -e /work/{f}.{keep} ]" for f in files)
    return dict(
        instruction=f"Delete every .{ext} file in /work, but keep all other files.",
        setup=f"touch {mk}",
        check=f"{gone} && {kept}",
    )


def _t_replace(r):
    a, b = r.sample(WORDS, 2)
    return dict(
        instruction=f"In /work/story.txt, replace every occurrence of the word {a} with {b}, editing the file in place.",
        setup=f'printf "the {a} met a {a}\\nno {a} here\\n" > /work/story.txt',
        check=f'[ "$(cat /work/story.txt)" = "$(printf "the {b} met a {b}\\nno {b} here")" ]',
    )


def _t_count_files(r):
    n, m = r.randint(2, 7), r.randint(1, 4)
    return dict(
        instruction="Write the number of .py files in /work/src into /work/n.txt (just the number).",
        setup=(f"mkdir -p /work/src && for i in $(seq 1 {n}); do touch /work/src/f$i.py; done"
               f" && for i in $(seq 1 {m}); do touch /work/src/g$i.txt; done"),
        check=f'[ "$(tr -d " \\n" < /work/n.txt)" = "{n}" ]',
    )


def _t_head(r):
    k = r.randint(2, 5)
    return dict(
        instruction=f"Save the first {k} lines of /work/input.txt to /work/head.txt.",
        setup="seq 100 120 > /work/input.txt",
        check=f'[ "$(cat /work/head.txt)" = "$(seq 100 120 | head -n {k})" ]',
    )


def _t_append(r):
    line = " ".join(r.sample(WORDS, 2))
    return dict(
        instruction=f"Append the line '{line}' to the end of /work/notes.txt, keeping the existing content.",
        setup='printf "first\\nsecond\\n" > /work/notes.txt',
        check=f'[ "$(cat /work/notes.txt)" = "$(printf "first\\nsecond\\n{line}")" ]',
    )


TEMPLATES = [_t_write_text, _t_seq, _t_nested_dir, _t_count_lines, _t_copy_into_new_dir,
             _t_uppercase, _t_sort, _t_delete_ext, _t_replace, _t_count_files, _t_head, _t_append]


def make_tasks(n: int, seed: int) -> list[dict]:
    """n tasks, cycling through templates so every type is represented."""
    r = random.Random(seed)
    return [TEMPLATES[i % len(TEMPLATES)](r) | {"kind": TEMPLATES[i % len(TEMPLATES)].__name__[3:]}
            for i in range(n)]
