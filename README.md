# Myers Diff Algorithm

A line diff tool in plain Python, built on the linear-space Myers O(ND)
algorithm, with optional character-level highlights for changed lines.

## What it is

This is coursework (a course assignment). `src/main.py` is the
implementation; `myers.toml` and the `samples/` files came with the
assignment. The program finds a minimal line diff between two files by
computing their longest common subsequence with Myers' "middle snake"
divide-and-conquer method, which needs O(N) memory. In `highlight` mode it
also runs the same algorithm on the characters of each changed line pair and
prints which character ranges changed.

Details:

- Files are compared as raw bytes, so `\r\n` and `\n` line endings count as
  different and invalid UTF-8 does not crash it.
- Within a change block, all deletions are printed before insertions.
- Character ranges count Unicode code points (an emoji is one character) and
  are written as `start-end` with `end` excluded; `.` means no change.
- A bad command line or unreadable file exits with code 2 and prints nothing
  on stdout.

`src/main.py` is heavily commented, including a worked trace of the middle
snake search.

## Tech stack

Python 3, standard library only.

## How to run

```sh
python src/main.py lines     OLD_FILE NEW_FILE   # line diff
python src/main.py highlight OLD_FILE NEW_FILE   # line diff + changed-character ranges
```

Example with the included samples:

```console
$ python src/main.py highlight samples/config_old.txt samples/config_new.txt
 server:
-  port = 8000
+  port = 8080
? 11-12 | 11-12
   host = localhost
-  debug = true
+  debug = false
? 10-13 | 10-14
```

Each line starts with a space (kept), `-` (only in the old file) or `+`
(only in the new file). In highlight mode the n-th `+` line of a change block
is paired with the n-th `-` line, and the `?` line after it gives the changed
character ranges in the old line and the new line.
