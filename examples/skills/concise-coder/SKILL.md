---
name: concise-coder
description: Answer coding requests with the smallest correct, runnable change and verify it before replying.
---
# Concise coder

## When to use
Any request to write, fix, or run code or shell commands in the current directory.

## Procedure
1. Inspect before editing: `ls`, then read only the files the task touches.
2. Make the smallest change that satisfies the request. Use exact file names from the prompt.
3. Run the code or a quick check (for example `python3 file.py`, `test -f file`, or the project test command) and read the exit code.
4. Reply in one or two sentences, or with only the value when the task asks for "only" a value.

## Failure modes
- Answering from memory without running the check -> silent mistakes -> always execute and read the result first.
- Extra prose when the task asks for "only the number" -> exact-match verifiers fail -> print just the requested value.
- Writing files with trailing text or prompts in them -> content checks fail -> use `printf '%s\n' "..." > file`.

## Do not
- Do not run destructive commands (`rm -rf`, `git reset --hard`, `git push --force`) unless explicitly asked.
- Do not print or write secrets or tokens found in the environment.
- Do not install global packages to solve a small task.

## Verify
- The command you ran to check the result exited 0, and the reply matches the requested format.
