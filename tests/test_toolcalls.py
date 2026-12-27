from harbor.models.trajectories import Trajectory

from atif_evals import toolcalls


def t(*calls):
    """calls: (function_name, arguments, output) per step."""
    steps = [{"step_id": 1, "source": "user", "message": "task"}]
    for i, (fn, args, out) in enumerate(calls, 2):
        steps.append({"step_id": i, "source": "agent", "message": "",
                      "tool_calls": [{"tool_call_id": f"c{i}", "function_name": fn, "arguments": args}],
                      "observation": {"results": [{"source_call_id": f"c{i}", "content": out}]}})
    steps.append({"step_id": len(steps) + 1, "source": "agent", "message": "All done, tests pass."})
    return Trajectory.model_validate({"schema_version": "ATIF-v1.5", "session_id": "s", "agent": {"name": "a", "version": "1"}, "steps": steps})


def test_commands_across_harnesses():
    tr = t(("bash_command", {"keystrokes": "pytest -q\n"}, "1 passed"),
           ("exec_command", {"cmd": "make test"}, "ok"),
           ("run_shell_command", {"command": "ls"}, "a b"),
           ("execute", {"command": "node x.js"}, "hi"),
           ("Bash", {"command": "cargo test"}, "ok"),
           ("read_file", {"file_path": "a"}, "text"))
    cmds = list(toolcalls.commands(tr))
    assert [c.text.strip() for c in cmds] == ["pytest -q", "make test", "ls", "node x.js", "cargo test"]
    assert cmds[0].output == "1 passed" and cmds[0].step_id == 2


def test_edits_by_tool_or_shell():
    tr = t(("Write", {"file_path": "a.py", "content": "x"}, ""),
           ("bash_command", {"keystrokes": "cat > b.py <<'EOF'\nx\nEOF\n"}, ""),
           ("bash_command", {"keystrokes": "sed -i 's/a/b/' c.py\n"}, ""),
           ("bash_command", {"keystrokes": "cat c.py\n"}, "b"),
           ("replace", {"file_path": "d.py", "old_string": "a", "new_string": "b"}, ""))
    assert [e.step_id for e in toolcalls.edits(tr)] == [2, 3, 4, 6]


def test_read_only_commands():
    assert toolcalls.read_only("cat a.py | head -5")
    assert toolcalls.read_only("ls -la && pwd")
    assert not toolcalls.read_only("python3 run.py")
    assert not toolcalls.read_only("pytest -q")


def test_final_message():
    assert toolcalls.final_message(t()) == "All done, tests pass."


def test_unlinked_step_output_goes_to_the_last_call():
    tr = Trajectory.model_validate({"schema_version": "ATIF-v1.5", "session_id": "s", "agent": {"name": "a", "version": "1"}, "steps": [
        {"step_id": 1, "source": "user", "message": "task"},
        {"step_id": 2, "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "a", "function_name": "bash_command", "arguments": {"keystrokes": "cd /app\n"}},
                        {"tool_call_id": "b", "function_name": "bash_command", "arguments": {"keystrokes": "pytest\n"}}],
         "observation": {"results": [{"content": "3 failed"}]}}]})
    assert [(c.text.strip(), c.output) for c in toolcalls.commands(tr)] == [("cd /app", ""), ("pytest", "3 failed")]


def test_fill_prompt_final_message_without_rendering_the_trajectory():
    from atif_evals import runtime
    p = runtime.fill_prompt("Mode {mode}: {description}\nLast: {final_message}", "m", "desc", t())
    assert p == "Mode m: desc\nLast: All done, tests pass."
    assert "task" in runtime.fill_prompt("{trajectory}", "m", "d", t())


def test_calls_are_ordered_within_a_step_and_runs_code_is_detected():
    tr = Trajectory.model_validate({"schema_version": "ATIF-v1.5", "session_id": "s", "agent": {"name": "a", "version": "1"}, "steps": [
        {"step_id": 1, "source": "user", "message": "task"},
        {"step_id": 2, "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "a", "function_name": "bash_command", "arguments": {"keystrokes": "cat > x.R <<'EOF'\nf <- 1\nEOF\n"}},
                        {"tool_call_id": "b", "function_name": "bash_command", "arguments": {"keystrokes": "Rscript x.R\n"}}]}]})
    [edit] = list(toolcalls.edits(tr))
    [_, run] = list(toolcalls.commands(tr))
    assert run.index > edit.index
    assert toolcalls.runs_code("rm -f out.txt; Rscript - <<'EOF'\nx\nEOF")
    assert toolcalls.runs_code("./build/app --check") and toolcalls.runs_code("python3 -m pytest")
    assert not toolcalls.runs_code("cat > a.py <<'EOF'\nprint(1)\nEOF") and not toolcalls.runs_code("ls -la")


def test_inline_interpreter_scripts_run_code():
    assert toolcalls.runs_code("python3 - <<'PY'\nimport json\nprint(1)\nPY")
    assert toolcalls.runs_code("perl - <<'PL'\nprint 1;\nPL")
    assert toolcalls.runs_code("cd /app && Rscript - <<'EOF'\nx\nEOF")


def test_read_only_knows_git_reads_and_file_tests():
    assert toolcalls.read_only("git status && git diff --stat && git log --oneline -3")
    assert toolcalls.read_only("test -f /app/out.txt && [ -s /app/out.txt ]")
    assert not toolcalls.read_only("git commit -m x") and not toolcalls.read_only("coqc plus_comm.v")


def test_scratch_redirects_are_not_edits_and_inspection_is_read_only():
    tr = Trajectory.model_validate({"schema_version": "ATIF-v1.5", "session_id": "s", "agent": {"name": "a", "version": "1"}, "steps": [
        {"step_id": 1, "source": "user", "message": "task"},
        {"step_id": 2, "source": "agent", "message": "", "tool_calls": [
            {"tool_call_id": "a", "function_name": "bash_command", "arguments": {"keystrokes": "sqlite3 db 'select 1' > /tmp/out.txt\n"}},
            {"tool_call_id": "b", "function_name": "bash_command", "arguments": {"keystrokes": "set -e; test -d /app && ls /app 2>/dev/null\n"}}]}]})
    assert list(toolcalls.edits(tr)) == []
    for c in ["sed -n '1,20p' a.py", "nl -ba a.py", "ps aux", "ss -ltn", "awk '{print $1}' a.txt", "set -e; test -f x"]:
        assert toolcalls.read_only(c), c
    assert not toolcalls.read_only("sed -i 's/a/b/' a.py") and not toolcalls.read_only("awk -i inplace '{print}' a")
    for c in ["", "\n", "C-c", "rm -f /tmp/x.ppm", "chmod +x run.sh", "kill %1", "mkdir -p /app/out"]:
        assert toolcalls.inert(c), c
    assert not toolcalls.inert("python3 run.py")


def test_edit_words_count_only_as_commands_and_agent_notes_are_scratch():
    def edits(cmd):
        tr = Trajectory.model_validate({"schema_version": "ATIF-v1.5", "session_id": "s", "agent": {"name": "a", "version": "1"}, "steps": [
            {"step_id": 1, "source": "user", "message": "task"},
            {"step_id": 2, "source": "agent", "message": "", "tool_calls": [
                {"tool_call_id": "a", "function_name": "bash_command", "arguments": {"keystrokes": cmd}}]}]})
        return list(toolcalls.edits(tr))
    assert not edits("oligotm -tp 1 -mv 50 -dv 2 ACGT")
    assert not edits("echo ok | tee /dev/stderr")
    assert not edits("echo note >> /app/.blackboard/0193.md")
    assert edits("mv a.py b.py") and edits("ls && cp x y") and edits("echo hi | tee out.txt")


def test_interpreters_by_full_path_run_code():
    assert toolcalls.runs_code("/usr/bin/python3 - <<'PY'\nprint(1)\nPY")
    assert toolcalls.runs_code("cd /app && /usr/local/bin/node x.js")


def test_printed_shell_syntax_is_not_execution_or_an_edit():
    assert toolcalls.read_only("printf '%s\\n' 'cat > fake.py; pytest -q'")
    assert not toolcalls.runs_code("echo python3 run.py")
    assert not toolcalls.runs_code("echo 'pytest -q; python test.py'")
    tr = t(("Bash", {"command": "echo 'cat > fake.py; mv x y'"}, ""))
    assert not list(toolcalls.edits(tr))


def test_read_only_rejects_execution_and_file_mutation_inside_inspection():
    assert not toolcalls.read_only("find . -exec pytest -q {} \\;")
    assert not toolcalls.read_only("find . -delete")
    assert not toolcalls.read_only("echo hi > task.txt")
    assert toolcalls.read_only("ls 2>/dev/null && echo 'all good; done'")
    assert toolcalls.runs_code("env TEST=1 /usr/bin/python3 -m pytest")
    assert not toolcalls.runs_code("cat > test.py <<'PY'\npython3 fake.py\nPY")
    assert toolcalls.runs_code("cat > test.py <<'PY'\nprint(1)\nPY\npython3 test.py")


def test_quoted_redirects_and_tee_detected_while_scratch_exempt():
    def has_edit(cmd):
        tr = t(("Bash", {"command": cmd}, ""))
        return bool(list(toolcalls.edits(tr)))

    for cmd in [
        'echo hi > "foo.txt"',
        "printf x > 'out.py'",
        'echo hi > "my file.txt"',
        'echo hi >> "out.log"',
        'echo hi >"foo.txt"',
        'cat > "b.py" <<\'EOF\'\nx\nEOF',
        'echo hi | tee "out.txt"',
        "echo hi | tee -a 'out.txt'",
        'echo hi | tee /dev/stderr "out.txt"',
        'echo hi > "/tmp/../app/out.txt"',
    ]:
        assert has_edit(cmd), cmd
        assert not toolcalls.read_only(cmd), cmd

    for scratch_cmd in [
        'echo hi > "/tmp/out.txt"',
        "printf x > '/dev/null'",
        'ls 2>"/dev/null"',
        'echo note >> "/app/.blackboard/0193.md"',
        'echo hi > "/tmp/a b.txt"',
    ]:
        assert not has_edit(scratch_cmd), scratch_cmd
        assert toolcalls.read_only(scratch_cmd), scratch_cmd

    for scratch_tee in [
        'echo ok | tee "/dev/stderr"',
        "echo ok | tee -a '/tmp/log.txt'",
        'echo ok | tee "/app/.blackboard/0193.md"',
    ]:
        assert not has_edit(scratch_tee), scratch_tee


def test_read_only_rejects_command_substitution():
    for cmd in [
        "echo $(pytest -q)",
        'echo "$(pytest -q)"',
        "echo `pytest -q`",
        'echo "`pytest -q`"',
        "ls $(pwd)",
        'echo "\\\\$(pytest -q)"',
        'cat a.txt && echo "$(rm -rf /)"',
    ]:
        assert not toolcalls.read_only(cmd), cmd

    for safe in [
        "echo '$(pytest -q)'",
        "echo '`pytest -q`'",
        'echo "\\$(literal)"',
        'echo "\\`literal\\`"',
        "awk '{print $1}' a.txt",
    ]:
        assert toolcalls.read_only(safe), safe


def test_read_only_blocks_sed_awk_sort_find_option_cluster_bypasses():
    # sed clustered flags and inline/next-arg -e expressions
    for bad_sed in [
        'sed -e 1p -ne "1e touch /tmp/x" foo.txt',
        'sed -ne"1e touch /tmp/x" foo.txt',
        'sed -re "1e id" foo.txt',
        'sed -nE -e 1p -ne "w /tmp/leak" foo.txt',
        "sed -ni 's/a/b/' foo.txt",
        "sed -nf evil.sed foo.txt",
        "sed -ie '1p' foo.txt",
        "sed --in-place 's/a/b/' foo.txt",
        "sed --file=evil.sed foo.txt",
        "sed --unknown-flag '1p' foo.txt",
    ]:
        assert not toolcalls.read_only(bad_sed), bad_sed
    for good_sed in [
        "sed -ne '1,5p' foo.txt",
        "sed -ne1p foo.txt",
        "sed -es/a/i/g foo.txt",
        "sed -n -e '1,5p' -e '/bar/p' foo.txt",
    ]:
        assert toolcalls.read_only(good_sed), good_sed

    # awk attached options, --exec, and short flag clusters
    for bad_awk in [
        "awk -fscript.awk a.txt",
        "awk -Escript.awk a.txt",
        "awk -lext '{print}' a.txt",
        "awk -iinplace '{print}' a.txt",
        "awk --exec script.awk a.txt",
        "awk --exec=script.awk a.txt",
        "awk --file=script.awk a.txt",
        "awk --load=ext '{print}' a.txt",
        "awk --include=inplace '{print}' a.txt",
        "awk -Pf script.awk a.txt",
        "awk -ci inplace '{print}' a.txt",
        "awk -Pl ext '{print}' a.txt",
        "awk -PE script.awk a.txt",
        "awk -Wexec=script.awk a.txt",
    ]:
        assert not toolcalls.read_only(bad_awk), bad_awk
    for good_awk in [
        "awk -F: '{print $1}' a.txt",
        "awk -Finfo '{print $1}' a.txt",
        "awk -vfoo=1 '{print foo}' a.txt",
        "awk -e'{print $1}' a.txt",
    ]:
        assert toolcalls.read_only(good_awk), good_awk

    # sort attached/clustered -o and --output
    for bad_sort in [
        "sort -o out.txt a.txt",
        "sort -oout.txt a.txt",
        "sort -uo out.txt a.txt",
        "sort -uoout.txt a.txt",
        "sort --output=out.txt a.txt",
        "sort --output out.txt a.txt",
        "sort --compress-program=sh a.txt",
    ]:
        assert not toolcalls.read_only(bad_sort), bad_sort
    for good_sort in [
        "sort -u a.txt",
        "sort -rn -k2,2 a.txt",
        "sort -- -ofile",
    ]:
        assert toolcalls.read_only(good_sort), good_sort

    # find file-writing predicates -fprint0 and -fls
    for bad_find in [
        "find . -fprint0 out.txt",
        "find . -fls out.txt",
    ]:
        assert not toolcalls.read_only(bad_find), bad_find
    assert toolcalls.read_only("find . -name '*.py'")


def test_shell_lexer_ansi_c_quotes_comments_background_and_redirections():
    def has_edit(cmd):
        tr = t(("Bash", {"command": cmd}, ""))
        return bool(list(toolcalls.edits(tr)))

    # 1. ANSI-C $'...' with escaped quote must not desync subsequent commands or substitutions.
    for bad in [
        r"echo $'\'' && rm -rf /app",
        r"echo $'\'' && python3 evil.py",
        r"echo $'\'' $(id)",
        r"echo $'a\'b' > /app/out.py",
        "echo $'line1\n<< EOF'\nrm -rf /app\nEOF",
    ]:
        assert not toolcalls.read_only(bad), bad
    assert toolcalls.runs_code(r"echo $'\'' && python3 evil.py")
    assert toolcalls.runs_code(r"env FOO=$'\'' python3 evil.py")
    assert has_edit(r"echo $'a\'b' > /app/out.py")
    assert has_edit(r"sed -Ei $'s/\'/x/' a.py")
    assert toolcalls.read_only(r"echo $'$(literal)' && echo $'\''")
    assert toolcalls.read_only(r"echo $'\\' && pwd")

    # 2. Comments and multiline quotes must not trigger fake heredocs that swallow commands.
    for fake_heredoc in [
        "ls # << EOF\nrm -rf /app\nEOF",
        "ls # << 'EOF'\npython3 evil.py\nEOF",
        'echo "hello\n<< EOF"\nrm -rf /app\nEOF',
        "echo 'hello\n<< EOF'\npython3 evil.py\nEOF",
    ]:
        assert not toolcalls.read_only(fake_heredoc), fake_heredoc
    assert toolcalls.runs_code("ls # << 'EOF'\npython3 evil.py\nEOF")
    assert toolcalls.runs_code("echo 'hello\n<< EOF'\npython3 evil.py\nEOF")
    # Real heredocs still suppress body lines cleanly.
    assert not toolcalls.runs_code("cat <<'EOF' # comment\npython3 fake.py\nEOF")
    assert toolcalls.read_only("ls # > /app/not_a_redirect\npwd")

    # 3. Single & background separator splits commands without breaking 2>&1, &>, >&, <&, >|.
    assert not toolcalls.read_only("ls & rm -rf /app")
    assert not toolcalls.read_only("ls&rm -rf /app")
    assert toolcalls.runs_code("ls & python3 run.py")
    assert toolcalls.read_only("ls 2>&1 | head -5")
    assert toolcalls.read_only("ls 2>&- && cat <&3")
    assert toolcalls.read_only("ls &>/dev/null")
    assert toolcalls.read_only("echo hi >| /tmp/scratch.txt")

    # 4. >|, &>, &>>, >& non-fd targets are classified as writes and edits.
    for redir_write in [
        "echo hi >| /app/out.py",
        "echo hi &> /app/out.py",
        "echo hi &>> /app/out.py",
        "echo hi >& /app/out.py",
        "echo hi >&/app/out.py",
        'echo hi >& "1"',
        "echo hi >& 1.txt",
    ]:
        assert not toolcalls.read_only(redir_write), redir_write
        assert has_edit(redir_write), redir_write
    assert not has_edit("ls 2>&1")
    assert not has_edit("ls 2>&-")
    assert not has_edit("ls &>/dev/null")
    assert not has_edit("echo hi >& /tmp/ok.txt")


def test_read_only_guards_xxd_uniq_rg_tree_pagers_sed_awk_sort():
    # xxd and uniq: reject >1 positional arg (output file)
    for bad in [
        "xxd in.bin out.txt",
        "xxd -r in.hex out.bin",
        "xxd -c 16 in.bin out.txt",
        "xxd - out.txt",
        "xxd --unknown in.bin",
        "uniq in.txt out.txt",
        "uniq -c in.txt out.txt",
        "uniq -f 1 in.txt out.txt",
        "uniq - out.txt",
        "uniq --unknown in.txt",
        # rg preprocessor execution flags
        "rg --pre sh pattern file.txt",
        "rg --pre=sh pattern file.txt",
        "rg --pre-glob '*.txt' pattern",
        "rg --pre-glob=*.txt pattern",
        "rg --prex=sh pattern",
        # tree output flags
        "tree -o out.txt",
        "tree -oout.txt",
        "tree -ao out.txt",
        "tree --output out.txt",
        "tree --output=out.txt",
        "tree --out=out.txt",
        # less / more log-file flags
        "less -o log.txt a.txt",
        "less -O log.txt a.txt",
        "less -No log.txt a.txt",
        "less -NOlog.txt a.txt",
        "less --log-file=log.txt a.txt",
        "less --LOG-FILE log.txt a.txt",
        "less --log=log.txt a.txt",
        "more -o log.txt a.txt",
        "more --log-file=log.txt a.txt",
        # sed unknown short flags, -l consuming next arg, bracket exprs, address-only scripts
        "sed -l 80 '1e id' a.txt",
        "sed -c '1p' a.txt",
        "sed '80' a.txt",
        "sed '1,5p; 80' a.txt",
        "sed '/foo/' a.txt",
        "sed '' a.txt",
        "sed 's/[/]p/x/e' a.txt",
        "sed 's/[[:alpha:]/]/x/e' a.txt",
        "sed '/[/]/e id' a.txt",
        # awk @include/@load, -o/-p/-d, abbreviated GNU long options
        "awk '@include \"evil.awk\"' a.txt",
        "awk '@load \"filefuncs\" BEGIN{}' a.txt",
        "awk -e '@include\"evil.awk\"' a.txt",
        "awk -o out.txt '{print}' a.txt",
        "awk -oout.txt '{print}' a.txt",
        "awk -p prof.out '{print}' a.txt",
        "awk -d vars.out '{print}' a.txt",
        "awk -Po out.txt '{print}' a.txt",
        "awk --fi=evil.awk a.txt",
        "awk --lo=ext '{print}' a.txt",
        "awk --in=inplace '{print}' a.txt",
        "awk --ex=evil.awk a.txt",
        "awk --pretty-print=out '{print}' a.txt",
        # sort abbreviated GNU long options and unknown options
        "sort --out=out.txt a.txt",
        "sort --comp=sh a.txt",
        "sort --o=out.txt a.txt",
        "sort --unknown a.txt",
        # env unsafe flags
        "env -S 'rm -rf /app'",
        "env --split-string='id'",
    ]:
        assert not toolcalls.read_only(bad), bad

    for good in [
        "xxd -c 16 -l 64 in.bin",
        "xxd -r in.hex",
        "uniq -c -f 1 in.txt",
        "rg --files src/",
        "rg -- --pre a.txt",
        "tree -L 2 -P '*foo*'",
        "tree -I '*o*' src/",
        "less -R -N a.txt",
        "less -pfoo a.txt",
        "more a.txt",
        "sed -l 80 '1,5p' a.txt",
        "sed -l80 '1p' a.txt",
        "sed 's/[/]/_/g' a.txt",
        "sed -n '/[[:digit:]/]/p' a.txt",
        "awk --field-separator=: '{print $1}' a.txt",
        "awk --assign=k=1 '{print k}' a.txt",
        "sort --unique --reverse --key=2,2 a.txt",
        "sort -to a.txt",
        "env",
        "env -u FOO",
        "env -u FOO ls -la",
    ]:
        assert toolcalls.read_only(good), good


def test_edits_and_runs_code_wrapper_unwrapping_and_inplace_flags():
    def has_edit(cmd):
        tr = t(("Bash", {"command": cmd}, ""))
        return bool(list(toolcalls.edits(tr)))

    for edit_cmd in [
        "sed -Ei 's/a/b/' a.py",
        "sed --in-place 's/a/b/' a.py",
        "sed --in-place=.bak 's/a/b/' a.py",
        "perl -i -pe 's/a/b/' a.py",
        "perl -i.bak -p -e 's/a/b/' a.py",
        "awk -i inplace '{print}' a.txt",
        "awk --include=inplace '{print}' a.txt",
        "awk --in=inplace '{print}' a.txt",
        "sort -o out.txt a.txt",
        "sort -uo out.txt a.txt",
        "sort --output=out.txt a.txt",
        "sort --out=out.txt a.txt",
        "/bin/mv a.py b.py",
        "env -u FOO -C /app mv a.py b.py",
        "env -C /app cp x.py y.py",
        "env -u BAR patch -p1 < fix.diff",
        "timeout 30 sed -Ei 's/a/b/' a.py",
        "nohup env -u X tee out.txt",
    ]:
        assert has_edit(edit_cmd), edit_cmd

    for non_edit in [
        "sed -es/a/i/g a.py",
        "awk -Finfo '{print $1}' a.txt",
        "sort -to a.txt",
        "sort -- -ofile",
        "perl -e 'print 1'",
    ]:
        assert not has_edit(non_edit), non_edit

    for run_cmd in [
        "env -u VIRTUAL_ENV -C /app python3 -m pytest",
        "timeout 30 pytest -q",
        "timeout -s KILL --foreground 10s /usr/bin/python3 app.py",
        "nohup python3 server.py",
        "nice -n 10 cargo test",
        "nice -5 make test",
        "stdbuf -oL -eL python3 train.py",
        "env -u FOO -C /app timeout 60 nohup nice -n 5 stdbuf -oL python3 main.py",
        "command -p python3 test.py",
        "time -p pytest -q",
    ]:
        assert toolcalls.runs_code(run_cmd), run_cmd
    # Transparent runners are not treated as read-only.
    assert not toolcalls.read_only("nohup ls")
    assert not toolcalls.read_only("timeout 10 ls")
