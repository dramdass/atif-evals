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
