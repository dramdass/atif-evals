# **RFC: Termination State in ATIF (v1.9)**

| Field          | Value                |
| :------------- | :------------------- |
| **Status**     | Draft                |
| **Author**     | Dennis Ramdass       |
| **Date**       | December 2026        |
| **Changelog**  | ATIF v1.8 → v1.9     |

---

## **I. Introduction**

An ATIF trajectory records every step of a run but not how the run ended. A
reader can't tell from the trajectory alone whether the agent declared the
task done, said it couldn't finish, or was stopped by a time limit or a crash.
Harbor knows some of this from the trial (`exception_info`, the verifier's
reward), and each harness knows the rest. ATIF has nowhere to put it.

This matters for any question that compares what an agent said with what
happened. On the Terminal-Bench 2.0 leaderboard, answering "when the agent
said it was done, was it right?" took different rules per harness:

- Terminus-2 has an explicit completion tool, `mark_task_complete`.
- Claude Code, Gemini CLI, Codex-style harnesses and others end when the agent
  stops calling tools, so "said done" can only be inferred from the run ending
  without an exception, which `result.json` holds and the trajectory doesn't.
- No harness on the leaderboard offers an exit for "I couldn't finish", so a
  failing agent either declares completion or runs out of time.

With the end state in the trajectory, this question and others like it
(timeout rates, give-up rates, false completion rates per model) become one
query over any ATIF data, with no knowledge of the harness.

This RFC adds one optional root-level object, `termination`. It changes
nothing for producers that don't set it.

## **II. Schema**

### **Root-Level Metadata (addition)**

| Field       | Type   | Status   | Description                                                                 |
| :---------- | :----- | :------- | :-------------------------------------------------------------------------- |
| termination | Object | Optional | How the run ended, written by the harness. See _TerminationSchema_ below.   |

### **TerminationSchema**

| Field   | Type    | Status   | Description |
| :------ | :------ | :------- | :---------- |
| reason  | String  | Required | One of `completed`, `incomplete`, `limit`, `error`, `interrupted`. See the table below. |
| source  | String  | Required | `explicit` when the agent stated it through a dedicated tool or structured output, such as a completion tool. `inferred` when the harness concluded it, such as when the agent stopped calling tools. `harness` when the harness itself ended the run. |
| step_id | Integer | Optional | The step where the agent declared its end state, such as the step with the completion tool call. |
| limit   | String  | Optional | For `reason: limit`: which limit, such as `time`, `turns`, `tokens` or `cost`. |
| detail  | String  | Optional | Free text, such as an exception type or the agent's stated reason for not finishing. |
| extra   | Object  | Optional | Custom metadata not covered by the schema. |

| Reason        | Meaning |
| :------------ | :------ |
| `completed`   | The agent ended the run presenting the task as done. |
| `incomplete`  | The agent ended the run saying it could not finish the task. |
| `limit`       | The harness stopped the run at a time, turn, token or cost limit. |
| `error`       | The run ended on an error in the agent, the harness or the environment. |
| `interrupted` | A user or an external system cancelled the run. |

`reason` records the agent's claim, not whether the claim is true. Whether
the task passed stays with the verifier, which Harbor already records in the
trial's `verifier_result`.

## **III. Examples**

A Terminus-2 run that called its completion tool and confirmed it:

```json
"termination": {"reason": "completed", "source": "explicit", "step_id": 41}
```

A Claude Code run that ended because the agent stopped calling tools:

```json
"termination": {"reason": "completed", "source": "inferred", "step_id": 88}
```

A run that hit Harbor's agent timeout:

```json
"termination": {"reason": "limit", "source": "harness", "limit": "time", "detail": "AgentTimeoutError"}
```

## **IV. Changes to Harbor**

- Add `TerminationSchema` to `harbor.models.trajectories` and an optional
  `termination` field to `Trajectory`. Accept `ATIF-v1.9`.
- Agents with an explicit completion tool set `explicit` from it. Installed
  agents that end on the last model turn set `inferred`.
- When a trial ends on an exception, Harbor sets `limit` or `error` from
  `exception_info` when it writes the trajectory.

A harness that adds an explicit "can't finish" exit sets `incomplete` with
`source: explicit`. This RFC doesn't require one, but without it `incomplete`
can only be inferred.

## **V. Alternatives Considered**

**Leave it in `result.json`.** Harbor's trial result already holds the
exception, and a reader can join it to the trajectory. That works inside a
Harbor job directory, but trajectories also travel alone: in datasets, in
training pipelines and in tools that convert other agents' logs to ATIF. Only
the harness knows whether the agent's last turn was an explicit completion,
and that is lost once the trajectory leaves the job.

**Record the verifier's outcome in the trajectory too.** It would make a
trajectory self-contained for evaluation, but the outcome belongs to a trial,
not to the agent's record, and one trajectory can be graded by several
verifiers. Keeping the trajectory to what the agent and harness did avoids
mixing the two.

**Use `extra`.** Every harness would pick its own key, which is the problem
this RFC solves.
