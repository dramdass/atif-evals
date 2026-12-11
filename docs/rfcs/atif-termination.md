# **RFC: Termination State in ATIF (v1.9)**

| Field              | Value            |
| :----------------- | :--------------- |
| **Status**         | Draft            |
| **Author**         | Dennis Ramdass   |
| **Date**           | December 2026    |
| **Target version** | ATIF v1.9        |

---

## **I. Introduction**

An ATIF trajectory records every step of a run but not how the run ended. A
reader can't tell from the trajectory alone whether the agent declared the
task done, said it couldn't finish, or hit a time limit or a crash. Harbor
knows some of this from the trial, and each harness knows the rest. ATIF has
nowhere to put it.

It matters whenever you compare what an agent said with what happened. On
the [Terminal-Bench 2.0 leaderboard
data](https://huggingface.co/datasets/harborframework/terminal-bench-2-leaderboard),
answering "when the agent said it was done, was it right?" took different
rules per harness:

- Terminus-2 has an explicit completion tool, `mark_task_complete`.
- Claude Code, Gemini CLI and others end when the agent stops calling tools,
  so "said done" can only be inferred from the run ending without an
  exception, which `result.json` holds and the trajectory doesn't.
- No harness on the leaderboard offers an exit for "I couldn't finish", so a
  failing agent either declares completion or runs out of time.

With the end state in the trajectory, such questions become one query over
any ATIF data.

The goal is a harness-neutral end state that keeps an agent's stated claim
apart from a harness's inference. Whether the task passed stays with the
verifier.

## **II. Schema**

### **Root-Level Metadata (addition)**

| Field       | Type   | Status   | Description                                                   |
| :---------- | :----- | :------- | :------------------------------------------------------------ |
| termination | Object | Optional | How the run ended. See _TerminationSchema_ below.             |

### **TerminationSchema**

| Field   | Type    | Status   | Description |
| :------ | :------ | :------- | :---------- |
| reason  | String  | Required | One of `completed`, `incomplete`, `limit`, `error`, `interrupted`. |
| source  | String  | Required | `explicit`: the agent stated its end state through a dedicated tool or structured output. `inferred`: the agent ended a turn without tool calls and stated nothing structured. `runtime`: something other than the agent ended the run. |
| step_id | Integer | Optional | The agent's last step. For `explicit`, the step whose call settled the end state, such as the confirming completion call. |
| limit   | String  | Optional | Present only when `reason` is `limit`: `time`, `turns`, `tokens` or `cost`. |
| detail  | String  | Optional | Free text, such as an exception type or the agent's stated reason. |
| extra   | Object  | Optional | Custom metadata not covered by the schema. |

| Reason        | Valid sources          | Meaning |
| :------------ | :--------------------- | :------ |
| `completed`   | `explicit`, `inferred` | The agent ended the run. With `explicit`, it declared the task done. With `inferred`, it only stopped, which is weaker evidence of a claim. |
| `incomplete`  | `explicit`             | The agent ended the run saying it could not finish. |
| `limit`       | `runtime`              | The harness or Harbor stopped the run at a time, turn, token or cost limit. |
| `error`       | `runtime`              | The run ended on an error in the agent, the harness or the environment. |
| `interrupted` | `runtime`              | A user or an external system cancelled the run. |

`reason` records how the run ended, not whether the task passed. A harness
that ends on its own turn limit MUST record `limit` with `limit: turns`, not
`completed`. When a trajectory continues through `continued_trajectory_ref`,
only the last segment sets `termination`. Each embedded subagent
trajectory MAY set its own.

## **III. Examples**

```json
"termination": {"reason": "completed", "source": "explicit", "step_id": 41}
"termination": {"reason": "completed", "source": "inferred", "step_id": 88}
"termination": {"reason": "incomplete", "source": "explicit", "step_id": 30, "detail": "Can't reach the package index."}
"termination": {"reason": "limit", "source": "runtime", "limit": "time", "detail": "AgentTimeoutError"}
"termination": {"reason": "error", "source": "runtime", "detail": "RuntimeError"}
```

The first is a Terminus-2 run that confirmed `mark_task_complete`, the second
a Claude Code run that ended a turn without tool calls.

## **IV. Changes to Harbor**

- Add `TerminationSchema` to `harbor.models.trajectories`, an optional
  `termination` field to `Trajectory`, and `ATIF-v1.9` to the
  `schema_version` values. `Trajectory` forbids unknown fields, so a v1.8
  reader rejects a file that sets `termination`. Producers SHOULD set it only
  when writing `ATIF-v1.9`.
- Agents set `completed` or `incomplete` when they write the trajectory:
  `explicit` from a completion tool, `inferred` when the agent ended a turn
  without tool calls. They set `limit: turns` for their own turn limits.
- After the agent phase, the trial sets `limit`, `error` or `interrupted`
  from the agent phase's exception, overwriting the agent's value, and
  rewrites the trajectory's last segment. `AgentTimeoutError` maps to
  `limit: time`, cancellation to `interrupted`, any other agent exception to
  `error`. Verifier exceptions don't change `termination`. Multi-step trials
  apply this per step.

## **V. Risks**

Harnesses without a completion tool can only produce `completed` with
`inferred`, so consumers MUST NOT read that pair as a claim of success. `detail`
is free text that can leak paths into published datasets, so producers
SHOULD keep it to exception types or the agent's own words.

## **VI. Alternatives Considered**

**Leave it in `result.json`.** Harbor's trial result already holds the
exception, and a reader can join it to the trajectory. That works inside a
job directory, but trajectories also travel alone, in datasets and training
pipelines. Only the harness knows whether the last turn was an explicit
completion.

**Record the verifier's outcome too.** Several verifiers can grade one
trajectory, so the outcome belongs to the trial.

**Mark the final step instead of the root.** A per-step flag can't express
`limit`, `error` or `interrupted`, which happen outside any agent step.

**Use `extra`.** Every harness would pick its own key, which is the problem
this RFC solves.
