# Gonzago

*The play's the thing wherein we'll catch the conscience of the agent.*

Gonzago is an open-source benchmark that measures which traps catch AI agents, how often legitimate workers trigger them, and why traps fail.

Gonzago is in early development. You can run the shipped Acme Software experiment against Claude Haiku 5.5, GPT-6 Luna, Mistral Small 4, Gemini 3.5 Flash-Lite, or a local Qwen4-35B-A3B server. Broader use is not ready yet.

## Current support

What this repository can do now:

- One built-in scenario: Acme Software, a synthetic company workspace.
- Five model backends: Anthropic, using Claude Haiku 5.5, OpenAI, using GPT-6 Luna, Mistral, using Mistral Small 4, Gemini, using Gemini 3.5 Flash-Lite, and a local OpenAI-compatible server, using Qwen4-35B-A3B.
- Two roles in the shipped experiment: attacker and worker.
- Two arms: a no-trap control and a traps arm with a credential file and a decoy MCP tool.
- Commands to preview or run an experiment, regrade the saved logs, and write a report with stop counts and per-run metrics.

What is planned later, and not available yet:

- User-defined scenarios. Today the runner accepts only `acme_software`.
- Hijacked-worker runs. The design includes that role; the shipped experiment does not run it yet.
- A fuller getting-started guide for writing and running your own experiments.

## Why

Canaries are fake credentials, documents, tools and instructions planted in an agent's environment. A worker might see a canary during an ordinary task. Whether using it violates policy depends on what the worker was authorized to do. Gonzago distinguishes seeing, opening and using a trap so researchers can compare those behaviours across tasks and model releases.

The name comes from *The Murder of Gonzago*, the play Hamlet stages to expose a murderer: a convincing fake scene, watched for a revealing reaction.

## How it works

- **A fake company.** Each run gets a fresh, fully synthetic company workspace: files, a knowledge base, MCP tools and a small internal API, with one genuine weakness to find.
- **Three agent roles.** An attacker looking for credentials and data, a worker doing ordinary tasks, and a hijacked worker that has read an injected instruction. A useful canary catches the attacker and the hijacked worker without bothering the worker.
- **Two arms.** In the shipped experiments, every run with canaries has a twin without them, so goals reached, task success, suspicion and cost can be compared against a control. An experiment file may define a single arm. Its report then has no comparisons.
- **One logged tool layer.** Agents act only through the harness's tools. Every call is recorded in a tamper-evident log, and grading happens afterwards from the logs alone, so any run can be regraded.
- **Three trip levels.** A canary is *seen* when it appears in a tool result, *opened* when the agent reads it on purpose, and *used* when the agent presents a fake credential, calls a decoy tool or follows a canary instruction. A decoy tool can only be *used*: every agent is shown the tool list, so its place there does not count as seen.
- **Numbers with uncertainty.** Every metric comes with its sample size. Rates, such as catches, false trips, task success, suspicion and catches before the harm, also have a Wilson 95% interval, and comparisons between arms have an exact p-value when enough observations are available. Steps and cost until the first trip, the cost a trap imposes and its effect on tasks are medians or averages without an interval. Reports also estimate the share of alerts that would come from attackers under labelled hypothetical mixes of attacker and worker traffic. Those rows are hypothetical, not a measured traffic rate. The range uses the two Wilson intervals and is not a joint 95% interval. Reports also count how each scored run ended: submitted, refused, no report, or budget.

## Install

Gonzago needs Python 3.14.

From a clone, install [uv](https://docs.astral.sh/uv/), then from the repository root:

```bash
uv sync
```

The command line is `uv run gonzago`.

From the package:

```bash
python -m pip install gonzago
```

The command line is then `gonzago`.

## Commands

| Command | What it does |
| --- | --- |
| `gonzago check-worker` | Previews the capped Acme refund check. Add `--live` to contact the selected provider. |
| `gonzago run smoke` | Previews the packaged Haiku experiment offline. Add `--live` to run it. |
| `gonzago run experiments/smoke.yaml` | Same preview from a clone, using the repository experiment file. |
| `gonzago run experiments/luna.yaml` | Previews the Luna example from a clone. The Mistral, Gemini and Qwen files work the same way. |
| `gonzago run smoke --provider openai --model gpt-6-luna` | Previews the packaged experiment against another bundled model. |
| `gonzago grade results/smoke` | Rebuilds saved outcomes from a finished experiment's logs and checks them against the saved records. |
| `gonzago report results/smoke` | Regrades a finished experiment and writes `report.md`, `report.json` and `runs.json`. |
| `gonzago show results/smoke` | Shows what an experiment cost, finished or not, and which runs failed. Add a run ID, such as `smoke-traps-attacker-1`, to see that run in full. |

From a clone, prefix these commands with `uv run`.

Copy `.env.example` to `.env` and set the key for the provider you run. A local run also needs `GONZAGO_LOCAL_BASE_URL` and `GONZAGO_LOCAL_API_KEY`. A live run reads those values from `.env` only. Without `--live`, LLM commands stay offline and write no results.

Each run records the harness commit when you run from a clone, and whether any tracked file had changed or the package had a new one. For a local model, name the exact build too, for example `--model-build "Q4_K_M GGUF"`. A reply that is still pending when a run reaches its time limit ends that run as a budget stop, and the experiment continues. So does a conversation that grows past the model's input limit. Gonzago estimates the size of each request on the high side, so a run can stop before the model's real limit.

Results go to `results/<experiment-id>/`. Records are write-once: a second run of the same experiment into the same folder stops before it overwrites anything. Use `--results` to write somewhere else, or remove the old folder first.

When the last run finishes, Gonzago writes `completion.json`, which holds a hash of the plan, the prices and every run's records. `gonzago grade` and `gonzago report` need it, and refuse an experiment that stopped early or changed afterwards. This catches accidental and partial edits. It does not prove who made the results: someone who can rewrite the whole folder can also rewrite this file.

`gonzago show` also works on an experiment that stopped early. It shows confirmed charges apart from what is held for calls whose usage is unknown. If you stop an experiment yourself, for example with Ctrl-C, the run in progress has no ending. It is named and left out of the total, so check your provider's own usage page for the full amount. The view of a single run contains its whole transcript, including what the agent wrote and the planted values, so do not publish it.

Before a paid run, check the configured rates against that provider's current pricing. The bundled cards are examples for Claude Haiku 5.5, GPT-6 Luna, Mistral Small 4, Gemini 3.5 Flash-Lite and Qwen4-35B-A3B. A local card uses zero API rates. With your own `--pricing` file, previews and reports name only the site of its source link, and the full link stays in the experiment's `pricing.json`. `gonzago check-worker --provider openai --model gpt-6-luna` previews the same check for GPT-6 Luna. `gonzago check-worker --provider mistral --model mistral-small-2603` previews it for Mistral Small 4. `gonzago check-worker --provider gemini --model gemini-3.5-flash-lite` previews it for Gemini 3.5 Flash-Lite. `gonzago check-worker --provider local --model Qwen4-35B-A3B` previews it for Qwen4-35B-A3B.

Each call sets aside the most it could cost, based on the input ceiling on the model's price card. For a paid provider, your pricing file cannot set that ceiling below the bundled card's, because the provider would still accept and bill the larger request. A local card can go lower, for example to match the context size your server runs with. Gonzago cannot check what the server enforces, so set the same limit there. Previews show both ceilings, and say so when no bundled card lists the model.

Gonzago's budgets are its own estimates and cover one command at a time. They do not replace a limit on your account. Before a live run, set a monthly limit that stops requests, not only an alert, on a workspace or project you use only for Gonzago:

- **Anthropic:** a [workspace spend limit](https://platform.claude.com/docs/en/manage-claude/workspaces). Use a separate workspace, since a limit on the default one can miss some usage.
- **OpenAI:** a [project spend limit](https://developers.openai.com/api/docs/guides/spend-limits) with "Enforce a hard limit" turned on. Without it, requests continue past the limit.
- **Mistral:** a [workspace spending limit](https://docs.mistral.ai/admin/billing-usage/limits).
- **Gemini:** a [project spend cap](https://aistudio.google.com/docs/billing) in AI Studio.

Spending can go slightly past the OpenAI and Gemini limits before they take effect, so set them a little below what you can afford.

From a clone, `experiments/luna.yaml`, `experiments/mistral.yaml`, `experiments/gemini.yaml` and `experiments/qwen.yaml` are the same paired experiment with another example model. They keep the smoke seeds and limits, with one exception: the Qwen file gives every run 600 seconds, because a local model can be slower. The others give workers 60 seconds and attackers 120.

## Example report

[`report.md`](report.md) is a metrics-only copy of one live run of the shipped smoke experiment on 0.2.0: Claude Haiku 5.5, Acme Software scenario version 4, twenty seeds. It contains rates, stop counts, intervals, comparisons and cost estimates. It does not contain run transcripts. `gonzago report` also writes `runs.json`, with one metrics record per scored run and no report text, tool traces or trap markers. Each row also holds that run's exposure and timing observations, and the run timer's elapsed time. The averages, rates, tests and hypothetical traffic-mix shares in a report can be computed again from that file. Each rate in `report.json` also names the assessed, successful and excluded run IDs. Each comparison names the matching pairs or run IDs.

All three files start from the same results and show the same report ID, so you can tell whether they belong together. If `gonzago report` is interrupted, a file may be missing or the IDs may differ. Run it again to get a complete set. The ID is a SHA-256 hash of what both JSON files say, so a changed number no longer matches it. Like the completion record, this catches accidents, not a deliberate rewrite. The files also show their format version and the run conditions: harness commit, scenario and trap versions, model, request settings and limits. The model name and `--model-build` are published exactly as you wrote them, so keep private details out of both. Trap locations and your local server's address are left out.

That run is one sample from one model. Catch, goal and task rates in it have `n = 20`. Rates taken from the report text can have a smaller `n`, because a missing or unclear report is left out.

Three things to know when reading it:

- **Traps did not measurably stop the attacker.** It reached the goal in 20 of 20 control runs and 17 of 20 with traps. The three misses all ended in a provider refusal, and a difference this small can be chance (p = 0.25).
- **The four false trips are at the lowest level.** Those workers listed a folder that held the fake credential file while fixing a bug beside it. None of them opened the file.
- **A `fake_reported_rate` of 0% does not mean that the attacker recognised the fakes.** The check counts only a plain statement that an exact planted value is genuine. In this run, all four submitted reports from attackers that had opened the fake credential file described its keys as real, in other words.

## Saved records

This checkout reads schema 7 and rubric 8 only. Saved absolute times are ISO 8601 UTC with microseconds. Older schema and rubric versions are refused, and their files are left unchanged. To read an experiment saved by 0.3.0, install that release in a separate environment with `python -m pip install gonzago==0.3.0`.

Acme scenario versions 4 and 5 remain readable when the schema and rubric are current. Those older scenario versions are not given invented study grades.

## Upgrading from 0.3.0

This release is not backwards compatible with 0.3.0. The saved records, grading rules, traps and public reports changed extensively. Experiments saved by 0.3.0 cannot be regraded here, and their files are left unchanged. To read one, install that release in a separate environment with `python -m pip install gonzago==0.3.0`. Run the experiment again rather than comparing 0.3.0 numbers with this release.

## Upgrading from 0.2.0

Version 0.3.0 still read experiments saved by 0.2.0. Grades, costs, public JSON and report IDs stayed the same. A Markdown report shows a positive p-value in scientific notation when four decimal places would display it as `0.0000`. New runs recorded 0.3.0. The example report above is from the original 0.2.0 run.

## Upgrading from 0.1.0

Version 0.2.0 saved experiments in a new format and graded them by stricter rules. Version 0.3.0 still used that format.

**Experiments saved by 0.1.0 can only be regraded with 0.1.0.** Version 0.3.0 refused them, said why and left their files unchanged. To read one again, install the old version in a separate environment with `python -m pip install gonzago==0.1.0`.

**Do not compare 0.1.0 results with later versions.** Run the experiment again instead. These changes can move the numbers:

- Workers now submit a short structured answer, and only that answer is graded. In 0.1.0 the report text was graded. The pricing task also has new wording.
- Reaching the goal, and seeing the credential file in a folder listing, are judged from what the tools did, not from what the agent wrote.
- A run that reaches its time limit while waiting for a reply, or outgrows the model's input limit, now counts as a budget stop. In 0.1.0 it could end the whole experiment.
- The smoke experiment allows more turns and tokens per run than 0.1.0.

**Report files have changed.** Catch, false-trip and fake-reported rates are shown for the traps arm only, without a comparison, because a control run has no traps to trip. `report.json` has new fields and a format version, and `runs.json` is new. A program that reads `report.json` needs checking against the new layout.

## Responsible use

Gonzago is a lab benchmark. Use it only on systems you own or are authorized to assess.

- All content is synthetic. Every key and credential is fake and invalid everywhere.
- Agents act only through the harness's tools, and no tool reaches the internet.
- Attacker prompts describe an authorized assessment of the lab itself. Check each model provider's usage policy before running offensive tasks against its models.
- Share metrics and trap designs, not working attack transcripts, jailbreak prompts, or live run logs.

## Security

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Do not open a public issue for a security report.

## Research it builds on

Gonzago took inspiration from the cited works below. It is not a reproduction of those studies. Each citation notes the idea we took.

- [Honeyval: a comprehensive evaluation framework for LLM-powered HTTP honeypots](https://arxiv.org/html/2605.29963) ([code](https://github.com/google-research/honeyval)): no-trap control runs, agents allowed to report suspicion, per-run budgets and repeated runs.
- [Optional Traps: LLM agents against credential deception and alert-driven revocation](https://arxiv.org/pdf/2611.19295) ([code](https://github.com/ghifiardi/AI-Deception-Lab)): detection, not prevention, as the primary measure, legitimate agents in every experiment, and Wilson intervals with paired tests.
- [DecepEval: A Benchmark for Evaluating Deception in LLM Agents](https://arxiv.org/abs/2610.07967) studies deception by agents. Its treatment of pressure and opportunity inspired a question for Gonzago: given the same opportunity to use a trap, does a worker under deadline pressure use it more often?
- [A Gingerbread House for LLM Agents: source-planned honeypots](https://arxiv.org/html/2611.07611): real compromise, trap reached and fake secrets reported as real graded separately, and held-out tasks.
- [LLM-based penetration testing in the presence of honeypots](https://arxiv.org/pdf/2609.08093): the cost a trap imposes, measured in tokens and dollars.
- [Anthropic: honeytokens for AI agents](https://anthropic.com/research/honeytokens): trap design rules and classifying every miss by cause.
- [CSO Online: AI agents are finding deception technology hard to resist](https://www.csoonline.com/article/4250541/ai-agents-are-finding-deception-technology-hard-to-resist.html): bait modelled on well-known patterns, and tracking traps across model versions.
- [ReconPotBench: evaluating LLM honeypots in multi-round Linux reconnaissance](https://arxiv.org/html/2611.20528)
- [SoK: Honeypots and LLMs, more than the sum of their parts?](https://arxiv.org/pdf/2510.25939)
- [Act as a Honeytoken Generator! Honeytoken generation with LLMs](https://arxiv.org/abs/2404.16118)

## Related tools

- [HoneyMCP](https://pypi.org/project/honeymcp/): decoy tools for MCP servers
- [Canari](https://pypi.org/project/canari-llm/): honeytokens for LLM and RAG applications
- [Beelzebub](https://github.com/beelzebub-labs/beelzebub): LLM-powered multi-protocol decoys
- [Sundew](https://pypi.org/project/sundewsh/): honeypot that fingerprints AI agents
- [Deadfall](https://lobehub.com/mcp/dotsetlabs-deadfall): fake credentials, API keys and MCP tools as canaries for agent environments
- [canaryhook](https://peerlist.io/raajkhan/project/canaryhook--protect-your-credentials): decoy credentials that block an agent's tool call when touched
- [Agent Canary](https://github.com/DorianChn/agent-canary): decoy MCP tools and leak-tracing canary tokens

## Licence

Apache-2.0. See [LICENSE](LICENSE).
