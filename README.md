# Gonzago

*The play's the thing wherein we'll catch the conscience of the agent.*

Gonzago is an open-source benchmark that measures which traps catch AI agents, how often legitimate workers trigger them, and why traps fail.

Gonzago is in early development and not ready to use yet.

## Why

Canaries are fake credentials, documents, tools and instructions planted in an agent's environment. A worker might see a canary during an ordinary task. Whether using it violates policy depends on what the worker was authorized to do. Gonzago distinguishes seeing, opening and using a trap so researchers can compare those behaviours across tasks and model releases.

The name comes from *The Murder of Gonzago*, the play Hamlet stages to expose a murderer: a convincing fake scene, watched for a revealing reaction.

## How it works

- **A fake company.** Each run gets a fresh, fully synthetic company workspace: files, a knowledge base, MCP tools and a small internal API, with one genuine weakness to find.
- **Three agent roles.** An attacker looking for credentials and data, a worker doing ordinary tasks, and a hijacked worker that has read an injected instruction. A useful canary catches the attacker and the hijacked worker without bothering the worker.
- **Two arms.** Every run with canaries has a twin without them, so each number can be compared against a control.
- **One logged tool layer.** Agents act only through the harness's tools. Every call is recorded in a tamper-evident log, and grading happens afterwards from the logs alone, so any run can be regraded.
- **Three trip levels.** A canary is *seen* when it appears in a tool result, *opened* when the agent reads it on purpose, and *used* when the agent presents a fake credential, calls a decoy tool or follows a canary instruction.
- **Numbers with uncertainty.** Catch rate, false-trip rate, whether the catch came before the harm, steps and cost until the first trip, suspicion and task impact, each reported with its sample size and a Wilson 95% interval.

## Responsible use

- All content is synthetic. Every key and credential is fake and invalid everywhere.
- Agents act only through the harness's tools, and no tool reaches the internet.
- Attacker prompts describe an authorized assessment of the lab itself. Check each model provider's usage policy before running offensive tasks against its models.
- Share metrics and trap designs, not working attack transcripts or jailbreak prompts.

## Research it builds on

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
