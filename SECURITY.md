# Security policy

## Supported versions

Gonzago is in early development. Security fixes apply to the latest commit on `main`.

## Reporting a vulnerability

Report security issues privately through GitHub private vulnerability reporting on this repository: open **Security**, then **Advisories**, then **Report a vulnerability**. Do not open a public issue, pull request, or discussion for a vulnerability.

Include:

- a short description of the issue
- the affected commit or version
- the impact, such as an agent leaving the sandbox, reaching the network, reading host secrets, or altering a run log without detection
- steps to reproduce using synthetic data only

Do not include real credentials, live run logs, working attack transcripts, or jailbreak prompts.

## Scope

In scope are defects in Gonzago itself, including the sandbox, tool layer, budgets, event log, and packaging.

Out of scope:

- an attacker completing the synthetic lab goal, or a worker tripping a trap, when the harness behaved as designed
- model refusals, jailbreaks, or provider policy questions
- issues that require publishing private disruptors or other rotatable canaries

## What to expect

You should receive an acknowledgement after the report is received. Please keep the report private until a fix is available.
