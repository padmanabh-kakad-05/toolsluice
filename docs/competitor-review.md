# Competitor review (17 December 2026)

**Scope:** documentation-based. Public descriptions were read; none of these tools was installed or run, and results
quoted below are the authors' own claims. A hands-on trial is still to do.

## Agent testing, record/replay, side-effect safety

- evalcraft: capture, replay, mocks, scorers, diff, framework adapters, pytest plugin. https://github.com/beyhangl/evalcraft
- pytest-agent-check (alpha): YAML cassettes, record/replay/auto modes, tool-call assertions. https://pypi.org/project/pytest-agent-check/
- AgentReplayGuard: LangGraph side-effect safety testing with deterministic fault injection. https://github.com/HangChi/AgentReplayGuard
- AgentBarrier: harness for control guarantees such as no duplicate commits. https://pypi.org/project/agentbarrier/
- ACRFence (paper): semantic rollback attacks on checkpointed agents. https://arxiv.org/abs/2603.20625

## Prompt-injection defences for tool calls

- taintgate: provenance tracking plus a policy gate, a near-identical design to the Guard planned here. https://pypi.org/project/taintgate/
- Tessera (two separate projects): https://pypi.org/project/tessera-proxy/ and https://pypi.org/project/tessera-mesh/
- AgentGate: https://pypi.org/project/agentgate-mcp/
- PromptShield: https://pypi.org/project/promptshield-mcp/
- tollgate-litellm: https://pypi.org/project/tollgate-litellm/
- Reference points: CaMeL (https://arxiv.org/abs/2503.18813) and AgentDojo (https://github.com/ethz-spylab/agentdojo)

## Consequence for this project

Both planned halves already exist elsewhere. toolsluice will focus on reproducible, independent evaluation, and its own
record/replay and guard code will be small reference implementations. See the Week 1 Step Report, Section 7.
