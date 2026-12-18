# toolsluice

Record, replay, fault-inject and guard LLM agent tool calls, with reproducible benchmarks.

**Status: early work in progress.** Week 1 built a small, fully tested agent skeleton. Nothing here is a finished
tool or a research claim yet.

## What exists today

- A scripted fake model (`ScriptedLLM`) so agents can be tested offline and deterministically
- A small agent loop with a step budget, a safe calculator tool and a notebook tool
- 47 tests, strict type checking, linting and CI on every pull request

## Where this is going

An independent, reproducible, free-tier evaluation of agent reliability testing and tool-call defences.
Similar open-source tools already exist; see [the competitor review](docs/competitor-review.md).
Any number reported here will link to a result file and state its uncertainty.

## Development

    uv sync --locked --dev
    uv run pytest
    uv run ruff check .
    uv run mypy

## Licence

MIT
