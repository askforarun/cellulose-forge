# CelluloseForge tutorial for AI agents

This folder contains a deliberately simple Beamer tutorial covering five ways
to use CelluloseForge:

- Codex or Claude Code directly in the repository;
- GitHub Copilot through the CelluloseForge MCP server;
- free local conversation through Ollama;
- the local browser interface for guided builds and structure visualization;
- the normal command-line interface without AI.

## Build

```bash
pdflatex -interaction=nonstopmode -halt-on-error cellulose_forge_ai_agents.tex
pdflatex -interaction=nonstopmode -halt-on-error cellulose_forge_ai_agents.tex
```

The generated presentation is `cellulose_forge_ai_agents.pdf`.

## Release gate

Do not publish or record this tutorial against the current public package until
a CelluloseForge release containing `cellulose-forge chat`,
`cellulose-forge-mcp` and `cellulose-forge gui` is available from PyPI. Before
recording, install that release into a clean environment and rerun every command
shown in the deck.

The recorded local-model workflow uses the tested `qwen3:8b` model. The smaller
`nemotron-3-nano:4b` remains an alternative; rerun the full slide dialogue
with it before recording against it.
Model names should be rechecked against the
official Ollama library before recording:

- <https://docs.ollama.com/quickstart>
- <https://ollama.com/library/qwen3>
- <https://ollama.com/library/nemotron-3-nano>
