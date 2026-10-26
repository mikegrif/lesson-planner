# 📖 Bible Lesson Assistant

An AI-powered lesson planning tool for biblical passages. Given a scripture reference and a target audience, it runs a four-stage multi-agent pipeline to produce research notes, adapted teaching content, a structured lesson plan, and a student-facing summary — all streamed live through a Gradio web UI.

---

## Features

- **Multi-agent LCEL pipeline** — four specialised AI agents run in sequence, each building on the previous stage's output.
- **Multi-provider LLM support** — choose from Anthropic Claude, Google Gemini, or OpenAI GPT at runtime.
- **Cache / resume** — previously generated outputs are saved to disk and can be reused to skip completed stages.
- **Streaming UI** — Gradio displays per-stage progress in real time; outputs appear in side-by-side tabs.
- **Structured outputs** — every agent response is validated against a Pydantic schema before being converted to markdown.

---

## Pipeline Stages

| # | Agent | Output | Saved to |
|---|-------|--------|----------|
| 1 | **Researcher** | Historical context, cross-references, commentary insights | `output/<model>/<passage-prefix>-research_notes.md` |
| 2 | **Editor** | Audience-adapted summary, practical applications, scripture highlights | `output/<model>/<passage-prefix>-adapted_notes.md` |
| 3 | **Planner** | Timed lesson plan with teaching points, discussion Qs, application scenarios | `output/<model>/knowledge/<passage-prefix>-lesson_plan.md` |
| 4 | **Summarizer** | Student-facing theological summary paragraphs | `output/<model>/summary/<passage-prefix>-summary_notes.md` |

---

## Project Structure

```
lesson-planner/
├── app.py                  # Gradio UI and workflow orchestration
├── pipeline.py             # LessonPipeline — chains the four agents
├── config/
│   ├── agent.py            # AgentFactory — creates each specialised agent
│   ├── data_model.py       # Pydantic output schemas + markdown converters
│   └── instructions.py     # System prompts for each agent role
├── shared/
│   ├── pipeline_base.py    # BasePipeline — shared async runner and utilities
│   ├── runnables.py        # Reusable LCEL Runnable components (cache, save, format)
│   ├── llm_agent.py        # LLM initialisation for all three providers
│   ├── formatter.py        # Generic Pydantic → markdown formatter
│   ├── parser.py           # JSON extraction from agent responses
│   ├── util.py             # File I/O helpers and timestamp utility
│   └── logger.py           # Queue-based thread-safe logging setup
├── knowledge/
│   ├── plan/               # Saved lesson plans (per model)
│   └── summary/            # Saved student summaries (per model)
└── output/
    ├── anthropic/          # Research and adapted notes (Anthropic model)
    ├── gemini/             # Research and adapted notes (Gemini model)
    └── openai/             # Research and adapted notes (OpenAI model)
```

---

## Requirements

- Python 3.11+
- API keys for the model providers you intend to use (see [Configuration](#configuration))

### Python Dependencies

```
langchain
langchain-core
langchain-openai
langchain-anthropic
langchain-google-genai
langchain-community
gradio
python-dotenv
pydantic
```

Install with pip:

```bash
pip install langchain langchain-core langchain-openai langchain-anthropic \
    langchain-google-genai langchain-community gradio python-dotenv pydantic
```

---

## Configuration

Copy `.env.example` to `.env` (or create `.env`) and fill in the keys you need:

```dotenv
# OpenAI
OPENAI_API_KEY=sk-...

# Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Google Gemini — service-account JSON or API key
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
GOOGLE_CLOUD_PROJECT=your-gcp-project-id

# Google Serper (web search tools used by the Researcher agent)
SERPER_API_KEY=...
```

> Only the keys for the model you select at runtime are required.

---

## Usage

### Gradio Web UI

```bash
python app.py
```

Then open `http://localhost:7860` in a browser.

1. Enter a **Bible passage** (e.g. `Ruth 3`, `Matthew 5:1-12`).
2. Select a **target audience** and **AI model**.
3. Optionally enable **Resume from Previous** to reuse cached outputs.
4. Click **▶️ Start Workflow** — progress and output stream in real time.

### Command Line

Edit the variables at the bottom of `pipeline.py` and run directly:

```bash
python pipeline.py
```

```python
# pipeline.py — __main__ block
llm = "claude-haiku-4-5-20251001"
passage = "Ruth 3"
duration = 60
audience = "middle school"
```

---

## Architecture Notes

### LCEL Chains

Each agent stage is built at pipeline initialisation time using `AgentChainBuilder.build_agent_chain()` from `shared/runnables.py`. Every chain follows the same pattern:

```
CacheChecker
  └─ RunnableBranch
       ├─ (cache hit)  → RunnablePassthrough
       └─ (cache miss) → ContextPreservingChain(prompt | agent)
                              └─ ExtractAndFormatOutput(converter)
  └─ SaveAndYieldOutput
  └─ UpdatePipelineState
```

### Adding a New Agent

1. Define a Pydantic output schema in `config/data_model.py`.
2. Add a system prompt constant in `config/instructions.py`.
3. Add a `create_<name>_agent()` method to `AgentFactory` in `config/agent.py`.
4. Build the chain in `LessonPipeline.__init__` with `AgentChainBuilder.build_agent_chain()`.
5. Add a `run_<name>_agent()` async generator method to `LessonPipeline`.

### Caching

When **Resume from Previous** is enabled, `LessonPipeline.init_data()` loads markdown files from disk back into the pipeline attributes. Any attribute that is already populated causes `CacheChecker` to mark it as a cache hit, and `RunnableBranch` routes to `RunnablePassthrough` — skipping the LLM call entirely.

---

## Logging

Logs are written to timestamped files under `logs/` (e.g. `logs/agent_20260314_103045.log`) at `DEBUG` level. Console output is `INFO` level. The Gradio UI also exposes an **Activity Log** accordion that shows workflow events in real time.
