import gradio as gr
import logging
import shared.logger as log
import shared.util as tu
from typing import Dict
import uuid
from pipeline import LessonPipeline
from shared.llm_agent import MODEL_NAMES

# -- initialize logger --
logger = logging.getLogger(__name__)

# -- initialize variables --
timestamp = tu.timestamp

# Global dictionary to store pipeline instances
_pipeline_cache: Dict[str, LessonPipeline] = {}
_workflow_stop_flags: Dict[str, bool] = {}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


MODEL_LLM_MAP = {
    key: value
    for key, value in MODEL_NAMES.items()
    if "." not in key and ":" not in key and value.strip()
}
MODEL_LLM_MAP.setdefault("anthropic", "claude-haiku-4-5-20251001")
MODEL_LLM_MAP.setdefault("gemini", "gemini-3.1-pro-preview")
MODEL_LLM_MAP.setdefault("openai", "gpt-5-mini")
MODEL_CHOICES = list(MODEL_LLM_MAP.keys())


def getAgentPipeline(
    model: str,
    passage: str,
    audience: str,
    focus: str = "",
    use_cache: bool = False,
):
    """Create a pipeline for the specified model and cache it."""
    logger.info("Getting agent pipeline for model: %s", model)
    if model not in MODEL_LLM_MAP:
        logger.warning("Unsupported model key '%s'; defaulting to openai.", model)
        model = "openai"
    selected_model = MODEL_LLM_MAP.get(model, MODEL_LLM_MAP.get("openai", "gpt-5-mini"))
    pipeline = LessonPipeline(
        selected_model,
        passage,
        audience,
        use_cache=use_cache,
        focus=focus,
    )
    _pipeline_cache[model] = pipeline
    return pipeline


def get_cached_pipeline(
    model: str,
    passage: str = "",
    audience: str = "",
    focus: str = "",
    use_cache: bool = False,
) -> LessonPipeline:
    """Get cached pipeline or create default if not found."""
    if model in _pipeline_cache:
        return _pipeline_cache[model]

    logger.warning(f"Pipeline for {model} not in cache, creating default...")
    if model not in MODEL_LLM_MAP:
        model = "openai"
    selected_model = MODEL_LLM_MAP[model]
    pipeline = LessonPipeline(
        selected_model,
        passage=passage,
        audience=audience,
        use_cache=use_cache,
        focus=focus,
    )
    _pipeline_cache[model] = pipeline
    return pipeline


# ============================================================================
# INPUT VALIDATION & BUTTON STATE HANDLERS
# ============================================================================
def validate_passage(passage: str) -> tuple[bool, str]:
    """Validate Bible passage input and return validation status with message."""
    if not passage or not passage.strip():
        return False, "❌ Please enter a Bible passage (e.g., Matthew 5:1-12)"
    if len(passage.strip()) < 3:
        return False, "❌ Passage is too short. Please enter a valid Bible reference"
    return True, "✅ Passage is valid"


def update_run_button_state(passage: str) -> dict:
    """Update run button state based on passage input."""
    is_valid, message = validate_passage(passage)
    return {
        "submit_btn": gr.Button(interactive=is_valid),
        "validation_msg": gr.Markdown(message),
    }


def enable_run_button(passage: str) -> gr.Button:
    """Enable run button if passage has valid content."""
    is_valid, _ = validate_passage(passage)
    return gr.Button(interactive=is_valid)


def enable_analyze_button(lesson_plan: str) -> gr.Button:
    """Enable analyze button if lesson plan has content."""
    return gr.Button(interactive=bool(lesson_plan.strip()))


def get_workflow_progress(step: int) -> str:
    """Generate workflow progress indicator."""
    steps = [
        ("📖 Initial Research", 1),
        ("✏️ Adapt Notes", 2),
        ("📋 Create Lesson Plan", 3),
        ("📝 Summary", 4),
    ]

    progress = "### Workflow Progress\n\n"
    for step_name, step_num in steps:
        if step_num < step:
            progress += f"✅ {step_name}\n\n"
        elif step_num == step:
            progress += f"⏳ {step_name} (in progress...)\n\n"
        else:
            progress += f"⏹️ {step_name}\n\n"
    return progress


def clear_all_outputs():
    """Clear all output fields."""
    return {
        "research_notes": gr.Markdown(""),
        "adapted_notes": gr.Markdown(""),
        "lesson_plan": gr.Markdown(""),
        "summary_notes": gr.Markdown(""),
        "logs_output": gr.Textbox(""),
    }


def start_workflow_session():
    """Initialize a workflow session id and clear any stop request."""
    run_id = str(uuid.uuid4())
    _workflow_stop_flags[run_id] = False
    return (
        gr.Markdown("### 📊 Status\n\n⏳ Initializing workflow..."),
        run_id,
        gr.Button(interactive=False),
        gr.Button(interactive=True),
    )


def stop_workflow_session(run_id: str):
    """Request cooperative cancellation for the active workflow."""
    if run_id:
        _workflow_stop_flags[run_id] = True
        return (
            gr.Markdown("### 📊 Status\n\n🛑 Stop requested. Finishing current step..."),
            gr.Button(interactive=False),
        )
    return (
        gr.Markdown("### 📊 Status\n\n⚠️ No active workflow to stop."),
        gr.Button(interactive=False),
    )


def is_stop_requested(run_id: str) -> bool:
    """Check whether stop was requested for this workflow run."""
    return bool(run_id) and _workflow_stop_flags.get(run_id, False)


# ============================================================================
# WORKFLOW FUNCTIONS
# ============================================================================


async def run_workflow(
    model: str,
    passage: str,
    audience: str,
    focus: str = "",
    use_cache: bool = False,
    run_id: str = "",
):
    """Run the complete lesson planning workflow with progress updates."""
    pipeline = getAgentPipeline(model, passage, audience, focus=focus, use_cache=use_cache)

    try:
        if is_stop_requested(run_id):
            stop_progress = "### ⏹️ Workflow Stopped\n\nStopped before execution started."
            yield (
                pipeline.results[0],
                pipeline.results[1],
                pipeline.results[2],
                pipeline.results[3],
                stop_progress,
                pipeline.results[-1],
                "### 📊 Status\n\n🛑 Workflow stopped.",
                gr.Button(interactive=True),
                gr.Button(interactive=False),
            )
            return

        # 1. Researcher Agent
        async for status in pipeline.run_researcher_agent():
            if is_stop_requested(run_id):
                pipeline.results[-1] += (
                    timestamp() + " - 🛑 Workflow stop requested by user.\n"
                )
                stop_progress = (
                    "### ⏹️ Workflow Stopped\n\n"
                    "Stopped after Initial Research. Partial outputs are preserved."
                )
                yield (
                    pipeline.results[0],
                    pipeline.results[1],
                    pipeline.results[2],
                    pipeline.results[3],
                    stop_progress,
                    pipeline.results[-1],
                    "### 📊 Status\n\n🛑 Workflow stopped by user.",
                    gr.Button(interactive=True),
                    gr.Button(interactive=False),
                )
                return
            progress = get_workflow_progress(1)
            yield status[:4] + (
                progress,
                status[-1],
                "### 📊 Status\n\n⏳ Running Initial Research...",
                gr.Button(interactive=False),
                gr.Button(interactive=True),
            )

        # 2. Editor Agent
        async for status in pipeline.run_editor_agent():
            if is_stop_requested(run_id):
                pipeline.results[-1] += (
                    timestamp() + " - 🛑 Workflow stop requested by user.\n"
                )
                stop_progress = (
                    "### ⏹️ Workflow Stopped\n\n"
                    "Stopped after Adapt Notes. Partial outputs are preserved."
                )
                yield (
                    pipeline.results[0],
                    pipeline.results[1],
                    pipeline.results[2],
                    pipeline.results[3],
                    stop_progress,
                    pipeline.results[-1],
                    "### 📊 Status\n\n🛑 Workflow stopped by user.",
                    gr.Button(interactive=True),
                    gr.Button(interactive=False),
                )
                return
            progress = get_workflow_progress(2)
            yield status[:4] + (
                progress,
                status[-1],
                "### 📊 Status\n\n⏳ Running Adapt Notes...",
                gr.Button(interactive=False),
                gr.Button(interactive=True),
            )

        # 3. Planner Agent
        async for status in pipeline.run_planner_agent():
            if is_stop_requested(run_id):
                pipeline.results[-1] += (
                    timestamp() + " - 🛑 Workflow stop requested by user.\n"
                )
                stop_progress = (
                    "### ⏹️ Workflow Stopped\n\n"
                    "Stopped after Lesson Plan generation. Partial outputs are preserved."
                )
                yield (
                    pipeline.results[0],
                    pipeline.results[1],
                    pipeline.results[2],
                    pipeline.results[3],
                    stop_progress,
                    pipeline.results[-1],
                    "### 📊 Status\n\n🛑 Workflow stopped by user.",
                    gr.Button(interactive=True),
                    gr.Button(interactive=False),
                )
                return
            progress = get_workflow_progress(3)
            yield status[:4] + (
                progress,
                status[-1],
                "### 📊 Status\n\n⏳ Running Lesson Plan generation...",
                gr.Button(interactive=False),
                gr.Button(interactive=True),
            )

        # 4. Summarizer Agent
        async for status in pipeline.run_summarizer_agent():
            if is_stop_requested(run_id):
                pipeline.results[-1] += (
                    timestamp() + " - 🛑 Workflow stop requested by user.\n"
                )
                stop_progress = (
                    "### ⏹️ Workflow Stopped\n\n"
                    "Stopped during Summary generation. Partial outputs are preserved."
                )
                yield (
                    pipeline.results[0],
                    pipeline.results[1],
                    pipeline.results[2],
                    pipeline.results[3],
                    stop_progress,
                    pipeline.results[-1],
                    "### 📊 Status\n\n🛑 Workflow stopped by user.",
                    gr.Button(interactive=True),
                    gr.Button(interactive=False),
                )
                return
            progress = get_workflow_progress(4)
            yield status[:4] + (
                progress,
                status[-1],
                "### 📊 Status\n\n⏳ Running Summary generation...",
                gr.Button(interactive=False),
                gr.Button(interactive=True),
            )

        # Completion
        final_progress = "### ✅ Workflow Complete!\n\nAll steps have been completed successfully. You can now:\n- Review the outputs in the tabs below\n- Evaluate lesson plans\n- Create discussion points"
        pipeline.results[-1] += timestamp() + " - 🎉 Completed workflow"
        yield (
            pipeline.results[0],
            pipeline.results[1],
            pipeline.results[2],
            pipeline.results[3],
            final_progress,
            pipeline.results[-1],
            "### 📊 Status\n\n✅ **Workflow complete!**\n\nReview the output tabs on the right.",
            gr.Button(interactive=True),
            gr.Button(interactive=False),
        )

    except Exception as e:
        error_msg = f"❌ Workflow failed: {str(e)}"
        logger.error(f"Workflow error: {e}", exc_info=True)
        yield (
            pipeline.results[0] if pipeline else "",
            pipeline.results[1] if pipeline else "",
            pipeline.results[2] if pipeline else "",
            pipeline.results[3] if pipeline else "",
            "### ❌ Workflow Failed",
            (pipeline.results[-1] + timestamp() + f" - {error_msg}\n")
            if pipeline
            else error_msg,
            f"### 📊 Status\n\n{error_msg}",
            gr.Button(interactive=True),
            gr.Button(interactive=False),
        )
    finally:
        if run_id:
            _workflow_stop_flags.pop(run_id, None)


# ============================================================================
# MAIN UI
# ============================================================================


def main():
    with gr.Blocks(title="📖 Bible Lesson Assistant", theme=gr.themes.Soft()) as ui:
        workflow_run_id = gr.State("")

        # =====================================================================
        # HEADER
        # =====================================================================
        gr.Markdown(
            "# 📖 Bible Lesson Assistant\n"
            "*AI-Powered Lesson Planning for Biblical Passages*"
        )

        with gr.Row(equal_height=False):

            # =================================================================
            # LEFT COLUMN: Config + Controls + Status + Progress + Logs
            # =================================================================
            with gr.Column(scale=1, min_width=320):

                with gr.Group():
                    gr.Markdown("### ⚙️ Configuration")

                    passage = gr.Textbox(
                        label="📖 Bible Passage",
                        lines=1,
                        placeholder="e.g., Matthew 5:1-12, Romans 3:23",
                        info="Enter the Bible passage reference",
                    )
                    validation_msg = gr.Markdown("")

                    audience = gr.Dropdown(
                        label="👥 Target Audience",
                        choices=[
                            "middle school boys",
                            "young adults",
                            "mature christians",
                        ],
                        value="middle school boys",
                    )
                    focus_text = gr.Textbox(
                        label="🎯 Lesson Focus (optional)",
                        lines=2,
                        placeholder="e.g., grace, discipleship, repentance, prayer",
                        info="Optional emphasis to keep explicit throughout the lesson plan.",
                    )
                    gr.Markdown(
                        "💡 *Hint:* Try a specific focus like **forgiveness in conflict**, "
                        "**identity in Christ**, or **faith during suffering**."
                    )
                    model = gr.Dropdown(
                        label="🤖 AI Model",
                        choices=MODEL_CHOICES,
                        value=MODEL_CHOICES[0] if MODEL_CHOICES else "anthropic",
                        info="Model selection is loaded from shared/model.properties.",
                    )
                    use_cache_check = gr.Checkbox(
                        label="📌 Resume from Previous",
                        value=False,
                        info="Use previously generated content if available",
                    )

                with gr.Row():
                    submit_btn = gr.Button(
                        "▶️ Start Workflow",
                        interactive=False,
                        scale=2,
                        variant="primary",
                    )
                    stop_btn = gr.Button(
                        "⏹️ Stop Workflow",
                        interactive=False,
                        scale=1,
                        variant="stop",
                    )
                    reset_btn = gr.Button("🔄 Clear", scale=1, variant="secondary")

                status_display = gr.Markdown(
                    "### 📊 Status\n\nConfigure above and click **Start Workflow**."
                )

                progress_display = gr.Markdown(
                    "### Workflow Progress\n\n"
                    "⏹️ Initial Research\n\n"
                    "⏹️ Adapt Notes\n\n"
                    "⏹️ Create Lesson Plan\n\n"
                    "⏹️ Summary"
                )

                with gr.Accordion("📋 Activity Log", open=False):
                    logs_output = gr.Textbox(
                        label="Workflow Logs",
                        lines=10,
                        max_lines=50,
                        interactive=False,
                        placeholder="System logs will appear here...",
                    )

            # =================================================================
            # RIGHT COLUMN: Output Tabs
            # =================================================================
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("📚 Initial Research", id="research"):
                        research_notes = gr.Markdown(
                            value="*Research notes will appear here after the workflow runs*",
                            buttons=["copy"],
                        )

                    with gr.TabItem("✏️ Adapted Notes", id="adapted"):
                        adapted_notes = gr.Markdown(
                            value="*Adapted notes will appear here after the workflow runs*",
                            buttons=["copy"],
                        )

                    with gr.TabItem("📋 Lesson Plan", id="lesson"):
                        lesson_plan = gr.Markdown(
                            value="*Lesson plan will appear here after the workflow runs*",
                            buttons=["copy"],
                        )

                    with gr.TabItem("📝 Summary", id="summary"):
                        summary_notes = gr.Markdown(
                            value="*Summary will appear here after the workflow runs*",
                            buttons=["copy"],
                        )

        # =====================================================================
        # EVENT HANDLERS: INPUT VALIDATION
        # =====================================================================
        passage.change(
            enable_run_button,
            inputs=[passage],
            outputs=[submit_btn],
        )

        # =====================================================================
        # EVENT HANDLERS: WORKFLOW
        # =====================================================================
        submit_btn.click(
            start_workflow_session,
            outputs=[status_display, workflow_run_id, submit_btn, stop_btn],
            queue=False,
        ).then(
            run_workflow,
            inputs=[model, passage, audience, focus_text, use_cache_check, workflow_run_id],
            outputs=[
                research_notes,
                adapted_notes,
                lesson_plan,
                summary_notes,
                progress_display,
                logs_output,
                status_display,
                submit_btn,
                stop_btn,
            ],
        )

        stop_btn.click(
            stop_workflow_session,
            inputs=[workflow_run_id],
            outputs=[status_display, stop_btn],
            queue=False,
        )

        # =====================================================================
        # EVENT HANDLERS: RESET
        # =====================================================================
        reset_btn.click(
            lambda: (
                "",  # passage
                "",  # focus_text
                "",  # workflow_run_id
                gr.Button(interactive=False),  # submit_btn
                gr.Button(interactive=False),  # stop_btn
                gr.Markdown(""),  # research_notes
                gr.Markdown(""),  # adapted_notes
                gr.Markdown(""),  # lesson_plan
                gr.Markdown(""),  # summary_notes
                gr.Textbox(""),  # logs_output
                gr.Markdown(
                    "### 📊 Status\n\n🔄 All outputs cleared. Ready to begin again."
                ),  # status_display
                gr.Markdown(
                    "### Workflow Progress\n\n"
                    "⏹️ Initial Research\n\n"
                    "⏹️ Adapt Notes\n\n"
                    "⏹️ Create Lesson Plan\n\n"
                    "⏹️ Summary"
                ),  # progress_display
            ),
            outputs=[
                passage,
                focus_text,
                workflow_run_id,
                submit_btn,
                stop_btn,
                research_notes,
                adapted_notes,
                lesson_plan,
                summary_notes,
                logs_output,
                status_display,
                progress_display,
            ],
            queue=False,
        )

    ui.launch(share=False)


if __name__ == "__main__":
    queue_listener = log.setup_queue_logging()
    queue_listener.start()
    try:
        main()
    finally:
        queue_listener.stop()
