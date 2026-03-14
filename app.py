import gradio as gr
import logging
import shared.logger as log
import shared.util as tu
from typing import Dict
from pipeline import LessonPipeline

# -- initialize logger --
logger = logging.getLogger(__name__)

# -- initialize variables --
timestamp = tu.timestamp

# Global dictionary to store pipeline instances
_pipeline_cache: Dict[str, LessonPipeline] = {}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


MODEL_LLM_MAP = {
    "anthropic": "claude-haiku-4-5-20251001",
    "gemini": "gemini-3.1-pro-preview",
    "openai": "gpt-5-mini",
}


def getAgentPipeline(model: str, passage: str, audience: str, use_cache: bool):
    """Create a pipeline for the specified model and cache it."""
    logger.info("Getting agent pipeline for model: %s", model)
    llm = MODEL_LLM_MAP.get(model, MODEL_LLM_MAP["openai"])
    pipeline = LessonPipeline(llm, passage, audience, use_cache=use_cache)
    _pipeline_cache[model] = pipeline
    return pipeline


def get_cached_pipeline(
    model: str, passage: str = "", audience: str = "", use_cache: bool = False
) -> LessonPipeline:
    """Get cached pipeline or create default if not found."""
    if model in _pipeline_cache:
        return _pipeline_cache[model]

    logger.warning(f"Pipeline for {model} not in cache, creating default...")
    if model not in MODEL_LLM_MAP:
        model = "openai"
    pipeline = LessonPipeline(
        MODEL_LLM_MAP[model], passage=passage, audience=audience, use_cache=use_cache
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


# ============================================================================
# WORKFLOW FUNCTIONS
# ============================================================================


async def run_workflow(
    model: str, passage: str, audience: str, use_cache: bool = False
):
    """Run the complete lesson planning workflow with progress updates."""
    pipeline = getAgentPipeline(model, passage, audience, use_cache)

    try:
        # 1. Researcher Agent
        async for status in pipeline.run_researcher_agent():
            progress = get_workflow_progress(1)
            yield status[:4] + (progress,) + (status[-1],)

        # 2. Editor Agent
        async for status in pipeline.run_editor_agent():
            progress = get_workflow_progress(2)
            yield status[:4] + (progress,) + (status[-1],)

        # 3. Planner Agent
        async for status in pipeline.run_planner_agent():
            progress = get_workflow_progress(3)
            yield status[:4] + (progress,) + (status[-1],)

        # 4. Summarizer Agent
        async for status in pipeline.run_summarizer_agent():
            progress = get_workflow_progress(4)
            yield status[:4] + (progress,) + (status[-1],)

        # Completion
        final_progress = "### ✅ Workflow Complete!\n\nAll steps have been completed successfully. You can now:\n- Review the outputs in the tabs below\n- Evaluate lesson plans\n- Create discussion points"
        pipeline.results[-1] += timestamp() + " - 🎉 Completed workflow"
        yield tuple(pipeline.results) + (final_progress, pipeline.results[-1])

    except Exception as e:
        error_msg = f"❌ Workflow failed: {str(e)}"
        logger.error(f"Workflow error: {e}", exc_info=True)
        yield ("", "", "", "", error_msg, "")


# ============================================================================
# MAIN UI
# ============================================================================


def main():
    with gr.Blocks(title="📖 Bible Lesson Assistant", theme=gr.themes.Soft()) as ui:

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
                    model = gr.Dropdown(
                        label="🤖 AI Model",
                        choices=["anthropic", "gemini", "openai"],
                        value="anthropic",
                        info="Anthropic's Claude is recommended",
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
            lambda: gr.Markdown("### 📊 Status\n\n⏳ Initializing workflow..."),
            outputs=[status_display],
            queue=False,
        ).then(
            run_workflow,
            inputs=[model, passage, audience, use_cache_check],
            outputs=[
                research_notes,
                adapted_notes,
                lesson_plan,
                summary_notes,
                progress_display,
                logs_output,
            ],
        ).then(
            lambda: gr.Markdown(
                "### 📊 Status\n\n✅ **Workflow complete!**\n\n"
                "Review the output tabs on the right."
            ),
            outputs=[status_display],
            queue=False,
        )

        # =====================================================================
        # EVENT HANDLERS: RESET
        # =====================================================================
        reset_btn.click(
            lambda: (
                "",  # passage
                gr.Button(interactive=False),  # submit_btn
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
                submit_btn,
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
