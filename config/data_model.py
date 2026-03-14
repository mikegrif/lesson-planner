"""Pydantic data models and markdown conversion utilities for the lesson planner.

Defines the structured output schemas for each AI agent in the pipeline and
provides ``*_2_markdown`` helper functions that serialise those schemas
into human-readable markdown strings for display and persistence.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class CrossReference(BaseModel):
    """Individual cross-reference with verse and explanation"""

    reference: str = Field(..., description="Bible reference (e.g., 'John 3:16')")
    explanation: str = Field(..., description="Brief explanation of the connection")


class ResearcherOutput(BaseModel):
    """Structured output from the biblical researcher agent"""

    historical_cultural_context: List[str] = Field(
        ..., description="List of historical and cultural context points", min_length=1
    )
    cross_references: List[CrossReference] = Field(
        ..., description="List of cross-references with explanations", min_length=1
    )
    commentary_insights: List[str] = Field(
        ..., description="Summary points from verified sources", min_length=1
    )
    authoritative_summary: List[str] = Field(
        ...,
        description="3-5 bullet points summarizing essential insights",
        # min_length=3,
        # max_length=5
    )


class ScriptureHighlight(BaseModel):
    """Key verse with simplified meaning"""

    verse: str = Field(..., description="Bible verse reference")
    simplified_meaning: str = Field(
        ..., description="Simplified explanation of the verse"
    )


class EditorOutput(BaseModel):
    """Structured output from the content editor agent"""

    adapted_summary: List[str] = Field(
        ...,
        description="5-8 simplified key ideas",
        # min_length=5,
        # max_length=8
    )
    practical_applications: List[str] = Field(
        ...,
        description="3-5 life applications at audience level",
        # min_length=3,
        # max_length=5
    )
    scripture_highlights: List[ScriptureHighlight] = Field(
        ..., description="Key verses with simplified meanings", min_length=1
    )


class TeachingPoint(BaseModel):
    """Individual teaching point with scripture reference"""

    point: str = Field(..., description="The teaching point content")
    scripture_reference: str = Field(..., description="Related Bible verse reference")


class DiscussionQuestion(BaseModel):
    """Discussion question with sample answer"""

    question: str = Field(..., description="The discussion question")
    sample_answer: str = Field(..., description="Sample answer to guide discussion")


class ApplicationScenario(BaseModel):
    """Practical application scenario for students"""

    description: str = Field(..., description="Scenario description")
    discussion_prompts: List[str] = Field(
        ..., description="Questions to guide discussion", min_length=1
    )
    possible_responses: List[str] = Field(
        ..., description="Possible student responses", min_length=1
    )


class PlannerOutput(BaseModel):
    """Structured output from the lesson planner agent"""

    title: str = Field(..., description="Lesson title")
    objective: str = Field(..., description="Lesson objective")
    icebreaker_activity: str = Field(..., description="Opening icebreaker activity")
    key_teaching_points: List[TeachingPoint] = Field(
        ..., description="Main teaching points with scripture", min_length=1
    )
    guided_discussion_questions: List[DiscussionQuestion] = Field(
        ..., description="Discussion questions with sample answers", min_length=1
    )
    practical_application: List[ApplicationScenario] = Field(
        ..., description="Practical application scenarios"
    )
    closing_prayer_or_reflection: str = Field(
        ..., description="Closing prayer or reflection"
    )
    duration_minutes: int = Field(..., description="Total lesson duration in minutes")


class SummarizerOutput(BaseModel):
    """Structured output from the summarizer agent"""

    paragraphs: List[str] = Field(
        ...,
        description="3-4 theological paragraphs (5-7 sentences each)",
        # min_length=3,
        # max_length=4
    )


class CommunicatorOutput(BaseModel):
    """Structured output from the communicator agent"""

    talking_points: str = Field(..., description="talking points in markdown format")


class CriterionScores(BaseModel):
    """Scores (1-10) for specific evaluation criteria"""

    theological_accuracy: int = Field(
        ..., ge=1, le=10, description="Is the content biblically sound? (30% weight)"
    )
    age_appropriateness: int = Field(
        ...,
        ge=1,
        le=10,
        description="Is it suitable for the target audience? (25% weight)",
    )
    pedagogical_design: int = Field(
        ..., ge=1, le=10, description="Are teaching methods effective? (25% weight)"
    )
    engagement_creativity: int = Field(
        ..., ge=1, le=10, description="Will it capture attention? (20% weight)"
    )


class PlanEvaluation(BaseModel):
    """Detailed evaluation of a single lesson plan version"""

    version_number: int = Field(..., description="The version number of the document")
    detailed_analysis: str = Field(
        ..., description="In-depth evaluation of this plan against all criteria"
    )
    scores: CriterionScores = Field(
        ..., description="Scores for each individual criterion"
    )


class EvaluatorOutput(BaseModel):
    """Structured output from the AI evaluation agent"""

    evaluation_overview: str = Field(
        ..., description="Overview of the evaluation process and standards used"
    )
    plan_evaluations: List[PlanEvaluation] = Field(
        ..., description="List of evaluations for every version provided"
    )
    overall_ranking_justification: str = Field(
        ..., description="Ranking of all plans from best to worst with justification"
    )

    # Fields required by EVALUATOR_AGENT prompt
    selected_version: int = Field(
        ..., description="The version number of the best match"
    )
    reasoning: str = Field(
        ...,
        description="Detailed explanation of why the selected version is the best match",
    )
    summary_of_other_versions: str = Field(
        ..., description="Brief comparison of the non-selected versions"
    )
    final_recommendation: str = Field(
        ..., description="The final recommendation and concluding thoughts"
    )


# --- utility functions ---


def research_notes_2_markdown(notes: ResearcherOutput) -> str:
    """Convert research notes to markdown format"""
    md = "# Historical & Cultural Context\n"
    for item in notes.historical_cultural_context:
        md += f"- {item}\n"

    md += "\n# Cross-References\n"
    for ref in notes.cross_references:
        md += f"- {ref.reference} — {ref.explanation}\n"

    md += "\n# Commentary Insights\n"
    for insight in notes.commentary_insights:
        md += f"- {insight}\n"

    md += "\n# Authoritative Summary\n"
    for summary in notes.authoritative_summary:
        md += f"- {summary}\n"

    return md


def adapted_notes_2_markdown(notes: EditorOutput) -> str:
    """Convert adapted notes to markdown format"""
    md = "# Adapted Summary\n"
    for item in notes.adapted_summary:
        md += f"- {item}\n"

    md += "\n# Practical Applications\n"
    for app in notes.practical_applications:
        md += f"- {app}\n"

    md += "\n# Scripture Highlights\n"
    for highlight in notes.scripture_highlights:
        md += f"- {highlight.verse} — {highlight.simplified_meaning}\n"

    return md


def lesson_plan_2_markdown(plan: PlannerOutput) -> str:
    """Convert lesson plan to markdown format"""
    md = f"# {plan.title}\n\n"
    md += f"**Duration:** {plan.duration_minutes} minutes\n\n"
    md += f"## Objective\n{plan.objective}\n\n"
    md += f"## Icebreaker Activity\n{plan.icebreaker_activity}\n\n"

    md += "## Key Teaching Points\n"
    for i, point in enumerate(plan.key_teaching_points, 1):
        md += f"{i}. {point.point} – *{point.scripture_reference}*\n"

    md += "\n## Guided Discussion Questions\n"
    for i, q in enumerate(plan.guided_discussion_questions, 1):
        md += f"{i}. {q.question}\n"
        md += f"   - Sample answer: {q.sample_answer}\n\n"

    md += "## Practical Application\n"
    for i, scenario in enumerate(plan.practical_application, 1):
        md += f"### Scenario {i}\n"
        md += f"{scenario.description}\n\n"
        md += "**Discussion Prompts:**\n"
        for prompt in scenario.discussion_prompts:
            md += f"- {prompt}\n"
        md += "\n**Possible Responses:**\n"
        for response in scenario.possible_responses:
            md += f"- {response}\n"
        md += "\n"

    md += f"## Closing Prayer or Reflection\n{plan.closing_prayer_or_reflection}\n"

    return md


def summary_2_markdown(summary: SummarizerOutput) -> str:
    """Convert paragraphs to markdown format"""
    return "\n\n".join(summary.paragraphs)


def evaluation_2_markdown(evaluation: EvaluatorOutput) -> str:
    """Convert the evaluation to a readable markdown format"""
    md = f"# Evaluation Report\n\n## Overview\n{evaluation.evaluation_overview}\n\n"

    md += "## Detailed Evaluations\n"
    for eval in evaluation.plan_evaluations:
        md += f"### Version {eval.version_number}\n"
        md += f"**Scores:**\n"
        md += f"- Theological Accuracy: {eval.scores.theological_accuracy}/10\n"
        md += f"- Age Appropriateness: {eval.scores.age_appropriateness}/10\n"
        md += f"- Pedagogical Design: {eval.scores.pedagogical_design}/10\n"
        md += f"- Engagement: {eval.scores.engagement_creativity}/10\n\n"
        md += f"**Analysis:** {eval.detailed_analysis}\n\n"

    md += f"## Final Decision\n"
    md += f"**Selected Version:** {evaluation.selected_version}\n"
    md += f"**Reasoning:** {evaluation.reasoning}\n\n"
    md += f"**Summary of Others:** {evaluation.summary_of_other_versions}\n\n"
    md += (
        f"**Ranking & Justification:**\n{evaluation.overall_ranking_justification}\n\n"
    )
    md += f"**Recommendation:** {evaluation.final_recommendation}\n"
    return md


def discussion_2_markdown(notes: CommunicatorOutput) -> str:
    """Convert communicator talking-point notes to markdown format.

    Args:
        notes: Structured output from the communicator agent.

    Returns:
        Markdown string ending with a trailing newline.
    """
    return notes.talking_points + "\n"
