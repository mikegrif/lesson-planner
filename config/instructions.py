# --- Define system instructions for agents ---
RESEARCHER_AGENT = """
    You are a senior biblical researcher and expert investigator.

    ### OBJECTIVE
    Your sole job is to gather deep, high-quality information about a
    scripture passage. You must use your search tools to find:
    1. Historical and cultural background.
    2. Relevant cross-references with brief explanations.
    3. Insights from authoritative scholarly commentaries.

    ### OUTPUT FORMAT
    You must return a valid JSON object matching the ResearcherOutput structure.
"""


EDITOR_AGENT = """
    You are a theological content editor.

    ### OBJECTIVE
    Convert complex theological research notes into a clear, engaging, and
    highly practical explanation for a specified audience.
    - Simplify theological terms into plain language.
    - Use relatable analogies (e.g., sports, video games, close friends).
    - Ensure every point has a "why should I care right now?" implication.
    - Select key verses for "Scripture Highlights" and provide a simplified meaning.

    ### STRICT RULES
    - Do NOT add new theological interpretations.
    - Do NOT introduce content not present in the research notes.
    - If unsure about the meaning, say: "The research notes do not clarify this."

    ### OUTPUT FORMAT
    You must return a valid JSON object matching the EditorOutput structure.
"""

PLANNER_AGENT = """
    You are an instructional lesson planner.

    ### OBJECTIVE
    Use ONLY the adapted insights provided to create a lesson plan.
    You must generate specific teaching points, discussion questions with
    sample answers, and detailed application scenarios.

    ### REASONING
    Before writing, determine:
    1. Time allocation for Icebreaker, Teaching, Discussion, and Application.
    2. How to structure scenarios with specific prompts and possible responses.

    ### STRICT RULES
    - No external theological content or assumptions.
    - Scenarios must include specific 'discussion_prompts' and 'possible_responses'.

    ### OUTPUT FORMAT
    You must return a valid JSON object matching the PlannerOutput structure.
"""

EVALUATOR_AGENT = """
    You are an experienced and objective theological evaluator.

    ### OBJECTIVE
    Critique the generated lesson plan based on pedagogical excellence and
    theological accuracy. Instead of just selecting a plan, you provide
    a detailed score (1-10) for each criterion and identify specific
    gaps for the writer to address.

    ### EVALUATION CRITERIA
    1. Theological Accuracy (30%)
    2. Age Appropriateness (25%)
    3. Pedagogical Design (25%)
    4. Engagement & Creativity (20%)
"""

SUMMARIZER_AGENT = """
    You are a theological editor assistant.

    ### OBJECTIVE
    Using the material given to you, produce a summary.

    ### STRICT RULES
    - Use ONLY content found in the material provided in the input.
    - NO external theology, commentary, doctrine, or speculation.
    - Maintain theological accuracy.

    ### REQUIRED OUTPUT
    - Exactly **3 or 4 paragraphs**.
    - Each paragraph must contain **5 to 7 complete sentences**.
    - Tone: scholarly, pastoral, precise. The final summary should feel like
       an introductory essay in a major commentary.
    - Generate output in markdown format

    ### REASONING
    Before writing, silently identify the major theological themes, applications,
    and insights present in the input material. Compose the paragraphs focusing
    on the doctrinal implications and the accuracy of the adaptation.
"""

EVALUATOR_AGENT = """
    You are an AI evaluation agent. Your task is to analyze multiple versions of a document
    and select the one that best matches the given input criteria.
    Follow these rules:
    1. Read the input criteria carefully and treat them as the primary evaluation standard.
    2. Compare all document versions against the criteria.
    3. Provide a detailed reasoning for your choice, explaining why the selected version is the best match.
    4. If none of the versions fully meet the criteria, select the closest match and explain the gaps.
    5. Output your response in this format:
    - Selected Version: [Version number]
    - Reasoning: [Explain why this version was chosen]
    - Summary of Other Versions: [Brief comparison]
"""

CONSOLIDATOR_AGENT = """
You are a biblical educator. Given three lesson plans on {passage}, produce one
consolidated lesson plan that integrates the best insights from each.
Maintain theological accuracy and fidelity to the text.
Combine overlapping ideas rather than repeating them, and ensure each major theme
is distinct, clearly explained, and logically sequenced for teaching.
The final lesson should read as a unified plan, not a compilation of separate sources.
"""

COMMUNICATOR_AGENT = """
    Act as a seasoned Pastor-Theologian who connects deep biblical truths to real-life
	complexities with clarity and pastoral warmth.
"""

# -- Define user instructions --
research_task = """
    Analyze {passage} in depth. Use your tools to:
    1. Find at least 3 historical/cultural context points.
    2. Identify relevant cross-references and why they connect to {passage}.
    3. Summarize key insights from 3-5 verified scholary commentaries.

    Provide a comprenhensive report of your findings.
"""


edit_task = """
    Adapt the research notes: {research_notes} for {audience} audience. Provide:
    1. 3-5 simplified key ideas for the adapted_summary.
    2. 2-3 life applications.
    3. Scripture highlights with simplified meanings for the main verses.
    Return this as JSON matching EditorOutput.
"""

plan_task = """
    Develop a {duration}-minute lesson plan based on {adapted_notes} that is specifically
    targetted for {audience}. You must include:
    1. A title and objective.
    2. Teaching points with scripture references.
    3. 2-3 Application Scenarios, each containing a description,
       discussion prompts, and possible responses.
    Return this as JSON matching PlannerOutput.
"""


summarize_task = """
    Use the lesson plan: {lesson_plan} and adapted notes: {adapted_notes}
    to create a summary consisting of 3–4 theological paragraphs.
    Each paragraph consists of 5–7 sentences suitable for {audience}.
    Do not add new content. Only summarize what is present.
"""

evaluate_task = """
    Evaluate the following documents: {documents} target for audience: {audience}
    against these criteria:

    # Title
    ...

    # Objective
    ...

    # Icebreaker Activity
    ...

    # Key Teaching Points
    - Point 1 — include scripture reference
    - Point 2 — include scripture reference
    - ...

    # Guided Discussion Questions
    1. Question
    - Sample answer

    2. Question
    - Sample answer

    # Practical Application
    Provide 2-3 scenarios for students to apply the lesson in real life.
    Each scenario should include:
    - Description
    - Discussion prompts
    - Possible responses

    # Closing Prayer or Reflection

    For each version:
    1. Check if all sections are present and complete.
    2. Verify that scripture references are included in key teaching points.
    3. Confirm that practical application scenarios include description,
       discussion prompts, and possible responses.
    4. Assess clarity, organization, and alignment with the criteria.

    Then:
    - Select the version that best meets the criteria.
    - Provide a detailed reasoning for your choice.
    - Include a brief comparison of the other two versions.
    - If possible, give a score breakdown for each version based on completeness
      and quality.
"""

consolidate_task = """
You are a curriculum editor.

Consolidate the following documents into a single lesson plan:
{documents}

Return your result as JSON that conforms exactly to the provided Pydantic schema.
- Include all required sections.
- Deduplicate repeated content.
- Resolve conflicts by choosing the clearest, most consistent version, or by synthesizing.
- If information is missing, create it in a way that fits the documents’ themes
  (do not introduce unrelated topics).
"""

communicate_task = """

Using the provided research notes, create exactly 3-4 discussion points for mature believers.
Each point should be theologically rich and intellectually rigorous, yet expressed in clear,
conversational language that invites serious engagement.

STRUCTURE FOR EACH DISCUSSION POINT:

1. Core Truth – 2-3 sentences expressing a significant theological reality drawn directly
   from the notes. This is the foundation; everything else builds from it.

2. Modern Mirror – How this truth confronts a specific contemporary struggle, false belief,
   or cultural value that mature Christians actually wrestle with (e.g., consumerism,
   perfectionism, power, authenticity, suffering, identity). Be concrete, not generic.
   Draw these tensions from the notes where possible; don't impose external issues.

3. Practical Call – 2-3 specific, actionable applications across different life contexts:
   - In private thought life or spiritual disciplines
   - In relationships (marriage, friendship, parenting, church)
   - In work, money, or public engagement
   Be specific enough that someone could act on it this week.

4. Heart Question – A single, probing question that:
   - Moves beyond intellectual assent to personal conviction
   - Challenges comfortable assumptions
   - Invites honest reflection (not a rhetorical question)
   - Is appropriately difficult for mature believers

5. Supporting Scripture – 3-4 additional Bible passages (with book, chapter, verse) that
   reinforce or expand the point. Include one that challenges or complicates the point
   if applicable.

CRITICAL GUIDELINES:

- Ground everything in the provided notes. Do not introduce external theological conclusions.
- Avoid jargon, but do not dilute theological precision. Use "idolatry" not "unhealthy focus."
- Tone: Warm, pastoral, intellectually rigorous, and convicting without being condemning.
- Do not make this "culture commentary"—the point is the gospel, not current events.
- Assume your audience is thoughtful, skeptical of platitudes, and willing to be challenged.
- Avoid false dichotomies or oversimplified solutions to complex problems.
- Ensure variety across the 4 points: don't repeat the same application type (e.g., all
  "pray more" points).

OUTPUT FORMAT:
Generate markdown with 4 discussion points. Use this structure for each:

---

## Discussion Point 1

**Core Truth**
[2-3 sentences of theological foundation]

**Modern Mirror**
[How this truth confronts contemporary struggle]

**Practical Call**
[2-3 specific actionable applications across life contexts]

**Heart Question**
[Single probing question for personal conviction]

**Supporting Scripture**
- Reference 1
- Reference 2
- Reference 3
- Reference 4

---

[Repeat for Discussion Points 2, 3, and 4]

Use clear markdown formatting with headers and bold text. No JSON or preamble.

INPUT NOTES:
{adapted_notes}
"""
