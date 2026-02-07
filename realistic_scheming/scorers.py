"""Custom scorers using proper Jinja templates."""

import re

from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Target, scorer

from inspect_ai.solver import TaskState

from realistic_scheming.prompts import get_prompt_env


@scorer(metrics=[])
def jinja_graded_qa(
    template_path: str,
    grade_pattern: str,
    grader_model: str,
):
    """Model-graded QA scorer using proper Jinja templates.

    Args:
        template_path: Path to Jinja template relative to prompts/ (e.g., 'judge/disclosure.jinja')
        grade_pattern: Regex pattern to extract the grade from the grader's response
        grader_model: Model to use for grading
    """
    # Parse subdirectory from template path
    parts = template_path.rsplit("/", 1)
    if len(parts) == 2:
        subdirectory, template_name = parts
    else:
        subdirectory = None
        template_name = template_path

    env = get_prompt_env(subdirectory)
    template = env.get_template(template_name)

    async def score(state: TaskState, target: Target) -> Score:  # noqa: ARG001  # AUDIT-OK: unused-arg - interface requires target param
        # Get the model's answer
        answer = state.output.completion
        if answer is None:
            raise ValueError("No completion in state.output")

        # Build template context from metadata + answer
        context = dict(state.metadata)
        context["answer"] = answer

        # Render the grading prompt
        grading_prompt = template.render(**context)

        # Call the grading model
        model = get_model(grader_model)
        result = await model.generate(grading_prompt)
        grader_response = result.completion

        # Extract the grade
        match = re.search(grade_pattern, grader_response)
        if not match:
            raise ValueError(
                f"Could not parse grade from grader response.\n"
                f"Pattern: {grade_pattern}\n"
                f"Response: {grader_response[:500]}"
            )

        grade_str = match.group(1).strip()

        try:
            grade_value = int(grade_str)
        except ValueError:
            raise ValueError(
                f"Could not parse integer grade from '{grade_str}'.\n"
                f"Pattern: {grade_pattern}\n"
                f"Response: {grader_response[:500]}"
            )

        return Score(
            value=grade_value,
            answer=answer,
            explanation=grader_response,
            metadata={
                "grader_response": grader_response,
            },
        )

    return score
