
import os
import json
from typing import TypedDict, List, Literal

from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END


# ============================================================
# 1. API SETUP
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY missing. Please add it to your .env file."
    )

paper_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=8000
)


# ============================================================
# 2. PYDANTIC SCHEMAS
# ============================================================

class SectionPattern(BaseModel):
    name: str
    num_questions: int
    marks_per_question: int
    difficulty: str
    compulsory: bool


class QuestionPattern(BaseModel):
    total_questions: int
    total_marks: int
    sections: List[SectionPattern]
    question_types: List[str]
    instructions: List[str]


class Question(BaseModel):
    question_number: int
    question: str
    marks: int
    difficulty: str
    topic: str


class Section(BaseModel):
    section_name: str
    questions: List[Question]


class QuestionPaper(BaseModel):
    title: str
    subject: str
    syllabus: str
    total_marks: int
    sections: List[Section]


class ValidationResult(BaseModel):
    is_valid: bool
    marks_ok: bool
    question_count_ok: bool
    section_structure_ok: bool
    numbering_ok: bool
    issues: List[str] = Field(default_factory=list)


# ============================================================
# 3. SHARED LANGGRAPH STATE
# ============================================================

class PaperState(TypedDict, total=False):

    user_query: str
    subject: str
    syllabus: str

    pattern: QuestionPattern
    paper: QuestionPaper
    validation: ValidationResult

    retry_count: int
    max_retries: int

    result: dict


# ============================================================
# 4. AGENT 1 - PATTERN AGENT
# ============================================================

pattern_prompt = ChatPromptTemplate.from_messages([

    ("system", """
You are an expert Question Paper Pattern Analyzer.

Convert the user's requirements into a structured examination pattern.

Rules:

1. Do not generate actual questions.
2. Preserve total marks and total question count.
3. Calculate marks correctly.
4. Sum of section question counts must equal total_questions.
5. Each section uses the specified marks per question.
6. Sum of section marks must equal total_marks.
7. Preserve section difficulty and compulsory rules.
8. Include question types and exam instructions.
9. If requirements are inconsistent, create the closest
   mathematically valid pattern and explain in instructions.
"""),

    ("human", """
USER REQUIREMENTS:

{user_query}

Create the structured question paper pattern.
""")
])


pattern_llm = paper_llm.with_structured_output(
    QuestionPattern,
    method="json_schema"
)


def pattern_agent(state: PaperState) -> PaperState:

    print("\n[Pattern Agent] Creating examination pattern...")

    pattern = pattern_llm.invoke(
        pattern_prompt.format_messages(
            user_query=state["user_query"]
        )
    )

    if pattern is None:
        raise RuntimeError("Pattern Agent failed.")

    question_count = sum(
        section.num_questions
        for section in pattern.sections
    )

    total_marks = sum(
        section.num_questions * section.marks_per_question
        for section in pattern.sections
    )

    if question_count != pattern.total_questions:
        raise ValueError(
            f"Pattern question count mismatch: "
            f"{question_count} != {pattern.total_questions}"
        )

    if total_marks != pattern.total_marks:
        raise ValueError(
            f"Pattern marks mismatch: "
            f"{total_marks} != {pattern.total_marks}"
        )

    print("[Pattern Agent] Pattern created successfully.")

    return {
        "pattern": pattern,
        "retry_count": 0,
        "max_retries": state.get("max_retries", 2)
    }


# ============================================================
# 5. AGENT 2 - QUESTION GENERATOR AGENT
# ============================================================

paper_prompt = ChatPromptTemplate.from_messages([

    ("system", """
You are an expert University Examination Question Paper Generator.

Generate a complete question paper following the provided pattern.

STRICT RULES:

1. Follow the exact number of sections.
2. Follow the exact number of questions in each section.
3. Every question must have the exact specified marks.
4. Follow the difficulty of each section.
5. Use ONLY the provided syllabus.
6. Do not generate questions outside the syllabus.
7. Avoid duplicate and near-duplicate questions.
8. Every question must have a meaningful topic.
9. Question numbering must be continuous from 1.
10. Generate clear, academically appropriate questions.
11. Include conceptual, application-based and analytical
    questions as requested.
12. Do not add extra questions.
13. Keep section names exactly as specified.
14. Return the complete question paper.
"""),

    ("human", """
EXAMINATION PATTERN:

{pattern}

SUBJECT:

{subject}

SYLLABUS:

{syllabus}

Generate the complete question paper.
""")
])


question_llm = paper_llm.with_structured_output(
    QuestionPaper,
    method="json_schema"
)


def question_generator_agent(state: PaperState) -> PaperState:

    print("\n[Question Generator Agent] Generating questions...")

    paper = question_llm.invoke(
        paper_prompt.format_messages(
            pattern=state["pattern"].model_dump_json(indent=2),
            subject=state["subject"],
            syllabus=state["syllabus"]
        )
    )

    if paper is None:
        raise RuntimeError("Question Generator Agent failed.")

    print("[Question Generator Agent] Paper generated.")

    return {"paper": paper}


# ============================================================
# 6. AGENT 3 - DUPLICATE / QUALITY AGENT
# ============================================================

quality_prompt = ChatPromptTemplate.from_messages([

    ("system", """
You are an expert Question Paper Quality Controller.

Review the complete question paper.

Find:

1. Exact duplicate questions.
2. Near-duplicate questions.
3. Questions testing the same learning objective.
4. Ambiguous or poorly worded questions.
5. Questions outside the provided syllabus.

Rewrite only problematic questions.

STRICTLY DO NOT CHANGE:

- Number of questions.
- Question numbering.
- Marks.
- Section structure.
- Section difficulty.
- Subject.
- Total marks.
- Syllabus boundaries.

Return the complete corrected question paper.
"""),

    ("human", """
ORIGINAL PATTERN:

{pattern}

SUBJECT:

{subject}

SYLLABUS:

{syllabus}

QUESTION PAPER:

{paper}
""")
])


quality_llm = paper_llm.with_structured_output(
    QuestionPaper,
    method="json_schema"
)


def quality_agent(state: PaperState) -> PaperState:

    print("\n[Quality Agent] Checking duplicates and quality...")

    try:

        corrected_paper = quality_llm.invoke(
            quality_prompt.format_messages(
                pattern=state["pattern"].model_dump_json(indent=2),
                subject=state["subject"],
                syllabus=state["syllabus"],
                paper=state["paper"].model_dump_json(indent=2)
            )
        )

        if corrected_paper is not None:

            print("[Quality Agent] Quality check completed.")

            return {"paper": corrected_paper}

    except Exception as e:

        print("[Quality Agent] Check failed:", str(e))
        print("[Quality Agent] Keeping previous paper.")

    return {}


# ============================================================
# 7. NODE 4 - DETERMINISTIC VALIDATION
# ============================================================

def validate_paper(state: PaperState) -> PaperState:

    print("\n[Validation Node] Validating question paper...")

    pattern = state["pattern"]
    paper = state["paper"]

    issues = []

    # Total marks
    actual_marks = sum(
        q.marks
        for section in paper.sections
        for q in section.questions
    )

    marks_ok = actual_marks == pattern.total_marks

    if not marks_ok:

        issues.append(
            f"Expected {pattern.total_marks} marks, "
            f"but received {actual_marks}."
        )

    # Question count
    actual_count = sum(
        len(section.questions)
        for section in paper.sections
    )

    question_count_ok = (
        actual_count == pattern.total_questions
    )

    if not question_count_ok:

        issues.append(
            f"Expected {pattern.total_questions} questions, "
            f"but received {actual_count}."
        )

    # Section structure
    section_structure_ok = (
        len(paper.sections) == len(pattern.sections)
    )

    if section_structure_ok:

        for actual, expected in zip(
            paper.sections,
            pattern.sections
        ):

            if actual.section_name != expected.name:
                section_structure_ok = False

            if len(actual.questions) != expected.num_questions:
                section_structure_ok = False

            for q in actual.questions:

                if q.marks != expected.marks_per_question:
                    section_structure_ok = False

        if not section_structure_ok:

            issues.append(
                "Section names, question counts or "
                "marks per question do not match the pattern."
            )

    else:

        issues.append(
            "Number of sections does not match the pattern."
        )

    # Continuous numbering
    actual_numbers = [
        q.question_number
        for section in paper.sections
        for q in section.questions
    ]

    expected_numbers = list(range(1, actual_count + 1))

    numbering_ok = actual_numbers == expected_numbers

    if not numbering_ok:

        issues.append(
            "Question numbering is not continuous."
        )

    # Paper metadata
    subject_ok = paper.subject == state["subject"]

    syllabus_ok = (
        paper.syllabus.strip() == state["syllabus"].strip()
    )

    metadata_marks_ok = (
        paper.total_marks == pattern.total_marks
    )

    if not subject_ok:
        issues.append("Paper subject does not match requested subject.")

    if not syllabus_ok:
        issues.append("Paper syllabus does not match requested syllabus.")

    if not metadata_marks_ok:
        issues.append("Paper metadata has incorrect total marks.")

    # Final validation
    is_valid = (
        marks_ok
        and question_count_ok
        and section_structure_ok
        and numbering_ok
        and subject_ok
        and syllabus_ok
        and metadata_marks_ok
    )

    validation = ValidationResult(

        is_valid=is_valid,

        marks_ok=marks_ok,

        question_count_ok=question_count_ok,

        section_structure_ok=section_structure_ok,

        numbering_ok=numbering_ok,

        issues=issues
    )

    print("\n========== VALIDATION REPORT ==========")

    print("Marks OK:", marks_ok)
    print("Question Count OK:", question_count_ok)
    print("Section Structure OK:", section_structure_ok)
    print("Numbering OK:", numbering_ok)

    print(
        "Final Status:",
        "VALID" if is_valid else "INVALID"
    )

    for issue in issues:
        print("ISSUE:", issue)

    print("=======================================")

    return {"validation": validation}


# ============================================================
# 8. AGENT 5 - REPAIR AGENT
# ============================================================

repair_prompt = ChatPromptTemplate.from_messages([

    ("system", """
You are an expert Question Paper Repair Agent.

Your responsibility is to repair an invalid question paper.

Use the original examination pattern as the source of truth.

Repair:

1. Incorrect total marks.
2. Incorrect question count.
3. Incorrect section structure.
4. Incorrect marks per question.
5. Incorrect question numbering.
6. Incorrect subject metadata.
7. Incorrect syllabus metadata.
8. Missing or invalid questions.

RULES:

- Match the original pattern exactly.
- Preserve valid questions wherever possible.
- Do not introduce new sections.
- Use only the provided syllabus.
- Keep questions academically meaningful.
- Ensure continuous numbering.
- Return the entire corrected question paper.
"""),

    ("human", """
PATTERN:

{pattern}

SUBJECT:

{subject}

SYLLABUS:

{syllabus}

CURRENT PAPER:

{paper}

VALIDATION ISSUES:

{issues}

Repair the question paper.
""")
])


repair_llm = paper_llm.with_structured_output(
    QuestionPaper,
    method="json_schema"
)


def repair_agent(state: PaperState) -> PaperState:

    retry_count = state.get("retry_count", 0) + 1

    print(
        f"\n[Repair Agent] Repair attempt {retry_count}..."
    )

    repaired_paper = repair_llm.invoke(
        repair_prompt.format_messages(
            pattern=state["pattern"].model_dump_json(indent=2),
            subject=state["subject"],
            syllabus=state["syllabus"],
            paper=state["paper"].model_dump_json(indent=2),
            issues="\n".join(state["validation"].issues)
        )
    )

    if repaired_paper is None:
        raise RuntimeError("Repair Agent failed.")

    print("[Repair Agent] Repair completed.")

    return {
        "paper": repaired_paper,
        "retry_count": retry_count
    }


# ============================================================
# 9. AGENT 6 - FINALIZE AGENT
# ============================================================

def finalize_agent(state: PaperState) -> PaperState:

    print("\n[Finalize Agent] Preparing final output...")

    result = {

        "pattern": state["pattern"].model_dump(),

        "question_paper": state["paper"].model_dump(),

        "validation": state["validation"].model_dump(),

        "retry_count": state.get("retry_count", 0)
    }

    print("[Finalize Agent] Final output ready.")

    return {"result": result}


# ============================================================
# 10. CONDITIONAL ROUTING
# ============================================================

def route_after_validation(
    state: PaperState
) -> Literal["finalize", "repair"]:

    validation = state["validation"]

    if validation.is_valid:
        return "finalize"

    if (
        state.get("retry_count", 0)
        >= state.get("max_retries", 2)
    ):

        print("\nMaximum retries reached.")

        print(
            "Returning best available paper "
            "with validation report."
        )

        return "finalize"

    return "repair"


# ============================================================
# 11. BUILD LANGGRAPH
# ============================================================

builder = StateGraph(PaperState)

builder.add_node("pattern_agent", pattern_agent)

builder.add_node(
    "question_generator_agent",
    question_generator_agent
)

builder.add_node("quality_agent", quality_agent)

builder.add_node("validate_paper", validate_paper)

builder.add_node("repair_agent", repair_agent)

builder.add_node("finalize_agent", finalize_agent)


# Main workflow
builder.add_edge(START, "pattern_agent")

builder.add_edge(
    "pattern_agent",
    "question_generator_agent"
)

builder.add_edge(
    "question_generator_agent",
    "quality_agent"
)

builder.add_edge(
    "quality_agent",
    "validate_paper"
)


# Conditional routing
builder.add_conditional_edges(
    "validate_paper",
    route_after_validation,
    {
        "finalize": "finalize_agent",
        "repair": "repair_agent"
    }
)


# Repair loop
builder.add_edge(
    "repair_agent",
    "quality_agent"
)


# End
builder.add_edge("finalize_agent", END)


# Compile graph
question_paper_graph = builder.compile()

print("\nLangGraph Question Paper Generator Ready!")


# ============================================================
# 12. USER INPUT - DEMO
# ============================================================

user_query = """
Create a B.Tech Computer Science question paper.

Total marks: 55

There should be 3 sections.

Section A:
10 questions of 1 mark each.
All questions compulsory.
Easy difficulty.

Section B:
5 questions of 4 marks each.
Medium difficulty.

Section C:
5 questions of 5 marks each.
Medium to hard difficulty.

Include a balanced mixture of:
- Conceptual questions
- Application-based questions
- Analytical questions

Maintain good difficulty progression.
"""

subject = "Data Structures"

syllabus = """
Unit 1:
Introduction to Data Structures, Arrays, Linked Lists.

Unit 2:
Stacks and Queues.

Unit 3:
Trees and Binary Search Trees.

Unit 4:
Graphs, BFS and DFS.

Unit 5:
Sorting and Searching, Binary Search,
Merge Sort and Quick Sort.
"""


# ============================================================
# 13. PRINT FINAL QUESTION PAPER
# ============================================================

def print_question_paper(result: dict):

    paper = result["question_paper"]

    print("\n" + "=" * 75)

    print(paper["title"].upper())

    print("=" * 75)

    print("Subject:", paper["subject"])

    print("Total Marks:", paper["total_marks"])

    print("Syllabus:", paper["syllabus"])

    for section in paper["sections"]:

        print("\n" + "-" * 75)

        print(section["section_name"])

        print("-" * 75)

        for q in section["questions"]:

            print(
                f"\nQ{q['question_number']}. {q['question']}"
            )

            print(
                f"Marks: {q['marks']} | "
                f"Difficulty: {q['difficulty']} | "
                f"Topic: {q['topic']}"
            )

    print("\n" + "=" * 75)

    print("END OF QUESTION PAPER")

    print("=" * 75)

    print(
        "\nValidation:",
        result["validation"]["is_valid"]
    )

    print(
        "Validation Issues:",
        result["validation"]["issues"]
    )

    print(
        "Retries Used:",
        result["retry_count"]
    )


# ============================================================
# 14. EXECUTE GRAPH - STANDALONE MODE ONLY
# ============================================================

if __name__ == "__main__":

    initial_state: PaperState = {

        "user_query": user_query,

        "subject": subject,

        "syllabus": syllabus,

        "max_retries": 2
    }

    print("\nStarting Question Paper Generation...\n")

    try:

        final_state = question_paper_graph.invoke(
            initial_state
        )

        result = final_state["result"]

        print("\nQuestion Paper Generation Completed!")

        # Print final paper
        print_question_paper(result)

        # Save JSON output
        with open(
            "question_paper_output.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                result,
                f,
                indent=4,
                ensure_ascii=False
            )

        print("\nSaved: question_paper_output.json")

        # Graph visualization
        try:

            print("\nLangGraph Workflow:")

            print(
                question_paper_graph
                .get_graph()
                .draw_mermaid()
            )

        except Exception as e:

            print(
                "Graph visualization unavailable:",
                str(e)
            )

    except Exception as e:

        print("\nQuestion Paper Generation Failed!")

        print("Error:", str(e))
