
# from dotenv import load_dotenv
# from google import genai
# import os

# load_dotenv()

# client = genai.Client(
#     api_key=os.getenv("GEMINI_API_KEY")
# )

# history = []

# while True:
#     query = input("Enter your query: ")

#     # Exit condition
#     if query.lower() == "exit":
#         print("Goodbye!")
#         break

#     # Store user message
#     history.append({
#         "role": "user",
#         "content": query
#     })

#     # Generate response
#     response = client.models.generate_content(
#         model="gemini-2.5-flash",
#         contents=query
#     )

#     # Store Gemini response
#     history.append({
#         "role": "assistant",
#         "content": response.text
#     })

#     print("\nGemini:", response.text)
#     print()

# print(history)



import streamlit as st
import json
import os
from dotenv import load_dotenv

from question_paper_generator import question_paper_graph


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

load_dotenv()

st.set_page_config(
    page_title="AI Question Paper Generator",
    page_icon="📝",
    layout="wide"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>
.main-title {
    font-size: 35px;
    font-weight: 750;
    color: #4F46E5;
}
.subtitle {
    font-size: 16px;
    color: gray;
}
.paper-box {
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dddddd;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "result" not in st.session_state:
    st.session_state.result = None


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("⚙️ Paper Settings")

    st.markdown("---")

    subject = st.text_input(
        "Subject",
        placeholder="e.g. Data Structures"
    )

    syllabus = st.text_area(
        "Enter Complete Syllabus",
        height=220,
        placeholder="Enter your syllabus unit-wise..."
    )

    total_marks = st.number_input(
        "Total Marks",
        min_value=1,
        max_value=500,
        value=100
    )

    max_retries = st.slider(
        "Maximum Repair Attempts",
        min_value=0,
        max_value=5,
        value=2
    )

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.result = None

        st.rerun()

    st.caption("Powered by LangGraph + Groq + Streamlit")


# ==================================================
# 5. MAIN HEADER
# ==================================================

st.markdown(
    '<div class="main-title">AI Question Paper Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Multi-Agent AI chatbot for intelligent examination paper generation.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==================================================
# 6. WELCOME MESSAGE
# ==================================================

if not st.session_state.messages:

    with st.chat_message("assistant"):

        st.markdown("""
        Hello! Welcome to AI Question Paper Generator.

        I can help you generate structured examination papers.

        **How to use:**

        1. Enter your subject in the sidebar.
        2. Enter your complete syllabus.
        3. Set total marks.
        4. Describe your required paper pattern below.

        **Example:**

        Create a B.Tech Computer Science paper of 55 marks.

        - Section A: 10 questions of 1 mark.
        - Section B: 5 questions of 4 marks.
        - Section C: 5 questions of 5 marks.

        Include conceptual, application-based and analytical questions.
        """)


# ==================================================
# 7. DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==================================================
# 8. QUESTION PAPER DISPLAY FUNCTION
# ==================================================

def display_question_paper(result):

    paper = result["question_paper"]

    st.markdown("---")

    st.header("📄 Generated Question Paper")

    st.markdown(f"### {paper['title']}")

    col1, col2 = st.columns(2)

    col1.metric("Subject", paper["subject"])

    col2.metric("Total Marks", paper["total_marks"])

    for section in paper["sections"]:

        st.markdown(
            f"### {section['section_name']}"
        )

        for q in section["questions"]:

            st.markdown(
                f"**Q{q['question_number']}. {q['question']}**"
            )

            st.caption(
                f"Marks: {q['marks']} | "
                f"Difficulty: {q['difficulty']} | "
                f"Topic: {q['topic']}"
            )

    # Validation report
    validation = result["validation"]

    st.markdown("---")

    st.subheader("Quality & Validation Report")

    if validation["is_valid"]:
        st.success("Question Paper Successfully Validated!")

    else:
        st.warning(
            "Paper generated, but some validation issues remain."
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Marks Check",
        "Passed" if validation["marks_ok"] else "Failed"
    )

    c2.metric(
        "Question Count",
        "Passed" if validation["question_count_ok"] else "Failed"
    )

    c3.metric(
        "Section Structure",
        "Passed" if validation["section_structure_ok"] else "Failed"
    )

    if validation["issues"]:

        st.write("Validation Issues:")

        for issue in validation["issues"]:
            st.write("- " + issue)

    st.info(
        f"Repair attempts used: {result['retry_count']}"
    )

    # JSON download
    json_data = json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )

    st.download_button(
        label="⬇️ Download Question Paper (JSON)",
        data=json_data,
        file_name="question_paper.json",
        mime="application/json",
        use_container_width=True
    )

    # Text download
    text_data = f"""
{paper['title']}

Subject: {paper['subject']}
Total Marks: {paper['total_marks']}

"""

    for section in paper["sections"]:

        text_data += f"\n{section['section_name']}\n\n"

        for q in section["questions"]:

            text_data += (
                f"Q{q['question_number']}. {q['question']}\n"
                f"Marks: {q['marks']}\n\n"
            )

    st.download_button(
        label="⬇️ Download Question Paper (TXT)",
        data=text_data,
        file_name="question_paper.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==================================================
# 9. SHOW LATEST RESULT
# ==================================================

if st.session_state.result is not None:

    display_question_paper(
        st.session_state.result
    )


# ==================================================
# 10. CHAT INPUT
# ==================================================

user_input = st.chat_input(
    "Describe your question paper requirements..."
)


if user_input:

    if not subject.strip():

        st.error("Please enter your subject in the sidebar.")

    elif not syllabus.strip():

        st.error("Please enter your syllabus in the sidebar.")

    elif not os.getenv("GROQ_API_KEY"):

        st.error("GROQ_API_KEY is missing. Check your .env file.")

    else:

        # Display user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        with st.chat_message("user"):
            st.markdown(user_input)

        # Execute LangGraph
        with st.chat_message("assistant"):

            with st.spinner(
                "AI Agents are generating your question paper..."
            ):

                try:

                    initial_state = {

                        "user_query": (
                            user_input
                            + f"\nTotal marks required: {total_marks}"
                        ),

                        "subject": subject,

                        "syllabus": syllabus,

                        "max_retries": max_retries
                    }

                    final_state = question_paper_graph.invoke(
                        initial_state
                    )

                    result = final_state["result"]

                    st.session_state.result = result

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": (
                            "Your question paper has been generated. "
                            "See the paper and validation report below."
                        )
                    })

                    st.success("Question Paper Generated Successfully!")

                    display_question_paper(result)

                except Exception as e:

                    error_message = f"Generation failed: {str(e)}"

                    st.error(error_message)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_message
                    })
