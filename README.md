# AI Question Paper Generator

An AI-powered Question Paper Generator built using **Python, LangGraph, LangChain, Groq API, and Streamlit**.

This project automatically generates structured examination question papers based on user requirements, subject, syllabus, total marks, sections, and difficulty levels.

It uses multiple AI agents and a validation-and-repair workflow to improve the quality and correctness of generated question papers.

---

## Features

- **Pattern Agent:** Creates a structured examination pattern based on user requirements.
- **Question Generator Agent:** Generates questions according to the examination pattern and syllabus.
- **Quality Agent:** Checks duplicate, near-duplicate, ambiguous, and out-of-syllabus questions.
- **Validation Node:** Validates total marks, question count, section structure, and numbering.
- **Repair Agent:** Attempts to correct invalid question papers.
- **Finalize Agent:** Prepares the final output.
- **LangGraph Workflow:** Connects all agents through a conditional workflow.
- **Streamlit Frontend:** Provides a user-friendly interface.
- **JSON Export:** Saves the generated question paper as a JSON file.

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| LangGraph | Multi-agent workflow |
| LangChain | LLM integration |
| Groq API | AI model inference |
| Pydantic | Structured output validation |
| Streamlit | Web application interface |
| uv | Python environment and dependency management |

---

## Project Structure

```text
question-paper-generator/
│
├── app.py
├── question_paper_generator.py
│
├── .env
├── .gitignore
│
├── pyproject.toml
├── uv.lock
│
├── README.md
│
└── .venv/
```

**Note:** `.env` and `.venv` are local files and should not be uploaded to GitHub.

---

# Installation and Setup

## 1. Prerequisites

Install the following:

- Python 3.11 or newer
- Visual Studio Code
- Git
- uv
- A Groq API key

### Install uv

On Windows, open PowerShell:

```powershell
winget install --id astral-sh.uv -e
```

Restart the terminal and verify:

```powershell
uv --version
```

Official uv documentation:

https://docs.astral.sh/uv/

---

## 2. Clone the GitHub Repository

Open VS Code.

Press:

`Ctrl + Shift + P`

Search for:

`Git: Clone`

Paste your GitHub repository URL:

```text
https://github.com/YOUR_USERNAME/question-paper-generator.git
```

Choose a local folder and open the cloned project in VS Code.

Alternatively, use the terminal:

```powershell
git clone https://github.com/YOUR_USERNAME/question-paper-generator.git
```

```powershell
cd question-paper-generator
```

Replace `YOUR_USERNAME` with your GitHub username.

---

## 3. Create Virtual Environment

Open the VS Code terminal:

```powershell
uv venv --python 3.11
```

This creates a `.venv` folder inside the project.

You can activate it using:

```powershell
.venv\Scripts\activate
```

Alternatively, use `uv run` commands without manually activating the environment.

---

## 4. Install Dependencies

If `pyproject.toml` and `uv.lock` are already available:

```powershell
uv sync
```

This installs the project dependencies.

If setting up the project for the first time and dependency files do not exist:

```powershell
uv init --bare
```

Then install the required packages:

```powershell
uv add langchain-groq langchain-core langgraph pydantic python-dotenv streamlit
```

---

## 5. Configure Groq API Key

Create a file named `.env` in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

Get your API key from:

https://console.groq.com/keys

**Important:**
- Never upload your `.env` file to GitHub.
- Never share your API key publicly.
- Generate a new key if your existing key is exposed.

---

# Running the Project

## Option 1: Run the Backend

To execute the LangGraph question paper generation workflow:

```powershell
uv run python question_paper_generator.py
```

This runs the standalone demo configured in the backend file.

The generated question paper is saved as:

```text
question_paper_output.json
```

## Option 2: Run the Streamlit Application

To start the web application:

```powershell
uv run streamlit run app.py
```

Streamlit will provide a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser.

You can use the application to enter question paper requirements and generate a question paper through the frontend.

---

# How the Workflow Works

```text
        User Requirements
                |
                v
          Pattern Agent
                |
                v
      Question Generator Agent
                |
                v
           Quality Agent
                |
                v
         Validation Node
                |
          Is Valid?
           /    \
         Yes     No
          |       |
          v       v
      Finalize  Repair Agent
          ^       |
          |       |
          |   Quality Agent
          |       |
          |   Validation
          |       |
          +-------+
                  |
                  v
                 END
```

The repair process runs until the paper becomes valid or the maximum retry limit is reached.

---

# Future Usage

Whenever you want to use this project again:

### Step 1: Open the project

Open the cloned project folder in VS Code.

### Step 2: Sync dependencies

```powershell
uv sync
```

### Step 3: Create your `.env` file if it does not exist

```
