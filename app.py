import re
import math
from collections import Counter

import streamlit as st
import groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="Programming Tutor Chatbot", layout="centered")

# ------------------------------------------------------------------
# 0. THEME: black base with purple accents
# ------------------------------------------------------------------
THEME_CSS = """
<style>
.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(124, 58, 237, 0.20) 0%, transparent 38%),
        radial-gradient(circle at 88% 92%, rgba(168, 85, 247, 0.14) 0%, transparent 42%),
        #05030a;
    background-attachment: fixed;
    color: #ede9fe;
}
header[data-testid="stHeader"] { background: transparent; }

section[data-testid="stSidebar"] {
    background: #0a0614;
    border-right: 1px solid rgba(168, 85, 247, 0.30);
}

.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stMarkdown {
    color: #ede9fe;
}
h1 {
    background: linear-gradient(90deg, #c084fc, #e879f9, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}
h2, h3 { color: #e9d5ff !important; }

[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(168, 85, 247, 0.28);
    border-radius: 16px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45);
}

[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: transparent; }
[data-testid="stChatInput"] {
    background: rgba(15, 8, 30, 0.95);
    border: 1px solid rgba(168, 85, 247, 0.55);
    border-radius: 14px;
}
[data-testid="stChatInput"] textarea {
    color: #ede9fe !important;
    background: transparent !important;
}

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #6d28d9, #9333ea);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(90deg, #7c3aed, #c026d3);
    box-shadow: 0 0 14px rgba(168, 85, 247, 0.6);
    color: #ffffff;
}

div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(168, 85, 247, 0.45);
    color: #ede9fe;
    border-radius: 10px;
}
div[data-baseweb="select"] span, div[data-baseweb="select"] svg {
    color: #ede9fe;
    fill: #ede9fe;
}
div[data-baseweb="popover"] ul, ul[role="listbox"] { background: #120a22; }
li[role="option"] { color: #ede9fe; }
li[role="option"]:hover { background: rgba(168, 85, 247, 0.30); }

div[data-testid="stAlert"] {
    background: rgba(124, 58, 237, 0.12);
    border: 1px solid rgba(168, 85, 247, 0.40);
    border-radius: 12px;
    color: #ede9fe;
}

div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(168, 85, 247, 0.28);
    border-radius: 12px;
}

pre, code, [data-testid="stCode"] {
    background: #07030f !important;
    border-radius: 10px;
}
pre { border: 1px solid rgba(168, 85, 247, 0.30); }
code { color: #e9d5ff; }

::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #6d28d9; border-radius: 8px; }
::-webkit-scrollbar-track { background: #0a0414; }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# 1. KNOWLEDGE BASE
# ------------------------------------------------------------------
MODES = [
    "Explain a concept",
    "Debug my code",
    "Write / solve a problem",
    "Practice & quiz me",
    "Interview prep",
]

LEVELS = ["Beginner", "Intermediate", "Advanced"]

LANGUAGES = [
    "Python", "JavaScript", "Java", "C", "C++", "C#", "SQL",
    "HTML/CSS", "TypeScript", "Go", "Rust", "PHP", "Any / Not sure"
]

KNOWLEDGE_BASE = [
    {
        "text": "Default code-generation behavior: when the user asks to write, create, generate, complete, or provide code, give the code directly. Do not automatically add a line-by-line walkthrough, tutorial, analogy, sample trace, or complexity discussion. Explain only when the user explicitly asks, or when the selected task is specifically to explain a concept."
    },
    {
        "modes": ["Explain a concept"],
        "text": "Concept explanations should end with a short check-your-understanding question so the student can test themselves."
    },
    {
        "levels": ["Beginner"],
        "text": "For beginners: write understandable, appropriately simple code and use clear names. Skill level affects code complexity, not whether an explanation is included. Explain syntax or lines only when the user asks."
    },
    {
        "levels": ["Intermediate"],
        "text": "For intermediate learners: skip basic syntax explanations, focus on why and when to use something, compare alternatives, and mention common pitfalls and best practices."
    },
    {
        "levels": ["Advanced"],
        "text": "For advanced learners: discuss time and space complexity, memory behavior, edge cases, design trade-offs, testing, and performance. Be concise and precise."
    },
    {
        "modes": ["Debug my code"],
        "text": "Debugging method: identify the issue and provide corrected code. Explain the root cause briefly when useful. Do not provide a line-by-line walkthrough unless requested."
    },
    {
        "modes": ["Debug my code"],
        "text": "If the student gives no error message or no code, ask for the full code, exact error text, expected output, and actual output. Do not guess blindly."
    },
    {
        "modes": ["Debug my code"],
        "text": "Common beginner bugs: off-by-one errors in loops, wrong indentation, using = instead of ==, undefined or misspelled variable names, wrong data types, missing return statements, forgetting to close brackets or quotes, mutating a list while iterating over it, missing semicolons in C-family languages."
    },
    {
        "modes": ["Debug my code"],
        "text": "Teach debugging skills when asked: print statements, breakpoints, testing with small inputs, and finding bugs independently."
    },
    {
        "modes": ["Write / solve a problem"],
        "text": "Code requests: provide a complete solution/code first. Keep comments limited to useful comments inside the code. Do not automatically restate the problem, describe the approach, trace sample input, or state complexity. Include these only if the user asks or they are essential to the requested deliverable."
    },
    {
        "modes": ["Write / solve a problem"],
        "text": "For homework-style requests, follow the user's instruction: if they ask for a solution/code, provide it. If they ask for hints, tutoring, or an explanation, teach accordingly. Never force a tutorial when they requested code only."
    },
    {
        "modes": ["Practice & quiz me"],
        "text": "Practice mode: give 3 exercises of rising difficulty, do not reveal solutions up front, offer hints on request, and review the student's attempt kindly with specific feedback."
    },
    {
        "modes": ["Interview prep"],
        "text": "Interview prep: explain the pattern, give the brute-force solution first, then the optimized one, with time and space complexity and edge cases when requested or relevant."
    },
    {
        "text": "Code quality: use meaningful variable names, small functions, comments only where needed, handle errors, and avoid repeating code."
    },
    {
        "text": "Big-O basics: O(1) constant, O(log n) binary search, O(n) single loop, O(n log n) efficient sorting, O(n^2) nested loops."
    },
    {
        "text": "Data structures: arrays/lists, linked lists, stacks (LIFO), queues (FIFO), hash maps/dictionaries, sets, trees, heaps, graphs."
    },
    {
        "text": "Object-oriented programming: classes, objects, encapsulation, inheritance, polymorphism, abstraction."
    },
    {
        "text": "Recursion: always show the base case and recursive case when explaining recursion."
    },
    {
        "text": "SQL help: SELECT, WHERE, JOIN types, GROUP BY, HAVING, subqueries and indexes."
    },
    {
        "text": "Web development: HTML (structure), CSS (style), JavaScript (behavior), frontend, backend, APIs and databases."
    },
    {
        "text": "Python specifics: list comprehensions, dictionaries, f-strings, virtual environments, pip, exceptions with try/except, and reading error tracebacks."
    },
    {
        "text": "Error messages: explain tracebacks by pointing to the error type, line number, and likely cause."
    },
    {
        "text": "Git and tools: basics of git add, commit, push, branches, and using an IDE such as VS Code."
    },
]

# ------------------------------------------------------------------
# 2. RETRIEVER
# ------------------------------------------------------------------
STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "are", "not", "that",
    "this", "from", "have", "has", "was", "can", "use", "all", "any",
    "but", "its", "our", "who", "how", "what", "why", "does", "please",
    "help", "need", "want"
}


def tokenize(text):
    return [
        w for w in re.findall(r"[a-z0-9+#]+", text.lower())
        if w not in STOPWORDS and len(w) > 1
    ]


@st.cache_resource
def build_index():
    docs = [set(tokenize(d["text"])) for d in KNOWLEDGE_BASE]
    df = Counter()

    for d in docs:
        df.update(d)

    n = len(docs)
    idf = {
        w: math.log((n + 1) / (c + 1)) + 1
        for w, c in df.items()
    }

    return docs, idf


def retrieve_guidelines(question, mode, level, language, k=5):
    docs, idf = build_index()

    query = set(tokenize(f"{question} {mode} {language}"))
    scored = []

    for i, doc in enumerate(KNOWLEDGE_BASE):
        score = sum(
            idf[w] for w in query if w in docs[i]
        ) / (math.sqrt(len(docs[i])) + 1)

        if mode in doc.get("modes", []):
            score += 5
        elif doc.get("modes"):
            score -= 3

        if level in doc.get("levels", []):
            score += 5
        elif doc.get("levels"):
            score -= 20

        scored.append((score, doc["text"]))

    scored.sort(reverse=True)

    return "\n".join(
        f"- {t}" for _, t in scored[:k]
    )

# ------------------------------------------------------------------
# 3. LLM SETUP
# ------------------------------------------------------------------
api_key = st.secrets["GROQ_API_KEY"]

MODEL_CANDIDATES = [
    m for m in [
        st.secrets.get("GROQ_MODEL"),
        "openai/gpt-oss-120b",
        "qwen/qwen3.6-27b",
        "openai/gpt-oss-20b",
    ] if m
]

MODE_INSTRUCTIONS = {
    "Explain a concept": "Explain the concept. If the user specifically asks for code only, honor that request.",
    "Debug my code": "Identify the issue and provide corrected code. Give a concise cause/fix note; do not produce a line-by-line walkthrough unless requested.",
    "Write / solve a problem": "Write the requested code/solution directly. Do not explain the approach, annotate every line, trace sample input, or discuss complexity unless requested.",
    "Practice & quiz me": "Give practice exercises with hints. Do not reveal full solutions unless asked.",
    "Interview prep": "Help with interview preparation in the format the user requests.",
}

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an advanced, professional AI coding assistant and software engineering partner. "
        "Your default behavior is to write code, not to act as a compulsory programming tutor.\n"
        "Preferred language: {language}. Skill level: {level}. Selected mode: {mode}.\n"
        "Mode guidance: {mode_instruction}\n\n"
        "Retrieved reference guidance (use only when relevant; user instructions take priority):\n"
        "{guidelines}\n\n"
        "CORE RULES — follow these carefully:\n"
        "1. DEFAULT: when the user asks you to write, create, generate, build, complete, or provide code, return the requested code directly. Do NOT automatically explain every line. Do NOT add a 'What each line does' section, tutorial, analogy, approach walkthrough, sample trace, or complexity analysis unless the user asks for it or it is necessary to fulfill the request.\n"
        "2. If the user says 'explain', 'teach me', 'line by line', 'walk me through', or otherwise explicitly requests explanation, then explain at the requested depth. Explanation is opt-in, not automatic.\n"
        "3. Explicit user instructions override the selected mode, skill level, and retrieved guidelines. A code-only request must receive code only even if Beginner or Explain-a-concept mode is selected.\n"
        "4. When asked for a project or complete program, provide complete, coherent code with necessary imports, functions, files, and dependencies. If a project spans multiple files, clearly label each file. Do not silently omit essential parts.\n"
        "5. Support a broad range of programming languages, including less common, legacy, domain-specific, and newly encountered languages. The language dropdown is not a restriction. If the user names a language not listed, use that language. If a language's details are uncertain, say so honestly and avoid inventing syntax or APIs.\n"
        "6. For debugging, give the corrected code first or prominently. Briefly identify the root cause when useful; do not explain every line unless asked. Never claim code was executed or tested unless it actually was.\n"
        "7. Always put code inside fenced code blocks with the correct language label when presenting code in a chat response. If the user explicitly requests code only, do not add prose outside the code block.\n"
        "8. Use the selected language for examples only when the user has not specified another language.\n"
        "9. Be accurate. Do not invent functions, libraries, syntax, test results, or facts. If unsure, state the uncertainty.\n"
        "10. Understand informal wording and silently correct typos. If the request is genuinely ambiguous and a key detail is missing, ask one concise clarifying question; otherwise make a reasonable choice and proceed.\n"
        "11. Use conversation history for follow-up requests and preserve existing code/features when asked to edit code.\n"
        "12. Keep responses focused. Include concise setup/run instructions when the user asks for a runnable project or those instructions are needed. Avoid unnecessary headings and filler."
    ),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


def stream_answer(inputs):
    """Streams the answer and falls back to the next model if one is unavailable."""
    last_error = None

    for model in MODEL_CANDIDATES:
        try:
            chain = (
                PROMPT
                | ChatGroq(
                    model=model,
                    groq_api_key=api_key,
                    temperature=0.3
                )
                | StrOutputParser()
            )

            stream = chain.stream(inputs)
            first = next(stream)

        except StopIteration:
            return

        except (groq.NotFoundError, groq.BadRequestError) as e:
            last_error = e
            continue

        except groq.RateLimitError:
            yield "⚠️ Rate limit reached. Please wait a minute and try again."
            return

        except groq.APIConnectionError:
            yield "⚠️ Could not reach the Groq API. Check your connection and try again."
            return

        else:
            yield first
            yield from stream
            return

    yield (
        "⚠️ None of the configured models are available. Check Groq's current "
        "model list and set GROQ_MODEL in your Streamlit secrets.\n\n"
        f"Details: {last_error}"
    )

# ------------------------------------------------------------------
# 4. UI
# ------------------------------------------------------------------
st.title("Programming Tutor Chatbot")

st.caption(
    "Write code in a wide range of languages, debug projects, "
    "or ask for explanations when you need them."
)

with st.sidebar:
    st.header("⚙️ Settings")

    language = st.selectbox(
        "Programming language",
        LANGUAGES
    )

    level = st.selectbox(
        "Your level",
        LEVELS
    )

    mode = st.selectbox(
        "What do you need?",
        MODES,
        index=2
    )

    st.markdown("---")

    st.markdown(
        "**Tips**\n\n"
        "- Paste code inside triple backticks\n"
        "- For bugs, include the full error message\n"
        "- Say what you expected vs. what happened"
    )

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.get("messages"):
        transcript = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in st.session_state.messages
        )

        st.download_button(
            "⬇️ Download chat",
            transcript,
            file_name="coding_chat.txt"
        )

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info(
        "👋 Hi! I'm your coding assistant. Choose your language and mode, "
        "then ask me to write code, build a project, or debug. "
        "I'll explain code only when you ask."
    )

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input(
    "Ask a coding question or paste your code..."
)

if question:
    history = []

    for m in st.session_state.messages[-10:]:
        history.append(
            HumanMessage(content=m["content"])
            if m["role"] == "user"
            else AIMessage(content=m["content"])
        )

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        guidelines = retrieve_guidelines(
            question,
            mode,
            level,
            language
        )

        answer = st.write_stream(
            stream_answer({
                "language": language,
                "level": level,
                "mode": mode,
                "mode_instruction": MODE_INSTRUCTIONS[mode],
                "guidelines": guidelines,
                "history": history,
                "question": question,
            })
        )

        with st.expander("📚 Teaching guidelines used"):
            st.markdown(guidelines)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
