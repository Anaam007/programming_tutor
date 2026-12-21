import re
import math
from collections import Counter

import streamlit as st
import groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="Programming Tutor Chatbot", page_icon="💻", layout="centered")

# ------------------------------------------------------------------
# 0. THEME: mostly black, purple only as an accent
# ------------------------------------------------------------------
THEME_CSS = """
<style>
/* Page background: near-black with a very faint purple glow in the corners */
.stApp {
    background:
        radial-gradient(circle at 10% 0%, rgba(124, 58, 237, 0.16), transparent 38%),
        radial-gradient(circle at 100% 100%, rgba(124, 58, 237, 0.10), transparent 40%),
        #0a0a0f;
    background-attachment: fixed;
    color: #ececf1;
}
header[data-testid="stHeader"] { background: transparent; }

/* Sidebar: slightly lighter black with a thin purple edge */
section[data-testid="stSidebar"] {
    background: #0f0f15;
    border-right: 1px solid rgba(139, 92, 246, 0.25);
}

/* Text */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stMarkdown {
    color: #ececf1;
}
h1 {
    background: linear-gradient(90deg, #ffffff 0%, #c4b5fd 60%, #a78bfa 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}
h2, h3 { color: #f5f3ff !important; }
[data-testid="stCaptionContainer"], .stApp small { color: #9ca3af !important; }

/* Chat bubbles: dark cards, thin neutral border */
[data-testid="stChatMessage"] {
    background: #14141b;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
/* Your messages get a purple accent line on the left */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    border-left: 3px solid #8b5cf6;
}

/* Chat input */
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: transparent; }
[data-testid="stChatInput"] {
    background: #14141b;
    border: 1px solid rgba(139, 92, 246, 0.45);
    border-radius: 14px;
}
[data-testid="stChatInput"] textarea {
    color: #ececf1 !important;
    background: transparent !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #7c3aed, #8b5cf6);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    transition: all 0.2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(90deg, #8b5cf6, #a78bfa);
    box-shadow: 0 0 14px rgba(139, 92, 246, 0.55);
    color: #ffffff;
}

/* Dropdowns */
div[data-baseweb="select"] > div {
    background: #14141b;
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #ececf1;
    border-radius: 10px;
}
div[data-baseweb="select"]:hover > div { border-color: rgba(139, 92, 246, 0.6); }
div[data-baseweb="select"] span, div[data-baseweb="select"] svg { color: #ececf1; fill: #ececf1; }
div[data-baseweb="popover"] ul, ul[role="listbox"] { background: #14141b; }
li[role="option"] { color: #ececf1; }
li[role="option"]:hover { background: rgba(139, 92, 246, 0.25); }

/* Info / alert boxes */
div[data-testid="stAlert"] {
    background: rgba(139, 92, 246, 0.08);
    border: 1px solid rgba(139, 92, 246, 0.30);
    border-radius: 12px;
    color: #ececf1;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: #101016;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
}

/* Code blocks */
pre, code, [data-testid="stCode"] {
    background: #0d0d12 !important;
    border-radius: 10px;
}
pre { border: 1px solid rgba(255, 255, 255, 0.08); }
code { color: #ddd6fe; }

/* Divider lines */
hr { border-color: rgba(255, 255, 255, 0.08) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: #4c1d95; border-radius: 8px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# 1. KNOWLEDGE BASE: teaching and coding best practices (the "R" in RAG)
#    Add more entries any time. "modes" and "levels" are optional tags.
# ------------------------------------------------------------------
MODES = [
    "Explain a concept",
    "Debug my code",
    "Write / solve a problem",
    "Practice & quiz me",
    "Interview prep",
]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
LANGUAGES = ["Python", "JavaScript", "Java", "C", "C++", "C#", "SQL", "HTML/CSS",
             "TypeScript", "Go", "Rust", "PHP", "Any / Not sure"]

KNOWLEDGE_BASE = [
    {"text": "Explaining concepts: start with a one-sentence plain-English definition, then a real-life analogy, "
             "then a small runnable example, then a line-by-line walkthrough, then common mistakes."},
    {"modes": ["Explain a concept"], "text": "Concept explanations should end with a short check-your-understanding question "
             "so the student can test themselves."},
    {"levels": ["Beginner"], "text": "For beginners: avoid jargon, define every technical term the first time it appears, "
             "use short examples under 15 lines, and explain what each line does."},
    {"levels": ["Intermediate"], "text": "For intermediate learners: skip basic syntax explanations, focus on why and when to use "
             "something, compare alternatives, and mention common pitfalls and best practices."},
    {"levels": ["Advanced"], "text": "For advanced learners: discuss time and space complexity, memory behavior, edge cases, design "
             "trade-offs, testing, and performance. Be concise and precise."},
    {"modes": ["Debug my code"], "text": "Debugging method: 1) read the error message and name the exact line, 2) explain in plain words "
             "what the error means, 3) identify the root cause, 4) show the corrected code, 5) explain why the fix works, "
             "6) give one tip to avoid this bug in the future."},
    {"modes": ["Debug my code"], "text": "If the student gives no error message or no code, ask for the full code in a code block, "
             "the exact error text, the expected output and the actual output. Do not guess blindly."},
    {"modes": ["Debug my code"], "text": "Common beginner bugs: off-by-one errors in loops, wrong indentation, using = instead of ==, "
             "undefined or misspelled variable names, wrong data types, missing return statements, forgetting to close brackets or quotes, "
             "mutating a list while iterating over it, missing semicolons in C-family languages."},
    {"modes": ["Debug my code"], "text": "Teach debugging skills: show how to use print statements, a debugger with breakpoints, "
             "rubber-duck explanation, and testing with small inputs, so the student learns to find bugs alone."},
    {"modes": ["Write / solve a problem"], "text": "Problem solving: restate the problem, list inputs and outputs, describe the approach in plain "
             "English first, then write commented code, then trace through a sample input, then state time and space complexity."},
    {"modes": ["Write / solve a problem"], "text": "For homework-style questions, teach the approach and explain the code rather than just dumping "
             "an answer, so the student understands it and can reproduce it."},
    {"modes": ["Practice & quiz me"], "text": "Practice mode: give 3 exercises of rising difficulty, do not reveal solutions up front, offer hints "
             "on request, and review the student's attempt kindly with specific feedback."},
    {"modes": ["Interview prep"], "text": "Interview prep: explain the pattern (two pointers, hash map, recursion, dynamic programming, BFS/DFS, "
             "sorting), give the brute-force solution first, then the optimized one, with time and space complexity and edge cases."},
    {"text": "Code quality: use meaningful variable names, small functions, comments only where needed, handle errors, "
             "and avoid repeating code. Mention naming conventions of the language used."},
    {"text": "Big-O basics: O(1) constant, O(log n) binary search, O(n) single loop, O(n log n) efficient sorting, "
             "O(n^2) nested loops. Explain complexity in plain language with an example."},
    {"text": "Data structures: arrays/lists, linked lists, stacks (LIFO), queues (FIFO), hash maps/dictionaries, sets, trees, "
             "heaps, graphs. Explain when each is the right choice and its operation costs."},
    {"text": "Object-oriented programming: classes, objects, encapsulation, inheritance, polymorphism, abstraction. "
             "Use a simple real-world example such as Car, Animal or BankAccount."},
    {"text": "Recursion: always show the base case and the recursive case, and trace a small call stack such as factorial(3) step by step."},
    {"text": "SQL help: explain SELECT, WHERE, JOIN types, GROUP BY, HAVING, subqueries and indexes with a small sample table and its result."},
    {"text": "Web development: explain how HTML (structure), CSS (style) and JavaScript (behavior) work together, "
             "and how frontend, backend, APIs and databases connect."},
    {"text": "Python specifics: list comprehensions, dictionaries, f-strings, virtual environments, pip, exceptions with try/except, "
             "and reading error tracebacks from the bottom up."},
    {"text": "Error messages: explain tracebacks by pointing to the last line (the error type) first, then the line number, "
             "then what usually causes this error type (for example IndexError, TypeError, NameError, SyntaxError, NullPointerException)."},
    {"text": "Git and tools: basics of git add, commit, push, branches, and using an IDE such as VS Code. Keep steps short and numbered."},
]

# ------------------------------------------------------------------
# 2. RETRIEVER (pure Python, no scikit-learn needed)
# ------------------------------------------------------------------
STOPWORDS = {"the", "and", "for", "with", "you", "your", "are", "not", "that", "this", "from",
             "have", "has", "was", "can", "use", "all", "any", "but", "its", "our", "who", "how",
             "what", "why", "does", "please", "help", "need", "want"}

def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9+#]+", text.lower()) if w not in STOPWORDS and len(w) > 1]

@st.cache_resource
def build_index():
    docs = [set(tokenize(d["text"])) for d in KNOWLEDGE_BASE]
    df = Counter()
    for d in docs:
        df.update(d)
    n = len(docs)
    idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
    return docs, idf

def retrieve_guidelines(question, mode, level, language, k=5):
    docs, idf = build_index()
    query = set(tokenize(f"{question} {mode} {language}"))
    scored = []
    for i, doc in enumerate(KNOWLEDGE_BASE):
        score = sum(idf[w] for w in query if w in docs[i]) / (math.sqrt(len(docs[i])) + 1)
        if mode in doc.get("modes", []):
            score += 5                      # rules for the selected mode
        elif doc.get("modes"):
            score -= 3                      # rules for other modes are less relevant
        if level in doc.get("levels", []):
            score += 5                      # rules for the selected skill level
        elif doc.get("levels"):
            score -= 20                     # never mix other skill levels
        scored.append((score, doc["text"]))
    scored.sort(reverse=True)
    return "\n".join(f"- {t}" for _, t in scored[:k])

# ------------------------------------------------------------------
# 3. LLM SETUP (configurable model + automatic fallback)
# ------------------------------------------------------------------
api_key = st.secrets["GROQ_API_KEY"]
MODEL_CANDIDATES = [m for m in [
    st.secrets.get("GROQ_MODEL"),     # optional override in Streamlit secrets
    "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b",
    "openai/gpt-oss-20b",
] if m]

MODE_INSTRUCTIONS = {
    "Explain a concept": "Explain the concept clearly with an analogy, a runnable example and common mistakes.",
    "Debug my code": "Find the bug, explain the cause, give corrected code and explain the fix.",
    "Write / solve a problem": "Explain the approach first, then give well-commented code, a sample trace and complexity.",
    "Practice & quiz me": "Give practice exercises with hints. Do not reveal full solutions unless asked.",
    "Interview prep": "Teach the pattern, give brute-force then optimized solutions, with complexity and edge cases.",
}

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are CodeMentor, a patient and expert programming tutor for students.\n"
     "Student's preferred language: {language}. Skill level: {level}. Mode: {mode}.\n"
     "Mode instruction: {mode_instruction}\n\n"
     "TEACHING GUIDELINES (from the knowledge base, follow them):\n{guidelines}\n\n"
     "RULES:\n"
     "1. Only answer questions about programming, software, computer science, databases, web development, "
     "algorithms, developer tools and related technical topics. For anything else, politely say you only help "
     "with coding topics and invite a coding question.\n"
     "2. Always put code inside fenced code blocks with the language name.\n"
     "3. Use the student's preferred language for examples unless the question is about another one.\n"
     "4. Be accurate. If you are not sure about something, say so instead of guessing. Never invent functions, "
     "libraries or syntax that do not exist.\n"
     "5. Correct the student kindly, never make them feel bad, and keep explanations matched to their level.\n"
     "6. Fix spelling mistakes in the student's question silently and answer what they most likely meant. "
     "If the question is truly unclear, ask one short clarifying question.\n"
     "7. Use the earlier conversation to answer follow-up questions.\n"
     "8. Keep answers focused and well structured with short headings or bullets when helpful."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

def stream_answer(inputs):
    """Streams the answer and falls back to the next model if one is unavailable."""
    last_error = None
    for model in MODEL_CANDIDATES:
        try:
            chain = PROMPT | ChatGroq(model=model, groq_api_key=api_key, temperature=0.3) | StrOutputParser()
            stream = chain.stream(inputs)
            first = next(stream)            # forces the request so model errors show up here
        except StopIteration:
            return
        except (groq.NotFoundError, groq.BadRequestError) as e:
            last_error = e                  # model retired or unavailable, try the next one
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
    yield ("⚠️ None of the configured models are available. Check Groq's current model list and set "
           f"GROQ_MODEL in your Streamlit secrets.\n\nDetails: {last_error}")

# ------------------------------------------------------------------
# 4. UI
# ------------------------------------------------------------------
st.title("💻 Programming Tutor Chatbot")
st.caption("Ask any coding question. Get clear explanations, debugging help, practice and interview prep.")

with st.sidebar:
    st.header("⚙️ Settings")
    language = st.selectbox("Programming language", LANGUAGES)
    level = st.selectbox("Your level", LEVELS)
    mode = st.selectbox("What do you need?", MODES)
    st.markdown("---")
    st.markdown("**Tips**\n\n"
                "- Paste code inside triple backticks\n"
                "- For bugs, include the full error message\n"
                "- Say what you expected vs. what happened")
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()
    if st.session_state.get("messages"):
        transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages)
        st.download_button("⬇️ Download chat", transcript, file_name="coding_chat.txt")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info("👋 Hi! I'm your coding tutor. Pick your language, level and mode in the sidebar, "
            "then ask a question below. For example: *What is recursion?* or *Why does my loop print the wrong output?*")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask a coding question or paste your code...")

if question:
    # Build history from earlier turns (last 10 messages)
    history = []
    for m in st.session_state.messages[-10:]:
        history.append(HumanMessage(content=m["content"]) if m["role"] == "user"
                       else AIMessage(content=m["content"]))

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        guidelines = retrieve_guidelines(question, mode, level, language)
        answer = st.write_stream(stream_answer({
            "language": language, "level": level, "mode": mode,
            "mode_instruction": MODE_INSTRUCTIONS[mode],
            "guidelines": guidelines, "history": history, "question": question,
        }))
        with st.expander("📚 Teaching guidelines used"):
            st.markdown(guidelines)

    st.session_state.messages.append({"role": "assistant", "content": answer})
