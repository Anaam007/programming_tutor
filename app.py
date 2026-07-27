import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Programming Tutor Chatbot", page_icon="💻")

st.title("💻 Programming Tutor Chatbot")
st.write("Ask any coding or programming question, and get expert help!")

# Initialize Groq LLM using Streamlit Secrets
api_key = st.secrets["GROQ_API_KEY"]
llm = ChatGroq(groq_api_key=api_key, model_name="mixtral-8x7b-32768")

# Create prompt and chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert programming tutor. Explain coding concepts clearly with examples."),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

# User input
question = st.text_input("Enter Your Coding Question:", "How do I write a for loop in Python?")

if st.button("Ask Tutor"):
    if question:
        with st.spinner("Thinking..."):
            response = chain.invoke({"question": question})
            st.success("Tutor Response:")
            st.write(response)
    else:
        st.warning("Please enter a question.")s