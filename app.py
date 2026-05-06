import streamlit as st
from rag_backend import ask_question

# Page config
st.set_page_config(page_title="AI Course Chatbot", layout="wide")

st.title("🎓 AI Course Chatbot")
st.markdown("Ask questions from your course videos")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box
user_input = st.chat_input("Ask your question...")

if user_input:

    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Loading spinner
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):
            try:
                answer = ask_question(user_input)
            except Exception as e:
                answer = f"Error: {e}"

        st.write(answer)

    # Save bot response
    st.session_state.messages.append({"role": "assistant", "content": answer})