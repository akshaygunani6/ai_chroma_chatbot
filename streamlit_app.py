# # streamlit_app.py
# """
# Streamlit Web Interface for the Hybrid RAG System.

# This app provides a user-friendly chat interface for the
# RAG engine defined in rag_core.py.
# """
# import streamlit as st

# # Import the main query function from your core logic
# try:
#     from rag_core import answer_question_dynamic
# except ImportError:
#     st.error("Fatal Error: 'rag_core.py' not found. Please ensure app.py has been renamed to rag_core.py.")
#     st.stop()

# # --- Page Configuration ---
# st.set_page_config(
#     page_title="Dynamic RAG Assistant",
#     page_icon="⚡",
#     layout="centered"
# )

# st.title("⚡ Dynamic RAG Assistant")
# st.caption("I can answer questions using my local knowledge or by searching the web in real-time.")

# # --- Session State Initialization ---
# if "messages" not in st.session_state:
#     # This list stores the full chat history (dicts)
#     st.session_state.messages = []
# if "convo_history" not in st.session_state:
#     # This list stores the simple string history for the LLM context
#     st.session_state.convo_history = []

# # --- Display Existing Chat Messages ---
# for message in st.session_state.messages:
#     with st.chat_message(message["role"]):
#         st.markdown(message["content"])

# # --- Chat Input Box ---
# if prompt := st.chat_input("Ask a question..."):
    
#     # 1. Add and display the user's message
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     st.session_state.convo_history.append(f"User: {prompt}")
#     with st.chat_message("user"):
#         st.markdown(prompt)

#     # 2. Get the assistant's response
#     with st.chat_message("assistant"):
#         message_placeholder = st.empty()
#         message_placeholder.markdown("Thinking... 🧠")
        
#         try:
#             # Call the main RAG function
#             answer, sources = answer_question_dynamic(
#                 prompt, 
#                 convo_history=st.session_state.convo_history
#             )
            
#             # Format the answer with sources
#             if sources:
#                 source_list = "\n".join([f"- {s}" for s in set(sources)])
#                 full_response = f"{answer}\n\n**Sources:**\n{source_list}"
#             else:
#                 full_response = answer
                
#             message_placeholder.markdown(full_response)

#             # 3. Add the full response to session state
#             st.session_state.messages.append({"role": "assistant", "content": full_response})
#             st.session_state.convo_history.append(f"Assistant: {full_response}")
            
#             # Keep history from growing too large
#             if len(st.session_state.convo_history) > 10:
#                 st.session_state.convo_history = st.session_state.convo_history[-10:]

#         except Exception as e:
#             st.error(f"An error occurred: {e}")
#             st.session_state.messages.append({"role": "assistant", "content": f"Sorry, an error occurred: {e}"})

import streamlit as st
import time
from rag_core import answer_question_dynamic


# --- Page Configuration ---
st.set_page_config(page_title="Dynamic RAG Assistant", page_icon="⚡", layout="centered")
st.title("⚡ Dynamic RAG Assistant")
st.caption("I can answer questions using my local knowledge or by searching the web in real-time.")

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "convo_history" not in st.session_state:
    st.session_state.convo_history = []

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input ---
if prompt := st.chat_input("Ask a question..."):

    # User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.convo_history.append(f"User: {prompt}")
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant response
    with st.chat_message("assistant"):
        try:
            answer_generator = (str(chunk) for chunk in answer_question_dynamic(
                prompt,
                convo_history=st.session_state.convo_history
            ))
            with st.spinner("Thinking..."):
                full_response = st.write_stream(answer_generator)

            # Store response
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            st.session_state.convo_history.append(f"Assistant: {full_response}")

            # Limit convo history
            if len(st.session_state.convo_history) > 10:
                st.session_state.convo_history = st.session_state.convo_history[-10:]

        except Exception as e:
            st.error(f"⚠️ The assistant encountered an error: {e}")
            st.session_state.messages.append({"role": "assistant", "content": f"Sorry, an error occurred: {e}"})
