import asyncio
import streamlit as st

from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.memory import ChatMemoryBuffer

from custom_llm import CorporateMiniLLM
from tools import (
    search_candidate_tool,
    candidate_details_tool,
    general_knowledge_tool,
)

async def _run_agent_async(agent, user_input: str, memory=None):
    handler = agent.run(user_msg=user_input, memory=memory)
    response = await handler
    return response

def run_agent_sync(agent, user_input: str, memory=None):
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(_run_agent_async(agent, user_input, memory=memory))
    finally:
        loop.close()

st.write("Ask the agent to search candidates, inspect details, or answer general questions.")

TOOLS = [
    search_candidate_tool,
    candidate_details_tool,
    general_knowledge_tool,
]

@st.cache_resource
def get_agent():
    llm = CorporateMiniLLM()
    agent = ReActAgent(
        llm=llm,
        tools=TOOLS,
        system_prompt="""
You are a hiring assistant agent.

Use tools when needed:
- use search_candidates to find relevant candidates for a hiring-style query
- use candidate_details when the user asks about a specific candidate_id
- use general_knowledge for general questions not tied to the indexed resumes

Prefer candidate search/details tools for resume-related questions.
Be concise and helpful.
""".strip(),
streaming=False,
    )
    return agent

agent = get_agent()

if "agent_memory" not in st.session_state:
    st.session_state.agent_memory = ChatMemoryBuffer.from_defaults(token_limit=40000)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask somewthing...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = run_agent_sync(
                agent,
                user_input,
                memory=st.session_state.agent_memory,
            )
            final_text = getattr(response, "response", None) or getattr(response, "text", None) or str(response)
            st.markdown(final_text)

    st.session_state.messages.append({"role": "assistant", "content": final_text})