"""
🤖 AI Knowledge Base Q&A Bot — Streamlit Interface
Advanced RAG chatbot using Auto-Merging Retrieval + custom prompt.
Runs 100% locally — no API keys required.
"""

import streamlit as st
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_huggingface import HuggingFacePipeline

# ─── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="AI Q&A Bot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

PROMPT_TEMPLATE = """You are an expert AI assistant with deep knowledge of artificial intelligence, 
machine learning, and data science. Use the following context to answer the question. 
If the answer is not in the context, say "I don't have enough information to answer that."

Provide clear, well-structured answers. Use bullet points when listing items.
Keep answers concise but comprehensive.

Context:
{context}

Question: {question}

Answer:"""


@st.cache_resource(show_spinner="Loading AI model...")
def load_resources():
    """Load Auto-Merging retriever + GPT-2 pipeline (cached)."""
    # Configure LlamaIndex embeddings for retrieval
    Settings.embed_model = HuggingFaceEmbedding(model_name="all-MiniLM-L6-v2")

    # Load persisted Auto-Merging index
    storage_context = StorageContext.from_defaults(persist_dir="am_index")
    index = load_index_from_storage(storage_context)

    # Build Auto-Merging retriever
    base_retriever = index.as_retriever(similarity_top_k=4)
    retriever = AutoMergingRetriever(base_retriever, storage_context, simple_ratio_thresh=0.5)

    # Load GPT-2 via HuggingFace pipeline (same as your original working baseline)
    llm = HuggingFacePipeline.from_model_id(
        model_id="gpt2",
        task="text-generation",
        pipeline_kwargs={"max_new_tokens": 300},
    )

    return retriever, llm


def ask(question, retriever, llm):
    """Retrieve with Auto-Merging, generate with custom prompt + GPT-2."""
    # Step 1: Auto-Merging retrieval (the winning strategy)
    from llama_index.core import QueryBundle
    nodes = retriever.retrieve(QueryBundle(question))
    
    # Step 2: Build context from retrieved (possibly merged) chunks
    context = "\n\n".join([node.get_content() for node in nodes])
    
    # Step 3: Format with the custom prompt that works well with GPT-2
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    
    # Truncate if too long for GPT-2 (keep last 900 tokens worth)
    if len(prompt) > 3600:
        prompt = prompt[-3600:]
    
    # Step 4: Generate answer
    answer = llm.invoke(prompt)
    
    # Clean: extract only the text after "Answer:"
    if "Answer:" in answer:
        answer = answer.split("Answer:")[-1].strip()
    
    return answer, nodes


# ─── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://img.icons8.com/color/96/artificial-intelligence.png",
        width=80,
    )
    st.title("AI Q&A Bot")
    st.markdown("---")
    st.markdown(
        """
    **Tech Stack:**
    - 🧠 GPT-2 (Local, Free)
    - 📐 all-MiniLM-L6-v2 Embeddings
    - 🌳 Auto-Merging Retrieval
    - 🔗 LlamaIndex
    - 🎈 Streamlit
    - 🆓 No API Key Required
    """
    )
    st.markdown("---")
    st.markdown(
        """
    **Sample Questions:**
    - What is RAG?
    - Compare CNNs and RNNs
    - How do vector databases work?
    - What are the types of ML?
    - Explain transformer architecture
    """
    )
    st.markdown("---")
    st.caption("Built with ❤️ using LlamaIndex + Auto-Merging RAG — 100% Free")

# ─── Main Chat Interface ──────────────────────────────────────

st.title("🤖 AI Knowledge Base Q&A")
st.markdown("Ask me anything about **AI, Machine Learning, Deep Learning, NLP, LLMs**, and more!")
st.caption("🌳 Powered by Auto-Merging Retrieval — hierarchical chunks for coherent context")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if user_input := st.chat_input("Ask a question about AI..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            retriever, llm = load_resources()
            answer, source_nodes = ask(user_input, retriever, llm)

            st.markdown(answer)

            # Show source chunks in expander
            with st.expander(f"📚 View {len(source_nodes)} source chunks"):
                for i, node in enumerate(source_nodes, 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.caption(node.get_content()[:300] + "...")
                    st.markdown("---")

    st.session_state.messages.append({"role": "assistant", "content": answer})
