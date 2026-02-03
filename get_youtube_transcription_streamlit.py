import streamlit as st
import pandas as pd
import re
import os
from dotenv import load_dotenv
from src.transcription import get_transcription, extract_video_id
from src.graph_manager import KnowledgeGraphManager
from src.agent import create_agent
from langchain_core.messages import HumanMessage, AIMessage
import streamlit.components.v1 as components

load_dotenv()

# ------------------ CONFIGURATION ------------------
st.set_page_config(
    page_title="YouTube Knowledge Hub",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ CUSTOM STYLES ------------------
st.markdown("""
<style>
.transcript-entry {
    background-color: #f8f9fa;
    padding: 12px;
    border-radius: 6px;
    margin-bottom: 8px;
    border-left: 4px solid #0066cc;
    transition: background-color 0.2s;
}
.transcript-entry:hover {
    background-color: #e9ecef;
}
.timestamp-text {
    color: #0066cc;
    font-weight: 600;
    font-family: 'Courier New', monospace;
}
.search-highlight {
    background-color: #ffe066;
    padding: 0 2px;
    border-radius: 3px;
}
.stButton > button {
    width: 100%;
}
.transcript-container {
    max-height: 600px;
    overflow-y: auto;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 15px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ HELPER FUNCTIONS ------------------
def format_timestamp(seconds: float) -> str:
    """Convert seconds to H:MM:SS or M:SS format."""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours > 0 else f"{minutes:02d}:{secs:02d}"

# ------------------ SESSION STATE ------------------
if 'transcript_data' not in st.session_state:
    st.session_state.transcript_data = None
if 'video_id' not in st.session_state:
    st.session_state.video_id = None
if 'graph_manager' not in st.session_state:
    st.session_state.graph_manager = KnowledgeGraphManager()
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

graph_manager = st.session_state.graph_manager

# ------------------ SIDEBAR ------------------
with st.sidebar:
    st.title("⚙️ Settings")
    transcription_method = st.selectbox(
        "Transcription Method",
        ["YouTube Captions", "Gemini 1.5 Flash", "Groq Whisper"],
        index=0
    )

    extraction_model = st.selectbox(
        "Graph Extraction Model",
        ["Groq (Llama 3 70B)", "Gemini 1.5 Flash"]
    )

    chat_model = st.selectbox(
        "Chatbot Model",
        ["Groq (Llama 3 70B)", "Gemini 1.5 Flash"]
    )

    st.markdown("---")
    google_api_key = st.text_input("Google API Key", value=os.getenv("GOOGLE_API_KEY", ""), type="password")
    groq_api_key = st.text_input("Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password")

    if st.button("🗑️ Clear Global Graph"):
        if os.path.exists("data/knowledge_graph.json"):
            os.remove("data/knowledge_graph.json")
        st.session_state.graph_manager = KnowledgeGraphManager()
        st.rerun()

# ------------------ MAIN UI ------------------
st.title("🎬 YouTube Knowledge Hub")
st.subheader("Extract transcription and build knowledge graph from videos")

col_url, col_btn = st.columns([3, 1])
with col_url:
    video_url = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v= ...",
        label_visibility="collapsed"
    )
with col_btn:
    fetch_clicked = st.button("🚀 Process Video", type="primary", use_container_width=True)

if fetch_clicked and video_url:
    video_id = extract_video_id(video_url)
    if not video_id:
        st.error("❌ Invalid YouTube URL")
    else:
        st.session_state.video_id = video_id
        
        method_map = {
            "YouTube Captions": "youtube",
            "Gemini 1.5 Flash": "gemini",
            "Groq Whisper": "groq"
        }
        ext_model_map = {
            "Groq (Llama 3 70B)": "groq",
            "Gemini 1.5 Flash": "gemini"
        }
        
        try:
            with st.spinner(f"⏳ Transcribing using {transcription_method}..."):
                data = get_transcription(
                    video_url,
                    method=method_map[transcription_method],
                    google_api_key=google_api_key,
                    groq_api_key=groq_api_key
                )
                st.session_state.transcript_data = data

            with st.spinner(f"⏳ Extracting Knowledge Graph..."):
                model_name = ext_model_map[extraction_model]
                api_key = groq_api_key if model_name == "groq" else google_api_key
                entries = graph_manager.extract_knowledge(data['text'], model_name=model_name, api_key=api_key)
                graph_manager.add_knowledge(entries, video_id, video_url)
                
            st.success(f"✅ Transcription and Knowledge Extraction complete! Added {len(entries)} entries.")
        except Exception as e:
            st.error(f"❌ Error: {e}")

# ------------------ TABS ------------------
tab_transcript, tab_graph, tab_conflicts, tab_chat = st.tabs(["📄 Transcript", "🕸️ Knowledge Graph", "⚖️ Conflicts", "🤖 Chatbot"])

with tab_transcript:
    if st.session_state.transcript_data:
        data = st.session_state.transcript_data
        
        col1, col2, col3 = st.columns(3)
        total_duration = data['segments'][-1]['end'] if data['segments'] else 0
        total_words = len(data['text'].split())
        
        with col1:
            st.metric("📝 Segments", len(data['segments']))
        with col2:
            st.metric("⏱️ Duration", format_timestamp(total_duration))
        with col3:
            st.metric("🎯 Words", f"{total_words:,}")

        search_query = st.text_input("🔍 Search transcript", placeholder="Type keywords...")
        
        st.markdown('<div class="transcript-container">', unsafe_allow_html=True)
        for i, seg in enumerate(data['segments']):
            text = seg['text']
            if search_query and search_query.lower() not in text.lower():
                continue

            col_ts, col_text = st.columns([0.15, 0.85])
            with col_ts:
                st.markdown(f'<div class="timestamp-text">{format_timestamp(seg["start"])}</div>', unsafe_allow_html=True)
            with col_text:
                if search_query:
                    text = re.sub(f"({re.escape(search_query)})", r'<span class="search-highlight">\1</span>', text, flags=re.IGNORECASE)
                st.markdown(f'<div class="transcript-entry">{text}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("👈 Enter a YouTube URL and click 'Process Video' to see the transcript.")

with tab_graph:
    st.subheader("🕸️ Global Knowledge Graph")
    if len(graph_manager.graph.nodes) > 0:
        html_path = graph_manager.visualize()
        with open(html_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        components.html(html_content, height=600)
    else:
        st.info("The graph is currently empty. Process a video to extract knowledge.")

with tab_conflicts:
    st.subheader("⚖️ Knowledge Conflict Resolution")
    conflicts = graph_manager.get_conflicts()
    if not conflicts:
        st.success("No conflicts detected in the knowledge graph!")
    else:
        for i, conflict in enumerate(conflicts):
            with st.expander(f"Conflict: {conflict['subject']} - {conflict['relation']}"):
                st.write("The following different values were found:")
                for occ in conflict['occurrences']:
                    col_occ, col_btn_rec = st.columns([4, 1])
                    with col_occ:
                        st.markdown(f"**Value:** {occ['target']}")
                        st.markdown(f"*Fact:* {occ['fact']}")
                        st.markdown(f"*Source:* [{occ['video_id']}]({occ['source_url']})")
                    with col_btn_rec:
                        if st.button("Choose this", key=f"choose_{i}_{occ['video_id']}"):
                            graph_manager.reconcile_conflict(conflict['subject'], conflict['relation'], occ['target'], occ['video_id'])
                            st.success("Conflict resolved! Graph updated.")
                            st.rerun()

with tab_chat:
    st.subheader("🤖 Knowledge Agent")

    for msg in st.session_state.chat_history:
        with st.chat_message("user" if isinstance(msg, HumanMessage) else "assistant"):
            st.write(msg.content)

    if prompt := st.chat_input("Ask about the videos..."):
        st.session_state.chat_history.append(HumanMessage(content=prompt))
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                agent = create_agent(graph_manager)

                chat_model_name = "groq" if "Groq" in chat_model else "gemini"
                api_key = groq_api_key if chat_model_name == "groq" else google_api_key

                if not api_key:
                    st.error("API Key missing for selected chat model!")
                else:
                    inputs = {
                        "messages": st.session_state.chat_history,
                        "model_name": chat_model_name,
                        "api_key": api_key,
                        "context": ""
                    }
                    result = agent.invoke(inputs)
                    response_msg = result['messages'][-1]
                    st.session_state.chat_history.append(response_msg)
                    st.write(response_msg.content)
                    if result.get('context'):
                        with st.expander("Retrieved Context from Graph"):
                            st.write(result['context'])
