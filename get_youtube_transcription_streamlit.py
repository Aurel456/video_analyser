import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter, SRTFormatter, JSONFormatter, WebVTTFormatter
import pandas as pd
import re

# ------------------ CONFIGURATION ------------------
st.set_page_config(
    page_title="YouTube Transcript Viewer Pro",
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
.transcript-container::-webkit-scrollbar {
    width: 8px;
}
.transcript-container::-webkit-scrollbar-track {
    background: #f1f1f1;
    border-radius: 4px;
}
.transcript-container::-webkit-scrollbar-thumb {
    background: #888;
    border-radius: 4px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ HELPER FUNCTIONS ------------------
@st.cache_data(show_spinner=False)
def extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r'(?:v=|\/)([\w-]{11})(?:\?|&|$)',
        r'youtu\.be\/([\w-]{11})',
        r'embed\/([\w-]{11})',
    ]
    for pattern in patterns:
        if match := re.search(pattern, url):
            return match.group(1)
    return None

def format_timestamp(seconds: float) -> str:
    """Convert seconds to H:MM:SS or M:SS format."""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours > 0 else f"{minutes:02d}:{secs:02d}"

# ------------------ SESSION STATE ------------------
# Initialize session state attributes
if 'transcript_df' not in st.session_state:
    st.session_state.transcript_df = None
if 'video_id' not in st.session_state:
    st.session_state.video_id = None
if 'full_text' not in st.session_state:
    st.session_state.full_text = None
if 'fetched_transcript' not in st.session_state:
    st.session_state.fetched_transcript = None
if 'plain_text' not in st.session_state:
    st.session_state.plain_text = None

# ------------------ MAIN UI ------------------
st.title("🎬 YouTube Transcript Viewer Pro")
st.subheader("Extract, search & copy YouTube transcripts instantly")

# URL input with fetch button
col_url, col_btn = st.columns([3, 1])
with col_url:
    video_url = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v= ...",
        label_visibility="collapsed"
    )
with col_btn:
    fetch_clicked = st.button("🚀 Fetch Transcript", type="primary", use_container_width=True)

# Process URL and fetch transcript
if fetch_clicked and video_url:
    video_id = extract_video_id(video_url)
    
    if not video_id:
        st.error("❌ Invalid YouTube URL format. Please check your link.")
        st.stop()
    else:
        st.session_state.video_id = video_id
        
        # Video preview card
        with st.container():
            col_thumb, col_info = st.columns([1, 3])
            
            with col_thumb:
                st.image(
                    f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg",
                    use_container_width=True
                )
            
            with col_info:
                st.info(f"**Video ID:** `{video_id}`")
                st.link_button(
                    "▶️ Open on YouTube",
                    f"https://www.youtube.com/watch?v={video_id}",
                    use_container_width=True
                )
        
        # Fetch transcript with language selection
        try:
            with st.spinner("⏳ Fetching transcript..."):
                transcript_list = YouTubeTranscriptApi().list(video_id)
                
                # Language selection
                languages = {t.language_code: t.language for t in transcript_list}
                if not languages:
                    st.error("❌ No transcripts available for this video.")
                    st.stop()
                
                selected_lang = st.selectbox(
                    "🌐 Select Language:",
                    options=list(languages.keys()),
                    format_func=lambda x: f"{languages[x]} ({x})",
                    key="lang_selector"
                )
                
                transcript = transcript_list.find_transcript([selected_lang])
                
                # Translation option
                if selected_lang != "en" and "en" in languages:
                    if st.checkbox("🌐 Translate to English"):
                        transcript = transcript.translate("en")
                
                # Fetch data
                fetched_transcript = transcript.fetch()
                df = pd.DataFrame(fetched_transcript.to_raw_data())
                df["timestamp"] = df["start"].apply(format_timestamp)
                df["duration"] = df["duration"].round(2)
                
                # Store both DataFrame and fetched transcript object
                st.session_state.transcript_df = df
                st.session_state.fetched_transcript = fetched_transcript
                st.session_state.full_text = "\n\n".join([
                    f"[{row['timestamp']}] {row['text']}"
                    for _, row in df.iterrows()
                ])
                
                # NEW: Store plain text without timestamps
                st.session_state.plain_text = " ".join(df["text"].tolist())
                
                st.success("✅ Transcript loaded successfully!")
                
        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.stop()

# ------------------ TRANSCRIPT DISPLAY ------------------
if st.session_state.transcript_df is not None:
    df = st.session_state.transcript_df
    
    # Statistics bar
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    total_duration = df["duration"].sum()
    total_words = df["text"].str.split().str.len().sum()
    
    with col1:
        st.metric("📝 Segments", len(df))
    with col2:
        st.metric("⏱️ Duration", format_timestamp(total_duration))
    with col3:
        st.metric("🎯 Words", f"{total_words:,}")
    
    # Search functionality
    st.markdown("---")
    search_query = st.text_input(
        "🔍 Search transcript",
        placeholder="Type keywords to filter..."
    )
    
    # NEW: Copy plain text transcript (no timestamps)
    with st.expander("📄 Copy Plain Text Transcript", expanded=False):
        st.text_area(
            "Plain transcript without timestamps",
            st.session_state.plain_text,
            height=300,
            label_visibility="collapsed"
        )
        st.caption("💡 Use the copy button in the top-right corner of the text area")
    
    # Keep original timestamped transcript copy option
    with st.expander("📋 Copy Full Transcript (with timestamps)", expanded=False):
        st.text_area(
            "Full transcript with timestamps",
            st.session_state.full_text,
            height=300,
            label_visibility="collapsed"
        )
        st.caption("💡 Use the copy button in the top-right corner of the text area")
    
    # Filter based on search
    if search_query:
        filtered_df = df[df["text"].str.contains(search_query, case=False, na=False)]
        st.info(f"📊 Found **{len(filtered_df)}** matching segments")
    else:
        filtered_df = df
    
    # NEW: Scrollable container for transcript segments
    st.markdown("### 📋 Transcript")
    st.markdown('<div class="transcript-container">', unsafe_allow_html=True)
    
    for idx, row in filtered_df.iterrows():
        col_ts, col_text = st.columns([0.15, 0.85])
        
        with col_ts:
            st.markdown(
                f'<div class="timestamp-text">{row["timestamp"]}</div>',
                unsafe_allow_html=True
            )
        
        with col_text:
            text = row["text"]
            if search_query:
                # Highlight search terms
                text = re.sub(
                    f"({re.escape(search_query)})",
                    r'<span class="search-highlight">\1</span>',
                    text,
                    flags=re.IGNORECASE
                )
            
            st.markdown(f'<div class="transcript-entry">{text}</div>', unsafe_allow_html=True)
            
            # Individual segment copy button
            if st.button(
                "📋 Copy Segment",
                key=f"copy_{idx}",
                help="Click to show copyable text for this segment"
            ):
                segment_text = f"[{row['timestamp']}] {row['text']}"
                st.code(segment_text, language=None)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ------------------ EXPORT SIDEBAR ------------------
st.sidebar.markdown("## 📤 Export Options")
if st.session_state.transcript_df is not None and st.session_state.fetched_transcript is not None:
    df = st.session_state.transcript_df
    
    format_choice = st.sidebar.selectbox(
        "Choose Format",
        ["Plain Text (.txt)", "SubRip (.srt)", "WebVTT (.vtt)", "JSON (.json)"]
    )
    
    transcript = st.session_state.fetched_transcript
    
    format_map = {
        "Plain Text (.txt)": (TextFormatter(), "text/plain", "txt"),
        "SubRip (.srt)": (SRTFormatter(), "text/plain", "srt"),
        "WebVTT (.vtt)": (WebVTTFormatter(), "text/vtt", "vtt"),
        "JSON (.json)": (JSONFormatter(), "application/json", "json")
    }
    
    formatter, mime_type, extension = format_map[format_choice]
    
    try:
        if format_choice == "JSON (.json)":
            formatted_data = formatter.format_transcript(transcript, indent=2)
        else:
            formatted_data = formatter.format_transcript(transcript)
        
        # Preview
        with st.sidebar.expander("Preview"):
            if format_choice == "JSON (.json)":
                import json
                preview_data = json.loads(formatted_data)
                st.json(preview_data if len(str(preview_data)) < 500 else str(preview_data)[:500] + "...")
            else:
                st.code(formatted_data[:500] + "..." if len(formatted_data) > 500 else formatted_data)
        
        # Download button
        st.sidebar.download_button(
            label=f"⬇️ Download .{extension}",
            data=formatted_data,
            file_name=f"transcript_{st.session_state.video_id}.{extension}",
            mime=mime_type,
            use_container_width=True
        )
        
    except Exception as e:
        st.sidebar.error(f"Export error: {e}")
else:
    st.sidebar.info("👈 Fetch a transcript to enable export")

# ------------------ FOOTER ------------------
st.sidebar.markdown("---")
st.sidebar.caption("Built with ❤️ using Streamlit")