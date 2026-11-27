from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st

from farmer_supporter import BAU_PDFS, bau_pages, request_error, run_turn

st.set_page_config(page_title="Bihar Farmer Supporter", page_icon="🌾")
st.title("बिहार किसान साथी")
st.caption("Local test interface · OpenAI processes submitted messages, audio, and images sampled from video.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid4().hex
    st.session_state.turns = []

with st.sidebar:
    if st.button("New conversation"):
        st.session_state.thread_id = uuid4().hex
        st.session_state.turns = []
        st.rerun()
    st.markdown("**BAU reference PDFs**")
    for pdf in BAU_PDFS:
        st.caption(f"{pdf.name} · {len(bau_pages(pdf))} indexed pages")
    if not all(bau_pages(pdf) for pdf in BAU_PDFS):
        st.code(".venv/bin/python index_bau.py", language="bash")

for role, message in st.session_state.turns:
    with st.chat_message(role):
        st.markdown(message)

media_types = {
    "Text": ("", []),
    "Image": ("image", ["jpg", "jpeg", "png", "webp"]),
    "Audio": ("audio", ["mp3", "wav", "ogg", "flac", "m4a"]),
    "Video": ("video", ["mp4", "mov", "webm"]),
}
kind, extensions = media_types[st.radio("Input type", list(media_types), horizontal=True)]
with st.form("farmer_message", clear_on_submit=True):
    message = st.text_input("सवाल", placeholder="जैसे, गेहूँ में कितनी खाद डालें?")
    upload = st.file_uploader("Attach a short clip or image (up to 12 MB)", type=extensions) if kind else None
    submitted = st.form_submit_button("भेजें")

if submitted:
    if kind and upload is None:
        st.warning("Choose a file to send.")
    elif not kind and not message.strip():
        st.warning("Enter a message to send.")
    elif upload is not None and upload.size > 12 * 1024 * 1024:
        st.warning("Choose a file of 12 MB or less.")
    else:
        try:
            with st.spinner("जवाब तैयार हो रहा है…"), TemporaryDirectory() as directory:
                path = None
                if upload is not None:
                    path = Path(directory) / ("upload" + Path(upload.name).suffix.lower())
                    path.write_bytes(upload.getbuffer())
                reply = run_turn(message, thread_id=st.session_state.thread_id, media_path=path, media_kind=kind)
        except Exception as exc:
            st.error(request_error(exc))
        else:
            display = f"{message}\n\nAttachment: {upload.name}".strip() if upload is not None else message
            st.session_state.turns.extend([("user", display), ("assistant", reply)])
            st.rerun()
