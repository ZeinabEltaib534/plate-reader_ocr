"""Streamlit user interface. Run with: streamlit run app.py"""
import html
import os
import tempfile
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from plate_reader import PlateReader

IMAGE_TYPES = ("jpg", "jpeg", "png")
VIDEO_TYPES = ("mp4", "avi", "mov")

st.set_page_config(page_title="Plate Reader", page_icon="🚘", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Styling: violet / pink / teal / orange gradients on white cards
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, p, label, button, input, textarea, h1, h2, h3, h4, li, td, th
{ font-family: 'Poppins', sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons
{ font-family: 'Material Symbols Rounded' !important; }

/* Force the light palette even if the browser/OS is in dark mode */
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:#F3F1FF !important; color:#1E1B3A; }
[data-testid="stHeader"] { background:transparent !important; }
[data-testid="stHeader"] * { color:#1E1B3A !important; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background:#FFFFFF !important; }
[data-testid="stSidebar"] *, [data-testid="stMain"] label, [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 { color:#1E1B3A; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * { color:#1E1B3A !important; }
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileUploaderDropzone"] small { color:#4A4570 !important; }
[data-testid="stFileUploaderDropzone"] button { background:#6D4AFF !important; border:none !important; }
[data-testid="stFileUploaderDropzone"] button * { color:#FFFFFF !important; }
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] { background:#6D4AFF !important; }
[data-testid="stSlider"] [data-testid="stThumbValue"] { color:#6D4AFF !important; }
[data-testid="stExpander"], [data-testid="stDataFrame"] { background:#fff; border-radius:12px; }
.stTabs [data-baseweb="tab"] { color:#4A4570 !important; }
.stTabs [aria-selected="true"] { color:#6D4AFF !important; }
[data-testid="stAlert"] * { color:#1E1B3A !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px; }

:root {
  --violet: linear-gradient(135deg, #6D4AFF 0%, #A24BFF 100%);
  --pink:   linear-gradient(135deg, #FF4D8D 0%, #FF8A5C 100%);
  --teal:   linear-gradient(135deg, #00BFA6 0%, #2EC4F1 100%);
  --orange: linear-gradient(135deg, #FFB020 0%, #FF7A18 100%);
}

/* Hero banner */
.hero { background: linear-gradient(120deg, #4B2CE0 0%, #8A3FFC 55%, #FF4D8D 100%);
        border-radius: 20px; padding: 30px 34px; color: #fff; position: relative;
        overflow: hidden; box-shadow: 0 14px 34px rgba(109,74,255,.28); margin-bottom: 22px; }
.hero:after { content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px;
              border-radius:50%; background: rgba(255,255,255,.12); }
.hero:before { content:""; position:absolute; right:110px; bottom:-90px; width:180px; height:180px;
               border-radius:50%; background: rgba(255,255,255,.10); }
.hero, .hero h1, .hero p, .hero .tag { color:#fff !important; }
.hero h1 { margin:0; font-size:2rem; font-weight:700; color:#fff; padding:0; }
.hero p { margin:6px 0 0 0; opacity:.92; font-size:1rem; max-width:560px; }
.hero .tags { margin-top:16px; display:flex; gap:8px; flex-wrap:wrap; position:relative; z-index:1; }
.hero .tag { background:rgba(255,255,255,.2); border-radius:999px; padding:4px 14px; font-size:.8rem; }

/* Section titles */
.section-title { font-size:1.1rem; font-weight:600; margin:1.6rem 0 .8rem 0; color:#1E1B3A;
                 display:flex; align-items:center; gap:10px; }
.section-title:before { content:""; width:6px; height:20px; border-radius:3px; background:var(--violet); }

/* KPI cards */
.kpi { border-radius:16px; padding:18px 20px; color:#fff; min-height:96px;
       box-shadow:0 10px 22px rgba(30,27,58,.14); }
.kpi, .kpi .label, .kpi .value { color:#fff !important; }
.kpi .label { font-size:.82rem; opacity:.92; }
.kpi .value { font-size:1.9rem; font-weight:700; line-height:1.2; margin-top:4px; }
.kpi.violet { background:var(--violet); } .kpi.pink { background:var(--pink); }
.kpi.teal { background:var(--teal); }     .kpi.orange { background:var(--orange); }

/* Plates */
.plates { display:flex; flex-wrap:wrap; gap:14px; }
.plate-card { background:#fff; border-radius:14px; padding:12px 16px; min-width:150px;
              border:1px solid #E6E1FF; box-shadow:0 6px 16px rgba(109,74,255,.10); }
.plate-card .num { font-weight:700; font-size:1.35rem; letter-spacing:.08em; color:#1E1B3A;
                   background:linear-gradient(135deg,#6D4AFF,#FF4D8D); -webkit-background-clip:text;
                   background-clip:text; -webkit-text-fill-color:transparent; }
.plate-card .meta { font-size:.75rem; color:#7A76A0; margin-top:2px; }

/* Step cards */
.steps { display:grid; grid-template-columns:repeat(3,1fr); gap:18px; margin-top:22px; }
.step { background:#fff; border-radius:16px; padding:22px; border:1px solid #E6E1FF;
        box-shadow:0 8px 20px rgba(109,74,255,.08); }
.step .ico { width:46px; height:46px; border-radius:12px; display:flex; align-items:center;
             justify-content:center; font-size:22px; margin-bottom:12px; color:#fff; }
.step b { display:block; font-size:1.02rem; margin-bottom:4px; color:#1E1B3A !important; }
.step span { color:#6B6790 !important; font-size:.9rem; }
@media (max-width: 800px) { .steps { grid-template-columns:1fr; } }

/* Primary button */
.stButton > button[kind="primary"] { background:var(--violet); border:none; color:#fff;
    font-weight:600; border-radius:12px; padding:.6rem 1.8rem;
    box-shadow:0 8px 18px rgba(109,74,255,.35); }
.stButton > button[kind="primary"]:hover { filter:brightness(1.08); color:#fff; }
.stButton > button[kind="primary"] * { color:#fff !important; }
.stDownloadButton > button { border-radius:12px; font-weight:600; border:1.5px solid #6D4AFF; color:#6D4AFF; }

/* Uploader, tabs, images, progress */
[data-testid="stFileUploaderDropzone"] { background:#fff; border:2px dashed #B9A8FF; border-radius:16px; }
.stTabs [data-baseweb="tab-list"] { gap:6px; }
.stTabs [data-baseweb="tab"] { border-radius:10px 10px 0 0; font-weight:500; }
[data-testid="stImage"] img, video { border-radius:14px; box-shadow:0 8px 22px rgba(30,27,58,.12); }
[data-testid="stProgress"] > div > div > div > div { background:var(--pink); }

/* Sidebar */
[data-testid="stSidebar"] { border-right:1px solid #E6E1FF; }
.side-brand { display:flex; align-items:center; gap:10px; font-weight:700; font-size:1.1rem; }
.side-logo { width:36px; height:36px; border-radius:10px; background:var(--violet);
             display:flex; align-items:center; justify-content:center; }
.side-note { font-size:.8rem; color:#7A76A0; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading models...")
def load_reader():
    return PlateReader()


def section(title):
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>',
                unsafe_allow_html=True)


def kpi(label, value, color):
    return (f'<div class="kpi {color}"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(str(value))}</div></div>')


def plate_cards(items):
    """items: iterable of (plate_text, caption)."""
    parts = []
    for text, caption in items:
        meta = f'<div class="meta">{html.escape(str(caption))}</div>' if caption else ""
        parts.append(f'<div class="plate-card"><div class="num">{html.escape(str(text))}</div>{meta}</div>')
    st.markdown(f'<div class="plates">{"".join(parts)}</div>', unsafe_allow_html=True)


def hero():
    st.markdown(
        '<div class="hero"><h1>🚘 Number Plate Reader</h1>'
        '<p>Upload a photo or video. We detect every number plate and read its text.</p>'
        '<div class="tags"><span class="tag">Photos</span><span class="tag">Videos</span>'
        '<span class="tag">CSV export</span></div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Image mode
# --------------------------------------------------------------------------- #
def show_image(file, min_score, start):
    data = np.frombuffer(file.getvalue(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        st.error("This image can't be read. Upload a valid JPG or PNG file.")
        return

    if not start:
        _, middle, _ = st.columns([1, 3, 1])
        middle.image(image, channels="BGR", caption=file.name)
        middle.info("Press **Start detection** to read the plates.")
        return

    began = time.time()
    with st.spinner("Reading plates..."):
        output, plates = load_reader().process_image(image, min_score)
    elapsed = time.time() - began

    a, b, c = st.columns(3)
    a.markdown(kpi("Plates read", len(plates), "violet"), unsafe_allow_html=True)
    b.markdown(kpi("Processing time", f"{elapsed:.1f} s", "teal"), unsafe_allow_html=True)
    c.markdown(kpi("Minimum score", f"{min_score:.2f}", "orange"), unsafe_allow_html=True)

    section("Image")
    tab_result, tab_original, tab_compare = st.tabs(["Result", "Original", "Side by side"])
    with tab_result:
        st.image(output, channels="BGR", use_container_width=True)
    with tab_original:
        st.image(image, channels="BGR", use_container_width=True)
    with tab_compare:
        left, right = st.columns(2)
        left.image(image, channels="BGR", caption="Original")
        right.image(output, channels="BGR", caption="Result")

    section("Plates")
    if plates:
        plate_cards((p, None) for p in plates)
        with st.expander("Copy as text"):
            st.code("\n".join(str(p) for p in plates), language=None)
    else:
        st.warning("No plate text found. Lower the minimum score in the sidebar and try again.")

    ok, encoded = cv2.imencode(".png", output)
    if ok:
        st.write("")
        st.download_button("Download result image", encoded.tobytes(), "result.png",
                           "image/png", icon=":material/download:", on_click="ignore")


# --------------------------------------------------------------------------- #
# Video mode
# --------------------------------------------------------------------------- #
def show_video(file, min_score, skip, use_area, start):
    if not start:
        _, middle, _ = st.columns([1, 3, 1])
        middle.video(file)
        middle.info("Press **Start detection** to read the plates.")
        return

    suffix = os.path.splitext(file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.getvalue())
        path = tmp.name

    began = time.time()
    left, right = st.columns([3, 1.4])
    with left:
        screen = st.empty()
        bar = st.progress(0.0, text="Starting...")
    with right:
        counter = st.empty()
        timer = st.empty()
        live_list = st.empty()

    plates = {}
    counter.markdown(kpi("Plates read", 0, "violet"), unsafe_allow_html=True)
    timer.markdown(kpi("Elapsed", "0 s", "teal"), unsafe_allow_html=True)

    try:
        frames = load_reader().process_video(path, min_score, skip, use_area)
        for frame, progress, plates in frames:
            screen.image(frame, channels="BGR", use_container_width=True)
            bar.progress(progress, text=f"Processing... {progress:.0%}")
            counter.markdown(kpi("Plates read", len(plates), "violet"), unsafe_allow_html=True)
            timer.markdown(kpi("Elapsed", f"{time.time() - began:.0f} s", "teal"),
                           unsafe_allow_html=True)
            if plates:
                latest = list(plates.values())[::-1][:8]
                live_list.dataframe(pd.DataFrame({"Latest plates": latest}),
                                    hide_index=True, use_container_width=True)
    finally:
        os.remove(path)

    bar.progress(1.0, text=f"Done in {time.time() - began:.0f} s")

    if not plates:
        st.warning("No plates were read. Lower the minimum score or turn off the zone filter.")
        return

    section("All plates")
    plate_cards((p, f"Car {cid}") for cid, p in plates.items())

    section("Table")
    table = pd.DataFrame({"Car ID": plates.keys(), "Plate": plates.values()})
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("Download CSV", table.to_csv(index=False), "plates.csv",
                       "text/csv", icon=":material/download:", on_click="ignore")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown('<div class="side-brand"><div class="side-logo">🚘</div>Plate Reader</div>',
                unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        st.markdown("**Recognition**")
        min_score = st.slider("Minimum OCR score", 0.1, 1.0, 0.8, 0.05,
                              help="Higher gives fewer but more reliable readings.")

    with st.container(border=True):
        st.markdown("**Video**")
        skip = st.slider("Process 1 of every N frames", 1, 10, 3,
                         help="Higher is faster but may miss fast cars.")
        use_area = st.toggle("Only detect inside the zone", value=False,
                             help="The zone is set for the camera view of nr.mp4.")

    st.markdown('<div class="side-note">Images: JPG, PNG<br>Videos: MP4, AVI, MOV</div>',
                unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
hero()

file = st.file_uploader("Upload an image or video",
                        type=[*IMAGE_TYPES, *VIDEO_TYPES],
                        label_visibility="collapsed")

if file is None:
    st.markdown(
        '<div class="steps">'
        '<div class="step"><div class="ico" style="background:var(--violet)">⬆️</div>'
        '<b>Upload</b><span>Drop a photo or a video of traffic above.</span></div>'
        '<div class="step"><div class="ico" style="background:var(--teal)">🎚️</div>'
        '<b>Adjust</b><span>Set the score and frame options in the sidebar.</span></div>'
        '<div class="step"><div class="ico" style="background:var(--pink)">▶️</div>'
        '<b>Start</b><span>Review the plates and download the results.</span></div>'
        '</div>', unsafe_allow_html=True)
else:
    start = st.button("Start detection", type="primary", icon=":material/play_arrow:")
    if file.name.lower().endswith(IMAGE_TYPES):
        show_image(file, min_score, start)
    else:
        show_video(file, min_score, skip, use_area, start)