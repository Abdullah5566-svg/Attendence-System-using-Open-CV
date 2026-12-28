import os, sys, csv, subprocess, base64
from pathlib import Path
from datetime import date, timedelta, datetime
import cv2, numpy as np, streamlit as st
import face, db
from config import THRESH

BASE = Path(__file__).resolve().parent

st.set_page_config(page_title="FaceID", page_icon="🎓", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------- styles ----------------
BASE_CSS = """
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {display: none !important;}
header[data-testid="stHeader"], [data-testid="stToolbar"], footer {display: none;}
.block-container {padding: 2.2rem 2.5rem 2.2rem calc(70px + 2.5rem); max-width: 1300px;}

.st-key-rail {
    position: fixed; top: 0; left: 0; height: 100vh; z-index: 1000;
    width: 70px !important; box-sizing: border-box; padding: 18px 12px;
    gap: 6px !important; background: #000; border-right: 1px solid #1F1F23;
    overflow: hidden; transition: width .2s ease, box-shadow .2s ease;}
.st-key-rail:hover {width: 240px !important; box-shadow: 12px 0 32px rgba(0,0,0,.6);}

.brand {display: flex; align-items: center; gap: 12px; padding: 0 0 18px 5px;
        white-space: nowrap; overflow: hidden;}
.brand .logo {flex: 0 0 34px; height: 34px; border-radius: 9px; background: #fff;
        color: #000; font-weight: 800; display: flex; align-items: center;
        justify-content: center;}
.brand .name {font-weight: 650; font-size: 1.05rem; color: #fff; max-width: 0;
        opacity: 0; overflow: hidden; transition: max-width .2s ease, opacity .15s ease;}
.st-key-rail:hover .brand .name {max-width: 150px; opacity: 1;}

.st-key-rail .stButton {width: 100%;}
.st-key-rail .stButton > button {
    display: flex !important; align-items: center; justify-content: flex-start !important;
    gap: 14px; width: 100%; min-height: 44px; height: 44px; padding: 0 0 0 11px !important;
    border-radius: 10px; border: 1px solid transparent !important;
    background: transparent !important; color: #9A9AA0 !important;
    box-shadow: none !important; overflow: hidden; white-space: nowrap;}
.st-key-rail .stButton > button::before {
    content: ""; flex: 0 0 22px; width: 22px; height: 22px; background: currentColor;
    -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
    -webkit-mask-position: center; mask-position: center;
    -webkit-mask-size: contain; mask-size: contain;}
.st-key-rail .stButton > button > div {
    max-width: 0; opacity: 0; overflow: hidden; justify-content: flex-start !important;
    transition: max-width .2s ease, opacity .15s ease;}
.st-key-rail:hover .stButton > button > div {max-width: 170px; opacity: 1;}
.st-key-rail .stButton > button p {
    margin: 0; font-size: .95rem; font-weight: 500; text-align: left;
    color: inherit !important;}
.st-key-rail .stButton > button:hover {background: #141416 !important; color: #fff !important;}
.st-key-rail .stButton > button[kind="primary"],
.st-key-rail .stButton > button[data-testid="stBaseButton-primary"] {
    background: #1C1C20 !important; color: #fff !important;
    border-color: #2A2A30 !important;}

.pg-title {font-size: 1.65rem; font-weight: 650; margin: 0; color: #fff;}
.pg-sub {color: #8A8A8F; margin: 2px 0 26px 0;}
div[data-testid="stMetric"] {background: #111113; border: 1px solid #1F1F23;
    border-radius: 12px; padding: 16px 20px;}
div[data-testid="stMetricLabel"] {color: #8A8A8F;}
.stButton > button, .stDownloadButton > button {border-radius: 8px; font-weight: 600;}
.pill {display: inline-block; padding: 3px 12px; border-radius: 999px;
       font-size: .8rem; font-weight: 600;}
.pill.on {background: rgba(34,197,94,.15); color: #4ade80;}
.pill.off {background: #1C1C20; color: #9A9AA0;}
"""

PAGES = [  # (label, key, icon paths)
    ("Dashboard", "dashboard",
     "<rect width='7' height='9' x='3' y='3' rx='1'/>"
     "<rect width='7' height='5' x='14' y='3' rx='1'/>"
     "<rect width='7' height='9' x='14' y='12' rx='1'/>"
     "<rect width='7' height='5' x='3' y='16' rx='1'/>"),
    ("Mark Attendance", "mark",
     "<path d='m16 11 2 2 4-4'/>"
     "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
     "<circle cx='9' cy='7' r='4'/>"),
    ("Enroll Student", "enroll",
     "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
     "<circle cx='9' cy='7' r='4'/>"
     "<line x1='19' x2='19' y1='8' y2='14'/><line x1='22' x2='16' y1='11' y2='11'/>"),
    ("Students", "students",
     "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
     "<circle cx='9' cy='7' r='4'/>"
     "<path d='M22 21v-2a4 4 0 0 0-3-3.87'/><path d='M16 3.13a4 4 0 0 1 0 7.75'/>"),
    ("Reports", "reports",
     "<path d='M3 3v18h18'/><path d='M18 17V9'/><path d='M13 17V5'/>"
     "<path d='M8 17v-3'/>"),
]


def icon_rule(key, inner):
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
           "stroke='black' stroke-width='2' stroke-linecap='round' "
           f"stroke-linejoin='round'>{inner}</svg>")
    url = f'url("data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}")'
    return (f".st-key-nav_{key} button::before "
            f"{{-webkit-mask-image:{url}; mask-image:{url};}}")


css = BASE_CSS + "".join(icon_rule(k, svg) for _, k, svg in PAGES)
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------- helpers ----------------
@st.cache_resource
def model():
    return face.load_model()


def header(title, sub):
    st.markdown(f'<h1 class="pg-title">{title}</h1><p class="pg-sub">{sub}</p>',
                unsafe_allow_html=True)


def live_running():
    p = st.session_state.get("proc")
    return p is not None and p.poll() is None


def log_visit():
    if st.session_state.get("logged"):
        return
    h = st.context.headers
    ip = h.get("Cf-Connecting-Ip") or h.get("X-Forwarded-For") or "local"
    with open(BASE / "visits.csv", "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(timespec="seconds"),
            ip.split(",")[0].strip(),
            h.get("User-Agent", "")[:120]])
    st.session_state.logged = True


log_visit()

# ---------------- login (two roles) ----------------
ADMIN_PW = os.environ.get("APP_PASSWORD")
STUDENT_PW = os.environ.get("ENROLL_PASSWORD")

if "role" not in st.session_state:
    st.session_state.role = None

if st.session_state.role is None:
    if not ADMIN_PW and not STUDENT_PW:
        st.error("No passwords configured. Add APP_PASSWORD and "
                 "ENROLL_PASSWORD to .streamlit/secrets.toml.")
        st.stop()
    pw = st.text_input("Password", type="password")
    if pw:
        if ADMIN_PW and pw == ADMIN_PW:
            st.session_state.role = "admin"
            st.rerun()
        elif STUDENT_PW and pw == STUDENT_PW:
            st.session_state.role = "student"
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()

is_admin = st.session_state.role == "admin"
visible = PAGES if is_admin else [p for p in PAGES if p[1] == "enroll"]

# ---------------- nav rail ----------------
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if st.session_state.page not in [p[0] for p in visible]:
    st.session_state.page = visible[0][0]

with st.container(key="rail"):
    st.markdown('<div class="brand"><span class="logo">F</span>'
                '<span class="name">FaceID</span></div>', unsafe_allow_html=True)
    for label, key, _ in visible:
        active = st.session_state.page == label
        if st.button(label, key=f"nav_{key}", use_container_width=True,
                     type="primary" if active else "secondary"):
            st.session_state.page = label
            st.rerun()

page = st.session_state.page
today = date.today()
today_s = today.isoformat()

# ---------------- Dashboard ----------------
if page == "Dashboard":
    header("Dashboard", today.strftime("%A, %d %B %Y"))
    start = today - timedelta(days=6)
    rng = db.get_attendance_range(start.isoformat(), today_s)
    students = db.get_students()
    present = rng[rng["Date"] == today_s]
    absent = students[~students["Name"].isin(present["Name"])]
    rate = round(len(present) / len(students) * 100) if len(students) else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Enrolled", len(students))
    c2.metric("Present today", len(present))
    c3.metric("Absent today", len(absent))
    c4.metric("Attendance rate", f"{rate}%")

    st.markdown("&nbsp;")
    st.subheader("Last 7 days")
    days = [(start + timedelta(i)).isoformat() for i in range(7)]
    trend = rng.groupby("Date").size().reindex(days, fill_value=0)
    st.bar_chart(trend, height=240, color="#6366F1")

    left, right = st.columns(2)
    with left:
        st.subheader("Checked in")
        st.dataframe(present[["Name", "Time"]], use_container_width=True,
                     hide_index=True)
    with right:
        st.subheader("Not yet checked in")
        st.dataframe(absent[["Name"]], use_container_width=True,
                     hide_index=True)
    st.download_button("Download today's CSV", present.to_csv(index=False),
                       file_name=f"attendance_{today_s}.csv", mime="text/csv",
                       disabled=present.empty)

# ---------------- Mark Attendance ----------------
elif page == "Mark Attendance":
    header("Mark Attendance",
           "Live recognition with blink and head-turn verification.")
    running = live_running()
    log_path = BASE / "recognize.log"
    st.markdown(f'<span class="pill {"on" if running else "off"}">'
                f'{"● Running" if running else "○ Stopped"}</span>',
                unsafe_allow_html=True)
    st.markdown("&nbsp;")

    b1, b2 = st.columns([1, 1])
    with b1:
        if not running:
            if st.button("Start live recognition", type="primary",
                         icon=":material/play_arrow:"):
                log = open(log_path, "w")
                st.session_state.proc = subprocess.Popen(
                    [sys.executable, "-u", str(BASE / "recognize.py")],
                    cwd=str(BASE), stdout=log, stderr=subprocess.STDOUT)
                st.rerun()
        else:
            if st.button("Stop", icon=":material/stop:"):
                st.session_state.proc.terminate()
                st.rerun()
    with b2:
        st.button("Refresh status", icon=":material/refresh:")

    if running:
        st.caption("Model loading takes 10-20 seconds, then a camera window "
                   "opens. If you don't see it, check the taskbar or Alt+Tab.")
    else:
        st.caption("Opens the camera window on this computer. Press Q in that "
                   "window or Stop here to end it.")

    with st.expander("Recognition log"):
        if log_path.exists():
            lines = log_path.read_text(errors="ignore").splitlines()[-25:]
            st.code("\n".join(lines) or "(empty)")
        else:
            st.caption("No log yet.")

    st.divider()
    st.subheader("Manual entry")
    st.caption("Skips the liveness check. Use for exceptions only.")
    students = db.get_students()
    if students.empty:
        st.info("No students enrolled.")
    else:
        who = st.selectbox("Student", students["Name"])
        if st.button("Mark present"):
            done = db.get_attendance_range(today_s, today_s)
            if who in done["Name"].values:
                st.warning(f"{who} is already marked today.")
            else:
                sid = int(students.loc[students["Name"] == who, "ID"].iloc[0])
                db.mark_present(sid)
                st.success(f"{who} marked present.")

# ---------------- Enroll ----------------
elif page == "Enroll Student":
    header("Enroll Student", "One clear, well-lit photo facing the camera.")
    if is_admin and live_running():
        st.warning("Live recognition is running and may be using the camera "
                   "on this computer. Stop it before enrolling here.")
    name = st.text_input("Your name")
    shot = st.camera_input("Photo", label_visibility="collapsed")
    if st.button("Enroll", type="primary"):
        existing = db.get_students()["Name"].str.lower().tolist()
        if not name.strip():
            st.error("Enter a name.")
        elif name.strip().lower() in existing:
            st.error("That name is already enrolled. Use a unique name.")
        elif shot is None:
            st.error("Take a photo.")
        else:
            model()
            img = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8),
                               cv2.IMREAD_COLOR)
            r = face.get_embedding(img)
            if r is None:
                st.error("Exactly one face must be visible. Retake.")
            else:
                _, _, matrix = db.load_all()
                if face.match(r[0], matrix, THRESH):
                    st.error("This face is already enrolled.")
                else:
                    db.add_student(name.strip(), r[0].astype(np.float32))
                    st.success(f"Enrolled {name.strip()}.")

# ---------------- Students ----------------
elif page == "Students":
    header("Students", "Manage enrolled students.")
    students = db.get_students()
    q = st.text_input("Search", placeholder="Search by name",
                      label_visibility="collapsed")
    view = students[students["Name"].str.contains(q, case=False, na=False)] \
        if q else students
    st.dataframe(view, use_container_width=True, hide_index=True)
    if not students.empty:
        st.divider()
        st.subheader("Remove student")
        who = st.selectbox("Student", students["Name"],
                           label_visibility="collapsed")
        ok = st.checkbox("Delete this student and their attendance history")
        if st.button("Delete", disabled=not ok):
            sid = int(students.loc[students["Name"] == who, "ID"].iloc[0])
            db.delete_student(sid)
            st.rerun()

# ---------------- Reports ----------------
else:
    header("Reports", "Attendance over a date range.")
    rng_sel = st.date_input("Range",
                            value=(today - timedelta(days=29), today))
    if len(rng_sel) != 2:
        st.stop()
    s, e = rng_sel
    recs = db.get_attendance_range(s.isoformat(), e.isoformat())
    students = db.get_students()
    sessions = recs["Date"].nunique()

    tab1, tab2 = st.tabs(["Summary", "Records"])
    with tab1:
        counts = recs.groupby("Name").size().rename("Days present").reset_index()
        summary = students[["Name"]].merge(counts, on="Name", how="left")
        summary["Days present"] = summary["Days present"].fillna(0).astype(int)
        summary["Attendance"] = (summary["Days present"] / sessions * 100) \
            if sessions else 0.0
        st.caption(f"{sessions} session day(s) with at least one check-in "
                   "in this range.")
        st.dataframe(
            summary, use_container_width=True, hide_index=True,
            column_config={"Attendance": st.column_config.ProgressColumn(
                "Attendance", min_value=0, max_value=100, format="%d%%")})
        st.download_button("Download summary CSV",
                           summary.to_csv(index=False),
                           file_name=f"summary_{s}_{e}.csv", mime="text/csv")
    with tab2:
        st.dataframe(recs, use_container_width=True, hide_index=True)
        st.download_button("Download records CSV", recs.to_csv(index=False),
                           file_name=f"records_{s}_{e}.csv", mime="text/csv",
                           disabled=recs.empty)