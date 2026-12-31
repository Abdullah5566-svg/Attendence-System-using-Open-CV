import csv
import hmac
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter
from datetime import date, datetime, timedelta
from functools import wraps
from io import StringIO

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, redirect, render_template_string,
                   request, session, url_for)

import config as C
import fingerprint
from core import AttendanceLog, FaceDetector, FaceRecognizer, StudentRegistry

# ------------------------------------------------------------------ setup
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

detector = FaceDetector()
registry = StudentRegistry(detector)
recognizer = FaceRecognizer()
log = AttendanceLog()
try:
    recognizer.load()
except Exception:
    pass
threading.Thread(target=recognizer.warm_up, daemon=True).start()

detect_lock = threading.Lock()
train_lock = threading.Lock()
scan_proc = None


def load_passwords():
    data = {}
    for path in (C.BASE / "secrets.toml", C.BASE / ".streamlit" / "secrets.toml"):
        if path.exists():
            try:
                with open(path, "rb") as f:
                    data = tomllib.load(f)
            except Exception as e:
                print("Could not read", path, e)
            break
    admin = data.get("APP_PASSWORD") or os.environ.get("APP_PASSWORD")
    student = data.get("ENROLL_PASSWORD") or os.environ.get("ENROLL_PASSWORD")
    return admin, student


ADMIN_PW, STUDENT_PW = load_passwords()
if not ADMIN_PW and not STUDENT_PW:
    print("WARNING: no passwords configured. Add APP_PASSWORD and "
          "ENROLL_PASSWORD to secrets.toml. Nobody can log in until then.")

# ------------------------------------------------------------------ auth
FAILS = {}


def client_ip():
    ip = (request.headers.get("Cf-Connecting-Ip")
          or request.headers.get("X-Forwarded-For")
          or request.remote_addr or "?")
    return ip.split(",")[0].strip()


def blocked(ip):
    n, t = FAILS.get(ip, (0, 0))
    if time.time() - t > 300:
        FAILS.pop(ip, None)
        return False
    return n >= 5


def role():
    return session.get("role")


def guard(admin_only=True, api=False):
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            r = role()
            if r is None:
                if api:
                    return jsonify(ok=False, error="Not logged in."), 401
                return redirect(url_for("login"))
            if admin_only and r != "admin":
                if api:
                    return jsonify(ok=False, error="Not allowed."), 403
                return redirect(url_for("enroll"))
            return fn(*a, **kw)
        return wrapper
    return deco


@app.before_request
def track_visit():
    if request.path.startswith("/api/") or session.get("logged"):
        return
    session["logged"] = True
    with open(C.VISITS_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(timespec="seconds"), client_ip(),
            request.headers.get("User-Agent", "")[:120]])


fingerprint.init(app, guard, registry, log)

# ------------------------------------------------------------------ views
SVG = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" '
       'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
       'stroke-linejoin="round">{}</svg>')
ICONS = {
    "dashboard": SVG.format(
        "<rect width='7' height='9' x='3' y='3' rx='1'/>"
        "<rect width='7' height='5' x='14' y='3' rx='1'/>"
        "<rect width='7' height='9' x='14' y='12' rx='1'/>"
        "<rect width='7' height='5' x='3' y='16' rx='1'/>"),
    "mark": SVG.format(
        "<path d='m16 11 2 2 4-4'/>"
        "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
        "<circle cx='9' cy='7' r='4'/>"),
    "enroll": SVG.format(
        "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
        "<circle cx='9' cy='7' r='4'/>"
        "<line x1='19' x2='19' y1='8' y2='14'/>"
        "<line x1='22' x2='16' y1='11' y2='11'/>"),
    "students": SVG.format(
        "<path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/>"
        "<circle cx='9' cy='7' r='4'/>"
        "<path d='M22 21v-2a4 4 0 0 0-3-3.87'/>"
        "<path d='M16 3.13a4 4 0 0 1 0 7.75'/>"),
    "reports": SVG.format(
        "<path d='M3 3v18h18'/><path d='M18 17V9'/><path d='M13 17V5'/>"
        "<path d='M8 17v-3'/>"),
    "logout": SVG.format(
        "<path d='M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4'/>"
        "<polyline points='16 17 21 12 16 7'/>"
        "<line x1='21' x2='9' y1='12' y2='12'/>"),
}

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#0A0A0A;color:#EDEDED;font-family:"Segoe UI",system-ui,sans-serif;font-size:15px}
a{color:inherit}
.rail{position:fixed;top:0;bottom:0;left:0;width:68px;background:#000;border-right:1px solid #1F1F23;
 padding:16px 12px;display:flex;flex-direction:column;gap:6px;overflow:hidden;
 transition:width .2s ease,box-shadow .2s ease;z-index:50}
.rail:hover{width:240px;box-shadow:12px 0 32px rgba(0,0,0,.6)}
.brand{display:flex;align-items:center;gap:12px;padding:0 0 16px 5px;white-space:nowrap}
.logo{flex:0 0 34px;height:34px;border-radius:9px;background:#fff;color:#000;font-weight:800;
 display:flex;align-items:center;justify-content:center}
.brand .lbl{font-weight:650;font-size:1.05rem;color:#fff}
.nav{display:flex;align-items:center;gap:14px;height:44px;padding:0 0 0 11px;border-radius:10px;
 color:#9A9AA0;text-decoration:none;white-space:nowrap;border:1px solid transparent}
.nav svg{flex:0 0 22px}
.nav:hover{background:#141416;color:#fff}
.nav.on{background:#1C1C20;color:#fff;border-color:#2A2A30}
.lbl{opacity:0;transition:opacity .15s}
.rail:hover .lbl{opacity:1}
.spacer{flex:1}
main{margin-left:68px;padding:40px 44px 60px;max-width:1360px}
main.solo{margin:0 auto;max-width:380px;padding-top:12vh}
.title{margin:0;font-size:1.65rem;font-weight:650;color:#fff}
.sub{color:#8A8A8F;margin:4px 0 26px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:22px}
.card{background:#111113;border:1px solid #1F1F23;border-radius:12px;padding:16px 20px}
.card span{color:#8A8A8F;font-size:.85rem}
.card b{display:block;font-size:1.8rem;margin-top:4px;color:#fff;font-weight:600}
.panel{background:#111113;border:1px solid #1F1F23;border-radius:12px;padding:18px 20px;margin-bottom:20px}
.panel h2{margin:0 0 12px;font-size:1.05rem;color:#fff;font-weight:600}
.cols{display:grid;grid-template-columns:1.4fr 1fr;gap:20px}
table{width:100%;border-collapse:collapse}
th{color:#8A8A8F;font-weight:500;text-align:left;font-size:.85rem}
th,td{padding:9px 6px;border-bottom:1px solid #1F1F23}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;font-weight:600}
.ok{background:rgba(34,197,94,.15);color:#4ade80}
.no{background:rgba(239,68,68,.15);color:#f87171}
.warn{background:rgba(245,158,11,.15);color:#fbbf24}
.off{background:#1C1C20;color:#9A9AA0}
.empty{color:#8A8A8F;text-align:center}
input,select{background:#0A0A0A;color:#EDEDED;border:1px solid #1F1F23;border-radius:8px;padding:10px 14px;font:inherit;width:100%}
input:focus,select:focus{outline:none;border-color:#6366F1}
.lab{display:block;color:#8A8A8F;font-size:.85rem;margin-bottom:6px}
.btn{display:inline-block;background:#111113;color:#EDEDED;border:1px solid #1F1F23;border-radius:8px;
 padding:9px 16px;font:inherit;font-weight:600;cursor:pointer;text-decoration:none}
.btn:hover{background:#1C1C20}
.btn.primary{background:#6366F1;border-color:#6366F1;color:#fff}
.btn.primary:hover{background:#5558e6}
.btn.danger{color:#f87171}
.btn:disabled{opacity:.5;cursor:not-allowed}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.msg{display:none;padding:10px 14px;border-radius:8px;margin:14px 0;font-size:.92rem}
.msg.good{background:rgba(34,197,94,.12);color:#4ade80}
.msg.bad{background:rgba(239,68,68,.12);color:#f87171}
pre.log{background:#0A0A0A;border:1px solid #1F1F23;border-radius:8px;padding:12px;max-height:240px;
 overflow:auto;color:#9A9AA0;font-size:.8rem;margin:0;white-space:pre-wrap}
.bars{display:flex;align-items:flex-end;gap:14px;height:210px}
.col{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;gap:6px}
.col i{font-style:normal;color:#8A8A8F;font-size:.8rem}
.col span{color:#8A8A8F;font-size:.8rem}
.fill{width:100%;max-width:56px;background:#6366F1;border-radius:6px 6px 0 0;min-height:3px}
video{width:100%;max-width:520px;border-radius:12px;background:#000;transform:scaleX(-1);border:1px solid #1F1F23;display:block}
.progress{height:8px;background:#1C1C20;border-radius:999px;overflow:hidden;max-width:520px;margin-top:14px}
.progress div{height:100%;width:0;background:#6366F1;transition:width .2s}
.progress.sm{display:inline-block;width:120px;margin:0 8px 0 0;vertical-align:middle}
@media(max-width:860px){.cards{grid-template-columns:1fr 1fr}.cols{grid-template-columns:1fr}main{padding:28px 18px 60px 86px}}
"""

BASE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FaceID Attendance</title>
{% if refresh %}<meta http-equiv="refresh" content="{{ refresh }}">{% endif %}
<style>{% raw %}""" + CSS + """{% endraw %}</style>
<script>
const $ = s => document.querySelector(s);
async function post(url, data) {
  const r = await fetch(url, {method: "POST", body: new URLSearchParams(data || {})});
  if (r.status === 401) { location.href = "/login"; return {ok: false, error: "Session expired."}; }
  return r.json();
}
function msg(text, ok) {
  const e = $("#msg"); if (!e) return;
  e.textContent = text; e.className = "msg " + (ok ? "good" : "bad"); e.style.display = "block";
}
</script></head><body>
{% if role %}
<nav class="rail">
  <div class="brand"><span class="logo">F</span><span class="lbl">FaceID</span></div>
  {% if role == 'admin' %}
  <a class="nav {{ 'on' if active == 'dashboard' }}" href="/">{{ icons.dashboard|safe }}<span class="lbl">Dashboard</span></a>
  <a class="nav {{ 'on' if active == 'mark' }}" href="/mark">{{ icons.mark|safe }}<span class="lbl">Mark Attendance</span></a>
  {% endif %}
  <a class="nav {{ 'on' if active == 'enroll' }}" href="/enroll">{{ icons.enroll|safe }}<span class="lbl">Enroll Student</span></a>
  {% if role == 'admin' %}
  <a class="nav {{ 'on' if active == 'students' }}" href="/students">{{ icons.students|safe }}<span class="lbl">Students</span></a>
  <a class="nav {{ 'on' if active == 'reports' }}" href="/reports">{{ icons.reports|safe }}<span class="lbl">Reports</span></a>
  {% endif %}
  <div class="spacer"></div>
  <a class="nav" href="/logout">{{ icons.logout|safe }}<span class="lbl">Log out</span></a>
</nav>
<main>
{% else %}<main class="solo">{% endif %}
<!--CONTENT-->
</main></body></html>"""

LOGIN = """
<h1 class="title">FaceID</h1><p class="sub">Sign in to continue</p>
{% if error %}<div class="msg bad" style="display:block">{{ error }}</div>{% endif %}
<form method="post">
  <input type="password" name="password" placeholder="Password" autofocus required>
  <div style="height:12px"></div>
  <button class="btn primary" type="submit" style="width:100%">Sign in</button>
</form>
"""

DASHBOARD = """
<h1 class="title">Dashboard</h1><p class="sub">{{ pretty }}</p>
<div class="cards">
  <div class="card"><span>Enrolled</span><b>{{ enrolled }}</b></div>
  <div class="card"><span>Present today</span><b>{{ present|length }}</b></div>
  <div class="card"><span>Absent today</span><b>{{ absent|length }}</b></div>
  <div class="card"><span>Attendance rate</span><b>{{ rate }}%</b></div>
</div>
<div class="panel"><h2>Last 7 days</h2>
  <div class="bars">
  {% for b in bars %}<div class="col"><i>{{ b.n }}</i><div class="fill" style="height:{{ b.h }}px"></div><span>{{ b.label }}</span></div>{% endfor %}
  </div></div>
<div class="cols">
  <div class="panel"><h2>Checked in</h2>
    <table><tr><th>Name</th><th>Time</th><th>Method</th></tr>
    {% for r in present %}<tr><td>{{ r.name }}</td><td>{{ r.time }}</td>
      <td><span class="pill {{ 'ok' if r.method == 'Face' else 'warn' }}">{{ r.method }}</span></td></tr>
    {% else %}<tr><td colspan="3" class="empty">No one marked yet</td></tr>{% endfor %}
    </table></div>
  <div class="panel"><h2>Not yet checked in</h2>
    <table><tr><th>Name</th><th>Status</th></tr>
    {% for s in absent %}<tr><td>{{ s }}</td><td><span class="pill no">Absent</span></td></tr>
    {% else %}<tr><td colspan="2" class="empty">Everyone is present</td></tr>{% endfor %}
    </table></div>
</div>
<a class="btn" href="/export?kind=records&start={{ today }}&end={{ today }}">Download today's CSV</a>
"""

MARK = """
<h1 class="title">Mark Attendance</h1>
<p class="sub">Live face scan in an OpenCV camera window on this computer.</p>
<div class="panel">
  <div class="row">
    <span id="pill" class="pill off">○ Stopped</span>
    <button id="startBtn" class="btn primary">Start live scan</button>
    <button id="stopBtn" class="btn" style="display:none">Stop</button>
  </div>
  <p class="sub" style="margin:12px 0 0">The window opens on the computer that has the webcam.
  Press Q in it, or Stop here, to end the scan. Model loading takes a few seconds.</p>
  <div id="msg" class="msg"></div>
  <h2 style="margin:18px 0 8px">Scan log</h2>
  <pre id="log" class="log">(empty)</pre>
</div>
<div class="panel"><h2>Manual entry</h2>
  <p class="sub" style="margin:0 0 12px">Recorded with method "Manual", without face verification.</p>
  {% if students %}
  <div class="row">
    <select id="who" style="max-width:320px">{% for s in students %}<option>{{ s }}</option>{% endfor %}</select>
    <button id="manual" class="btn">Mark present</button>
  </div>
  {% else %}<p class="sub">No students enrolled.</p>{% endif %}
</div>
<div class="panel"><h2>Fingerprint attendance</h2>
  <p class="sub" style="margin:0 0 12px">Use when face recognition fails. Check the student is present first.</p>
  <div class="row">
    <input id="fpId" placeholder="Student ID" style="max-width:320px">
    <button id="fpEnable" class="btn primary">Enable fingerprint</button>
  </div>
  <h2 style="margin:22px 0 8px">Phone login (once per student)</h2>
  <div class="row">
    <input id="accId" placeholder="Student ID" style="max-width:160px">
    <select id="accName" style="max-width:220px">{% for s in students %}<option>{{ s }}</option>{% endfor %}</select>
    <input id="accPw" type="password" placeholder="Password (6+)" style="max-width:200px" autocomplete="new-password">
    <button id="accSave" class="btn">Save login</button>
  </div>
  <div id="fpMsg" class="msg"></div>
</div>
<script>
async function fp(url, data) {
  const r = await post(url, data), e = $("#fpMsg");
  e.textContent = r.ok ? r.message : r.error;
  e.className = "msg " + (r.ok ? "good" : "bad"); e.style.display = "block";
}
$("#fpEnable").onclick = () => fp("/api/fingerprint/enable", {student_id: $("#fpId").value});
$("#accSave").onclick = () => fp("/api/fingerprint/account",
  {student_id: $("#accId").value, name: $("#accName").value, password: $("#accPw").value});
async function refresh() {
  const r = await (await fetch("/api/scan/status")).json();
  $("#pill").className = "pill " + (r.running ? "ok" : "off");
  $("#pill").textContent = r.running ? "● Running" : "○ Stopped";
  $("#startBtn").style.display = r.running ? "none" : "";
  $("#stopBtn").style.display = r.running ? "" : "none";
  $("#log").textContent = r.log || "(empty)";
}
$("#startBtn").onclick = async () => {
  const r = await post("/api/scan/start");
  if (!r.ok) msg(r.error, false); else $("#msg").style.display = "none";
  setTimeout(refresh, 800);
};
$("#stopBtn").onclick = async () => { await post("/api/scan/stop"); setTimeout(refresh, 500); };
const m = $("#manual");
if (m) m.onclick = async () => {
  const r = await post("/api/manual", {name: $("#who").value});
  msg(r.ok ? r.message : r.error, r.ok);
};
setInterval(refresh, 3000); refresh();
</script>
"""

ENROLL = """
<h1 class="title">Enroll Student</h1>
<p class="sub">Face the camera and turn your head slowly while photos are captured.</p>
<div class="panel" style="max-width:580px">
  <label class="lab">Name</label>
  <input id="name" maxlength="40" placeholder="Student name" autocomplete="off">
  <div style="height:16px"></div>
  <video id="cam" autoplay playsinline muted></video>
  <div class="progress"><div id="bar"></div></div>
  <div id="msg" class="msg"></div>
  <div class="row" style="margin-top:14px"><button id="go" class="btn primary">Start enrollment</button></div>
</div>
<script>
const PER = {{ per }};
const video = $("#cam");
const canvas = document.createElement("canvas");
let stream = null, busy = false;
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}, audio: false});
    video.srcObject = stream;
  } catch (e) {
    msg("Camera unavailable. Open this page through https:// or http://localhost and allow camera access.", false);
  }
})();
$("#go").onclick = async () => {
  if (busy) return;
  const name = $("#name").value.trim();
  if (!name) { msg("Enter a name.", false); return; }
  if (!stream) { msg("Camera is not ready.", false); return; }
  busy = true; $("#go").disabled = true;
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  let saved = 0, tries = 0, failed = false;
  $("#bar").style.width = "0%";
  while (saved < PER && tries < PER * 4) {
    tries++;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await new Promise(r => canvas.toBlob(r, "image/jpeg", 0.9));
    const fd = new FormData();
    fd.append("name", name); fd.append("frame", blob, "f.jpg");
    let r;
    try { r = await (await fetch("/api/enroll/frame", {method: "POST", body: fd})).json(); }
    catch (e) { msg("Connection lost.", false); failed = true; break; }
    if (!r.ok) {
      msg(r.error, false);
      if (r.fatal) { failed = true; break; }
      await sleep(400); continue;
    }
    saved++;
    $("#bar").style.width = (saved / PER * 100) + "%";
    msg("Captured " + saved + "/" + PER + ". Keep turning your head slowly.", true);
    await sleep(300);
  }
  if (!failed && saved >= PER) {
    msg("Photos saved. Training the model...", true);
    const t = await post("/api/train");
    if (t.ok) msg("Enrolled. Model trained, threshold " + t.report.threshold + " (" + t.report.mode + ").", true);
    else msg("Photos saved, but training failed: " + t.error, false);
  } else if (!failed) {
    msg("Not enough clear face photos. Improve the lighting and try again.", false);
  }
  busy = false; $("#go").disabled = false;
};
</script>
"""

STUDENTS = """
<h1 class="title">Students</h1><p class="sub">Registered students and the recognition model.</p>
<div class="panel"><h2>Model</h2>
  {% if meta %}
  <p style="margin:0 0 10px">Recognizer <b>{{ meta.backend or 'lbph' }}</b>.
  Trained on {{ meta.report.students }} student(s), {{ meta.report.photos }} photos.
  Threshold <b>{{ meta.report.threshold }}</b> ({{ meta.report.mode }}).
  Validation accuracy <b>{{ (meta.report.validation_accuracy * 100)|round|int }}%</b>.</p>
  {% else %}<p style="margin:0 0 10px">No trained model yet.</p>{% endif %}
  {% if wrong %}<p style="margin:0 0 10px"><span class="pill warn">Trained with a different recognizer. Retrain.</span></p>{% endif %}
  {% if stale %}<p style="margin:0 0 10px"><span class="pill warn">Students changed since last training</span></p>{% endif %}
  <button id="retrain" class="btn primary">Retrain model</button>
  <div id="msg" class="msg"></div>
</div>
<div class="panel"><h2>Registered</h2>
  <table><tr><th>Name</th><th>Photos</th><th></th></tr>
  {% for s in items %}<tr><td>{{ s.name }}</td><td>{{ s.photos }}</td>
    <td style="text-align:right"><button class="btn danger" data-name="{{ s.name }}">Delete</button></td></tr>
  {% else %}<tr><td colspan="3" class="empty">No students enrolled</td></tr>{% endfor %}
  </table></div>
<script>
$("#retrain").onclick = async () => {
  $("#retrain").disabled = true; msg("Training...", true);
  const r = await post("/api/train");
  if (r.ok) { msg("Model trained.", true); setTimeout(() => location.reload(), 800); }
  else { msg(r.error, false); $("#retrain").disabled = false; }
};
document.querySelectorAll("[data-name]").forEach(b => b.onclick = async () => {
  if (!confirm("Delete " + b.dataset.name + " and their photos?")) return;
  const r = await post("/api/students/delete", {name: b.dataset.name});
  msg(r.ok ? "Deleted." + (r.note ? " " + r.note : "") : r.error, r.ok);
  if (r.ok) setTimeout(() => location.reload(), 1200);
});
</script>
"""

REPORTS = """
<h1 class="title">Reports</h1><p class="sub">Attendance over a date range.</p>
<form method="get" class="row" style="margin-bottom:22px">
  <input type="date" name="start" value="{{ start }}" style="max-width:190px">
  <input type="date" name="end" value="{{ end }}" style="max-width:190px">
  <button class="btn primary" type="submit">View</button>
  <a class="btn" href="/export?kind=summary&start={{ start }}&end={{ end }}">Summary CSV</a>
  <a class="btn" href="/export?kind=records&start={{ start }}&end={{ end }}">Records CSV</a>
</form>
<div class="panel"><h2>Summary</h2>
  <p class="sub" style="margin:0 0 12px">{{ sessions }} session day(s) with at least one check-in in this range.</p>
  <table><tr><th>Name</th><th>Days present</th><th>Attendance</th></tr>
  {% for r in summary %}<tr><td>{{ r.name }}</td><td>{{ r.days }}</td>
    <td><div class="progress sm"><div style="width:{{ r.pct }}%"></div></div>{{ r.pct }}%</td></tr>
  {% else %}<tr><td colspan="3" class="empty">No students enrolled</td></tr>{% endfor %}
  </table></div>
<div class="panel"><h2>Records</h2>
  <table><tr><th>Date</th><th>Time</th><th>Name</th><th>Method</th></tr>
  {% for r in records %}<tr><td>{{ r.date }}</td><td>{{ r.time }}</td><td>{{ r.name }}</td>
    <td><span class="pill {{ 'ok' if r.method == 'Face' else 'warn' }}">{{ r.method }}</span></td></tr>
  {% else %}<tr><td colspan="4" class="empty">No records in this range</td></tr>{% endfor %}
  </table></div>
"""


def page(tpl, **ctx):
    return render_template_string(BASE.replace("<!--CONTENT-->", tpl), **ctx)


@app.context_processor
def inject():
    return dict(role=session.get("role"), icons=ICONS)


# ---------------------------------------------------------------- helpers
def day_data(day):
    students = registry.list_students()
    rows = {r["name"]: r for r in log.for_date(day.isoformat())}
    present = sorted((rows[s] for s in students if s in rows),
                     key=lambda r: r["time"])
    absent = [s for s in students if s not in rows]
    return students, present, absent


def parse_date(raw, default):
    try:
        return date.fromisoformat(raw or "")
    except ValueError:
        return default


def date_range():
    today = date.today()
    s = parse_date(request.args.get("start"), today - timedelta(days=29))
    e = parse_date(request.args.get("end"), today)
    return (e, s) if s > e else (s, e)


def report_data(s, e):
    students = registry.list_students()
    names = set(students)
    recs = [r for r in log.rows() if s.isoformat() <= r["date"] <= e.isoformat()]
    sessions = len({r["date"] for r in recs})
    counts = Counter(r["name"] for r in recs if r["name"] in names)
    summary = [{"name": n, "days": counts.get(n, 0),
                "pct": round(counts.get(n, 0) / sessions * 100) if sessions else 0}
               for n in students]
    return summary, recs, sessions


def model_meta():
    try:
        return json.loads(C.META_PATH.read_text())
    except Exception:
        return None


def scan_running():
    return scan_proc is not None and scan_proc.poll() is None


def retrain():
    if not train_lock.acquire(blocking=False):
        return {"ok": False, "error": "Training is already in progress."}
    try:
        return {"ok": True, "report": recognizer.train()}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        train_lock.release()


# ------------------------------------------------------------------ pages
@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if not ADMIN_PW and not STUDENT_PW:
        error = "No passwords configured. Add APP_PASSWORD and ENROLL_PASSWORD to secrets.toml."
    elif request.method == "POST":
        ip = client_ip()
        pw = request.form.get("password", "").encode()
        if blocked(ip):
            error = "Too many attempts. Wait 5 minutes."
        elif ADMIN_PW and hmac.compare_digest(pw, ADMIN_PW.encode()):
            session.clear()
            session["role"] = "admin"
            FAILS.pop(ip, None)
            return redirect(url_for("dashboard"))
        elif STUDENT_PW and hmac.compare_digest(pw, STUDENT_PW.encode()):
            session.clear()
            session["role"] = "student"
            FAILS.pop(ip, None)
            return redirect(url_for("enroll"))
        else:
            n, t = FAILS.get(ip, (0, time.time()))
            FAILS[ip] = (n + 1, t)
            error = "Wrong password."
    return page(LOGIN, error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@guard()
def dashboard():
    today = date.today()
    students, present, absent = day_data(today)
    start = today - timedelta(days=6)
    names = set(students)
    counts = Counter(r["date"] for r in log.rows()
                     if start.isoformat() <= r["date"] <= today.isoformat()
                     and r["name"] in names)
    days = [start + timedelta(days=i) for i in range(7)]
    peak = max([1] + [counts.get(d.isoformat(), 0) for d in days])
    bars = [{"label": d.strftime("%a"), "n": counts.get(d.isoformat(), 0),
             "h": round(counts.get(d.isoformat(), 0) / peak * 150)} for d in days]
    rate = round(len(present) / len(students) * 100) if students else 0
    return page(DASHBOARD, active="dashboard", refresh=15,
                pretty=today.strftime("%A, %d %B %Y"), today=today.isoformat(),
                enrolled=len(students), present=present, absent=absent,
                rate=rate, bars=bars)


@app.route("/mark")
@guard()
def mark():
    return page(MARK, active="mark", students=registry.list_students())


@app.route("/enroll")
@guard(admin_only=False)
def enroll():
    return page(ENROLL, active="enroll", per=C.PHOTOS_PER_STUDENT)


@app.route("/students")
@guard()
def students_page():
    names = registry.list_students()
    items = [{"name": n, "photos": registry.photo_count(n)} for n in names]
    meta = model_meta()
    trained = set(meta["labels"].values()) if meta else set()
    wrong = bool(meta) and meta.get("backend") != C.RECOGNIZER
    return page(STUDENTS, active="students", items=items, meta=meta,
                stale=(set(names) != trained), wrong=wrong)


@app.route("/reports")
@guard()
def reports():
    s, e = date_range()
    summary, records, sessions = report_data(s, e)
    return page(REPORTS, active="reports", start=s.isoformat(), end=e.isoformat(),
                summary=summary, records=records, sessions=sessions)


@app.route("/export")
@guard()
def export():
    s, e = date_range()
    summary, records, _ = report_data(s, e)
    buf = StringIO()
    w = csv.writer(buf)
    if request.args.get("kind") == "summary":
        w.writerow(["Name", "Days present", "Attendance %"])
        for r in summary:
            w.writerow([r["name"], r["days"], r["pct"]])
        fname = f"summary_{s}_{e}.csv"
    else:
        w.writerow(["Date", "Time", "Name", "Method"])
        for r in records:
            w.writerow([r["date"], r["time"], r["name"], r["method"]])
        fname = f"records_{s}_{e}.csv"
    return Response(buf.getvalue(), mimetype="text/csv", headers={
        "Content-Disposition": f"attachment; filename={fname}"})


# -------------------------------------------------------------------- API
@app.get("/api/scan/status")
@guard(api=True)
def scan_status():
    text = C.SCAN_LOG.read_text(errors="ignore") if C.SCAN_LOG.exists() else ""
    return jsonify(running=scan_running(),
                   log="\n".join(text.splitlines()[-15:]))


@app.post("/api/scan/start")
@guard(api=True)
def scan_start():
    global scan_proc
    if scan_running():
        return jsonify(ok=True)
    meta = model_meta()
    if (not meta or meta.get("backend") != C.RECOGNIZER
            or not C.MODEL_PATH.exists()):
        return jsonify(ok=False,
                       error="Train the model first (Students > Retrain model).")
    out = open(C.SCAN_LOG, "w")
    scan_proc = subprocess.Popen(
        [sys.executable, "-u", str(C.BASE / "scan.py")],
        cwd=str(C.BASE), stdout=out, stderr=subprocess.STDOUT)
    return jsonify(ok=True)


@app.post("/api/scan/stop")
@guard(api=True)
def scan_stop():
    if scan_running():
        scan_proc.terminate()
    return jsonify(ok=True)


@app.post("/api/manual")
@guard(api=True)
def manual():
    name = request.form.get("name", "")
    if name not in registry.list_students():
        return jsonify(ok=False, error="Unknown student.")
    new = log.mark(name, "Manual")
    return jsonify(ok=True, message=(f"{name} marked present." if new
                                     else f"{name} is already marked today."))


@app.post("/api/enroll/frame")
@guard(admin_only=False, api=True)
def enroll_frame():
    try:
        name = registry.clean(request.form.get("name", ""))
    except ValueError as e:
        return jsonify(ok=False, fatal=True, error=str(e))

    fresh = name != session.get("enrolling")
    if fresh and role() != "admin" and registry.photo_count(name) > 0:
        return jsonify(ok=False, fatal=True,
                       error="That name is already enrolled. Use a unique name.")
    if registry.photo_count(name) >= C.MAX_PHOTOS_PER_STUDENT:
        return jsonify(ok=False, fatal=True, error="Photo limit reached for this name.")

    f = request.files.get("frame")
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR) if f else None
    if img is None:
        return jsonify(ok=False, error="Bad image.")

    # the scanner mirrors its frames, so mirror browser frames the same way
    frame = cv2.flip(img, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    with detect_lock:
        box = detector.largest(gray)
        crop = detector.face_image(frame, box) if box is not None else None
    if crop is None:
        return jsonify(ok=False, error="No face found. Face the camera in good light.")
    if not recognizer.usable(crop):
        return jsonify(ok=False, error="Face not clear enough. Improve the lighting.")

    if fresh and recognizer.can_check_duplicates():
        who, _ = recognizer.predict(crop)
        if who and who != name:
            return jsonify(ok=False, fatal=True, error="This face is already enrolled.")

    session["enrolling"] = name
    return jsonify(ok=True, saved=registry.save_crop(name, crop))


@app.post("/api/train")
@guard(admin_only=False, api=True)
def api_train():
    return jsonify(retrain())


@app.post("/api/students/delete")
@guard(api=True)
def api_delete():
    try:
        name = registry.clean(request.form.get("name", ""))
    except ValueError as e:
        return jsonify(ok=False, error=str(e))
    registry.delete(name)
    if registry.list_students():
        res = retrain()
        note = "" if res["ok"] else "Retrain failed: " + res["error"]
        return jsonify(ok=True, note=note)
    recognizer.clear()
    return jsonify(ok=True, note="No students left; model removed.")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)