"""Fingerprint attendance from the student's phone (Expo Go app).

The teacher enables one student for a short time. The student logs in, the
phone checks the fingerprint, and the app reports success. The server trusts
that report; it cannot check the fingerprint itself.
"""
import ipaddress
import json
import secrets
import threading
import time
from datetime import date

from flask import jsonify, request
from werkzeug.security import check_password_hash, generate_password_hash

import config as C

_lock = threading.Lock()
_enabled = {}   # student_id -> expiry time
_tokens = {}    # token -> (student_id, expiry time)
_fails = {}     # ip -> (count, first failure time)


def _load():
    try:
        return json.loads(C.ACCOUNTS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _on_hotspot():
    # remote_addr only: forwarding headers can be faked by the phone
    try:
        ip = ipaddress.ip_address(request.remote_addr or "")
    except ValueError:
        return False
    return ip in ipaddress.ip_network(C.HOTSPOT_SUBNET)


def _fail(error, code=400):
    return jsonify(ok=False, error=error), code


def init(app, guard, registry, log):
    @app.before_request
    def only_phone_api_from_network():
        # the dashboard stays usable only from this laptop, as before
        local = request.remote_addr in ("127.0.0.1", "::1")
        if not local and not request.path.startswith("/api/phone/"):
            return _fail("Not allowed from this device.", 403)

    # ---------------------------------------------------------- teacher
    @app.post("/api/fingerprint/account")
    @guard(api=True)
    def fp_account():
        sid = request.form.get("student_id", "").strip().upper()
        name = request.form.get("name", "")
        password = request.form.get("password", "")
        if not sid or len(sid) > 30:
            return _fail("Enter a Student ID.", 200)
        if name not in registry.list_students():
            return _fail("Unknown student.", 200)
        if len(password) < 6:
            return _fail("Password needs at least 6 characters.", 200)
        with _lock:
            accounts = {k: v for k, v in _load().items() if v["name"] != name or k == sid}
            if sid in accounts and accounts[sid]["name"] != name:
                return _fail("That Student ID belongs to someone else.", 200)
            accounts[sid] = {"name": name, "password": generate_password_hash(password)}
            C.ACCOUNTS_PATH.write_text(json.dumps(accounts, indent=2), encoding="utf-8")
            for token, (owner, _) in list(_tokens.items()):
                if owner not in accounts or owner == sid:
                    del _tokens[token]
        return jsonify(ok=True, message=f"Phone login saved for {name} ({sid}).")

    @app.post("/api/fingerprint/enable")
    @guard(api=True)
    def fp_enable():
        sid = request.form.get("student_id", "").strip().upper()
        account = _load().get(sid)
        if not account or account["name"] not in registry.list_students():
            return _fail("No phone login for that Student ID.", 200)
        if log.is_marked(account["name"], date.today().isoformat()):
            return _fail(f"{account['name']} is already marked today.", 200)
        with _lock:
            _enabled[sid] = time.time() + C.FINGERPRINT_WINDOW
        return jsonify(ok=True, message=f"Fingerprint enabled for {account['name']} "
                                        f"for {C.FINGERPRINT_WINDOW} seconds.")

    # ---------------------------------------------------------- phone
    def phone_user():
        token = request.headers.get("Authorization", "").removeprefix("Bearer ")
        sid, expires = _tokens.get(token, (None, 0))
        account = _load().get(sid) if time.time() < expires else None
        if not account or account["name"] not in registry.list_students():
            return None, None
        return sid, account["name"]

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else {}

    @app.post("/api/phone/login")
    def fp_login():
        if not _on_hotspot():
            return _fail("Connect to the teacher's hotspot.", 403)
        ip = request.remote_addr
        count, since = _fails.get(ip, (0, time.time()))
        if time.time() - since > 300:
            count, since = 0, time.time()
        if count >= 5:
            return _fail("Too many attempts. Wait 5 minutes.", 429)
        data = body()
        sid = str(data.get("student_id", "")).strip().upper()
        account = _load().get(sid)
        if not account or not check_password_hash(account["password"],
                                                  str(data.get("password", ""))):
            _fails[ip] = (count + 1, since)
            return _fail("Wrong Student ID or password.", 401)
        _fails.pop(ip, None)
        token = secrets.token_urlsafe(32)
        _tokens[token] = (sid, time.time() + 8 * 3600)
        return jsonify(ok=True, token=token, name=account["name"], student_id=sid)

    @app.get("/api/phone/status")
    def fp_status():
        if not _on_hotspot():
            return _fail("Connect to the teacher's hotspot.", 403)
        sid, name = phone_user()
        if not sid:
            return _fail("Please log in again.", 401)
        left = max(0, int(_enabled.get(sid, 0) - time.time()))
        return jsonify(ok=True, enabled=left > 0, seconds_left=left,
                       marked=log.is_marked(name, date.today().isoformat()))

    @app.post("/api/phone/mark")
    def fp_mark():
        if not _on_hotspot():
            return _fail("Connect to the teacher's hotspot.", 403)
        sid, name = phone_user()
        if not sid:
            return _fail("Please log in again.", 401)
        data = body()
        if data.get("student_id") != sid or data.get("verified") is not True:
            return _fail("Fingerprint was not confirmed.")
        with _lock:
            if time.time() >= _enabled.get(sid, 0):
                return _fail("Ask the teacher to enable fingerprint.", 403)
            new = log.mark(name, "Fingerprint")
            del _enabled[sid]
        return jsonify(ok=True, message="Attendance marked" if new
                       else "Already marked today")
