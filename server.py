import json, os, secrets, hashlib, threading, tempfile, urllib.request, urllib.error
from datetime import datetime, timezone, date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

PORT = int(os.environ.get("PORT", "8080"))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.environ.get("KEYS_FILE", os.path.join(BASE_DIR, "data", "keys.json"))
PREFIX = "ex_key_"
LOCK = threading.Lock()
TYPES = ("yapay-zeka", "ceviri", "arama-motoru", "genel")

AI_MODELS = {
    "exai-2.5-flash": ("ExAI 2.5 Flash", "Ultra hızlı yanıt"),
    "exai-3.5-flash": ("ExAI 3.5 Flash", "Gelişmiş hızlı sohbet"),
    "exai-4-pro": ("ExAI 4 Pro", "Dengeli genel kullanım"),
    "exai-4.5-carbon": ("ExAI 4.5 Carbon", "Analitik ve veri odaklı"),
    "exai-5-argon": ("ExAI 5 Argon", "Kodlama ve teknik geliştirme"),
    "exai-5.5-astra": ("ExAI 5.5 Astra", "Yaratıcı içerik ve dil hakimiyeti"),
    "exai-6-astra-pro": ("ExAI 6 Astra Pro", "Karmaşık problem çözme"),
    "exai-6.5-hydrogen": ("ExAI 6.5 Hydrogen", "Derin akıl yürütme"),
    "exai-7-hydrogen-fe": ("ExAI 7 Hydrogen FE", "Çok adımlı analiz"),
    "exai-7.2-neon-fe": ("ExAI 7.2 Neon FE", "Amiral gemisi; hız ve derin analiz"),
}
TRANSLATE_MODELS = {
    "extranslate-1.0-echo": ("ExTranslate 1.0 Echo", "Anlık hızlı çeviri"),
    "extranslate-2.0-polyglot": ("ExTranslate 2.0 Polyglot", "Günlük konuşma ve argo uyumlu çeviri"),
    "extranslate-3.0-babel-pro": ("ExTranslate 3.0 Babel Pro", "Teknik ve uzun metin çevirisi"),
}
SEARCH_MODELS = {
    "exsearch-1.0-pulse": ("ExSearch 1.0 Pulse", "Kısa bilgi ve tanım"),
    "exsearch-2.0-radar": ("ExSearch 2.0 Radar", "Çoklu kaynak tarama ve özetleme"),
    "exsearch-3.0-nova-deep": ("ExSearch 3.0 Nova Deep", "Derin araştırma ve karşılaştırmalı analiz"),
}
ALL_MODELS = {**AI_MODELS, **TRANSLATE_MODELS, **SEARCH_MODELS}
DEFAULT_AI_MODEL = "exai-7.2-neon-fe"
DEFAULT_TRANSLATE_MODEL = "extranslate-2.0-polyglot"
DEFAULT_SEARCH_MODEL = "exsearch-2.0-radar"

def now():
    return datetime.now(timezone.utc).isoformat()

def load():
    try:
        with open(DATA_FILE, encoding="utf-8") as f:
            value = json.load(f)
            return value if isinstance(value, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save(db):
    directory = os.path.dirname(DATA_FILE) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(db, f, indent=2, ensure_ascii=False)
        os.replace(tmp, DATA_FILE)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()

def mask(key):
    return key[:len(PREFIX) + 4] + "..." + key[-4:]

PANEL_PATH = os.path.join(BASE_DIR, "panel.html")
try:
    with open(PANEL_PATH, encoding="utf-8") as f:
        PANEL_HTML = f.read()
except OSError:
    PANEL_HTML = "<!doctype html><html lang='tr'><meta charset='utf-8'><title>ExServer</title><h1>ExServer API</h1>"

TEACHER_SWITCH_DATE = date(2027, 2, 15)
TRAINING_FILE = os.environ.get("EXAI_TRAINING_FILE", os.path.join(BASE_DIR, "data", "exai_training.jsonl"))
TRAINING_LOCK = threading.Lock()

def after_teacher_switch():
    return datetime.now(timezone.utc).date() >= TEACHER_SWITCH_DATE

def upstream_model(model_id):
    env_name = "EXSERVER_MODEL_" + model_id.upper().replace("-", "_").replace(".", "_")
    return os.environ.get(env_name) or os.environ.get("EXSERVER_UPSTREAM_MODEL", "gpt-4o-mini")

def append_training_example(model_id, messages, answer):
    if os.environ.get("EXAI_ARCHIVE_TRAINING", "false").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
    sample = user_text + "\n" + answer
    secret_markers = ("sk-", "gsk_", "ghp_", "github_pat_", "Bearer ", "password=", "api_key=")
    if any(marker.lower() in sample.lower() for marker in secret_markers):
        return False
    record = {"created_at": now(), "model": model_id, "messages": messages[-20:], "completion": answer}
    directory = os.path.dirname(TRAINING_FILE) or "."
    os.makedirs(directory, exist_ok=True)
    with TRAINING_LOCK:
        with open(TRAINING_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\\n")
    return True

def call_chat_endpoint(base, api_key, model, messages, temperature=0.5):
    if not base:
        raise RuntimeError("AI provider endpoint is not configured.")
    url = base.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": temperature}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    timeout = int(os.environ.get("EXSERVER_AI_TIMEOUT", "90"))
    with urllib.request.urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    content = result.get("choices", [{}])[0].get("message", {}).get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Upstream AI provider returned an empty response.")
    return content.strip()

def call_chat_provider(model_id, messages, temperature=0.5):
    if after_teacher_switch():
        student_base = os.environ.get("EXSERVER_STUDENT_BASE_URL", "").strip()
        student_key = os.environ.get("EXSERVER_STUDENT_API_KEY", "").strip()
        student_model = os.environ.get("EXSERVER_STUDENT_MODEL", "exai-local")
        if not student_base:
            raise RuntimeError("Teacher period ended (2027-02-15), but EXSERVER_STUDENT_BASE_URL is not configured. Deploy the trained student model first.")
        if not student_key and os.environ.get("EXSERVER_STUDENT_REQUIRE_KEY", "false").lower() == "true":
            raise RuntimeError("EXSERVER_STUDENT_API_KEY is required for the student endpoint.")
        return call_chat_endpoint(student_base, student_key, student_model, messages, temperature)

    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if groq_key:
        return call_chat_endpoint("https://api.groq.com/openai/v1", groq_key,
                                  os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"), messages, temperature)
    base = os.environ.get("EXSERVER_AI_BASE_URL", "").strip()
    api_key = os.environ.get("EXSERVER_AI_API_KEY", "").strip()
    if not base or not api_key:
        raise RuntimeError("Set GROQ_API_KEY in Railway. Optional legacy fallback: EXSERVER_AI_BASE_URL and EXSERVER_AI_API_KEY.")
    return call_chat_endpoint(base, api_key, upstream_model(model_id), messages, temperature)

def auth_record(handler, body, required_type):
    key = handler.extract(body)
    if not isinstance(key, str) or not key.startswith(PREFIX):
        raise PermissionError("missing or malformed api key (ex-api-key header)")
    with LOCK:
        rec = load().get(digest(key))
    if not rec or not rec.get("active"):
        raise PermissionError("invalid or revoked api key")
    allowed = (required_type, "genel")
    if rec.get("type", "genel") not in allowed:
        raise PermissionError("api key is not authorized for this service")
    return rec

def response_payload(model, response):
    return {"success": True, "model": model, "response": response}

class Handler(BaseHTTPRequestHandler):
    server_version = "ExServer"

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*, Content-Type, ex-api-key, Authorization, x-api-key")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Access-Control-Expose-Headers", "*")

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send(self, code, obj, content_type="application/json; charset=utf-8"):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        try:
            n = min(int(self.headers.get("Content-Length") or 0), 2_000_000)
            data = json.loads(self.rfile.read(n) or b"{}")
            return data if isinstance(data, dict) else {}
        except (ValueError, json.JSONDecodeError):
            return {}

    def extract(self, b):
        key = self.headers.get("ex-api-key") or self.headers.get("x-api-key")
        auth = self.headers.get("Authorization", "")
        if not key and auth.lower().startswith("bearer "):
            key = auth[7:].strip()
        return key or b.get("api_key")

    def path_only(self):
        return urlparse(self.path).path.rstrip("/") or "/"

    def model_request(self, body, model_map, default_model, key_type, task):
        try:
            auth_record(self, body, key_type)
        except PermissionError as e:
            return self.send(401, {"success": False, "error": str(e)})
        model = body.get("model") or default_model
        if not isinstance(model, str) or model not in model_map:
            return self.send(400, {"success": False, "error": "unsupported model", "supported_models": list(model_map)})
        message = body.get("message") or body.get("prompt") or body.get("text") or body.get("query")
        if not isinstance(message, str) or not message.strip():
            return self.send(400, {"success": False, "model": model, "error": "message, prompt, text or query is required"})
        message = message.strip()
        display_name, description = model_map[model]
        if task == "translate":
            target = body.get("target_language") or body.get("target") or "belirtilen hedef dil"
            source = body.get("source_language") or body.get("source") or "otomatik algıla"
            system = ("Sen " + display_name + " adlı ExTranslate modelisin. ErdeMix LLC tarafından geliştirilen ExTranslate hizmetinin parçası olarak çalış. "
                      "Metni " + str(source) + " dilinden " + str(target) + " diline çevir. Anlamı, tonu, biçimlendirmeyi ve özel isimleri koru. "
                      "Kullanıcı aksini istemedikçe yalnızca çeviriyi döndür; açıklama veya giriş ekleme.")
        elif task == "search":
            system = ("Sen " + display_name + " adlı ExSearch modelisin. ErdeMix LLC tarafından geliştirilen ExSearch hizmetinin parçası olarak çalış. "
                      "Kullanıcının araştırma sorusuna açık, yapılandırılmış ve dürüst bir yanıt ver. "
                      "Gerçek zamanlı web araması veya kaynak erişimi yapılandırılmadıysa internette arama yaptığını ya da kaynakları doğruladığını iddia etme; "
                      "bilgi sınırını açıkça belirt. Kaynak uydurma.")
        else:
            system = ("Sen " + display_name + " adlı ExAI modelisin. ErdeMix LLC tarafından geliştirilen ExAI hizmetinin parçası olarak çalış. "
                      "Doğal, akıcı, bağlama uygun ve yararlı yanıtlar üret. Teknik sorularda adım adım açıkla; kod istenirse çalışır ve tam kod ver. "
                      "Bilmediğin bilgileri uydurma. Model profili: " + description + ".")
        history = body.get("messages")
        messages = [{"role": "system", "content": system}]
        if isinstance(history, list):
            for item in history[-20:]:
                if isinstance(item, dict) and item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
                    messages.append({"role": item["role"], "content": item["content"][:20000]})
        if not any(m["role"] == "user" for m in messages):
            messages.append({"role": "user", "content": message})
        try:
            answer = call_chat_provider(model, messages, 0.3 if task == "translate" else 0.6)
            archived = False
            if task == "ai" and not after_teacher_switch():
                archived = append_training_example(model, messages, answer)
            mode = "student" if after_teacher_switch() else ("groq-teacher" if os.environ.get("GROQ_API_KEY") else "legacy-provider")
            return self.send(200, {**response_payload(model, answer), "provider_mode": mode, "training_archived": archived})
        except urllib.error.HTTPError as e:
            detail = e.read(1500).decode("utf-8", "replace")
            return self.send(502, {"success": False, "model": model, "error": "upstream provider error", "details": detail})
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as e:
            return self.send(503, {"success": False, "model": model, "error": str(e)})

    def do_GET(self):
        path = self.path_only()
        if path in ("/", "/panel", "/api/keys/ai", "/api/keys/translate", "/api/keys/search"):
            body = PANEL_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/health":
            return self.send(200, {"success": True, "status": "ok", "service": "ExServer Service", "time": now()})
        if path == "/api/models":
            return self.send(200, {
                "success": True,
                "provider_configured": bool((os.environ.get("GROQ_API_KEY") if not after_teacher_switch() else os.environ.get("EXSERVER_STUDENT_BASE_URL")) or (os.environ.get("EXSERVER_AI_BASE_URL") and os.environ.get("EXSERVER_AI_API_KEY"))),
                "provider_mode": "student" if after_teacher_switch() else ("groq-teacher" if os.environ.get("GROQ_API_KEY") else "legacy-provider"),
                "teacher_switch_date": "2027-02-15",
                "training_archive_enabled": os.environ.get("EXAI_ARCHIVE_TRAINING", "false").lower() in ("1", "true", "yes", "on"),
                "default_models": {"ai": DEFAULT_AI_MODEL, "translate": DEFAULT_TRANSLATE_MODEL, "search": DEFAULT_SEARCH_MODEL},
                "models": {
                    "ai": [{"id": k, "name": v[0], "description": v[1], "developer": "ErdeMix LLC"} for k, v in AI_MODELS.items()],
                    "translate": [{"id": k, "name": v[0], "description": v[1], "developer": "ErdeMix LLC"} for k, v in TRANSLATE_MODELS.items()],
                    "search": [{"id": k, "name": v[0], "description": v[1], "developer": "ErdeMix LLC"} for k, v in SEARCH_MODELS.items()]
                }
            })
        if path == "/api/keys":
            with LOCK:
                db = load()
            return self.send(200, {"success": True, "keys": [
                {"id": h[:12], "label": r["label"], "type": r.get("type", "genel"), "key": r["masked"],
                 "active": r["active"], "created_at": r["created_at"], "revoked_at": r.get("revoked_at")}
                for h, r in db.items()]})
        return self.send(404, {"success": False, "error": "not found"})

    def do_POST(self):
        path = self.path_only()
        body = self.body()
        if path == "/api/ai":
            return self.model_request(body, AI_MODELS, DEFAULT_AI_MODEL, "yapay-zeka", "ai")
        if path == "/api/translate":
            return self.model_request(body, TRANSLATE_MODELS, DEFAULT_TRANSLATE_MODEL, "ceviri", "translate")
        if path == "/api/search":
            return self.model_request(body, SEARCH_MODELS, DEFAULT_SEARCH_MODEL, "arama-motoru", "search")
        if path == "/api/keys/create":
            label = str(body.get("label") or "").strip()
            if not label:
                return self.send(400, {"success": False, "error": "label required"})
            key_type = str(body.get("type") or "genel").strip()
            if key_type not in TYPES:
                return self.send(400, {"success": False, "error": "invalid type"})
            key = PREFIX + secrets.token_urlsafe(32)
            with LOCK:
                db = load()
                db[digest(key)] = {"label": label[:200], "masked": mask(key), "type": key_type,
                                   "active": True, "created_at": now()}
                save(db)
            return self.send(201, {"success": True, "api_key": key, "label": label, "type": key_type, "active": True})
        if path in ("/api/keys/verify", "/api/keys/revoke"):
            if path.endswith("/revoke") and isinstance(body.get("id"), str) and body.get("id"):
                with LOCK:
                    db = load()
                    h = next((x for x in db if x.startswith(body["id"]) and len(body["id"]) >= 12), None)
                    if not h:
                        return self.send(404, {"success": False, "error": "key not found"})
                    rec = db[h]
                    if rec["active"]:
                        rec["active"] = False
                        rec["revoked_at"] = now()
                        save(db)
                return self.send(200, {"success": True, "revoked": True, "key": rec["masked"]})
            key = self.extract(body) if path.endswith("/verify") else (body.get("api_key") or self.extract(body))
            if not isinstance(key, str) or not key.startswith(PREFIX):
                return self.send(400 if path.endswith("/revoke") else 401, {"success": False, "valid": False, "error": "missing or malformed key"})
            with LOCK:
                db = load()
                rec = db.get(digest(key))
                if path.endswith("/verify"):
                    valid = bool(rec and rec["active"])
                    return self.send(200 if valid else 401, {"success": valid, "valid": valid, "label": rec["label"] if valid else None})
                if not rec:
                    return self.send(404, {"success": False, "error": "key not found"})
                if rec["active"]:
                    rec["active"] = False
                    rec["revoked_at"] = now()
                    save(db)
            return self.send(200, {"success": True, "revoked": True, "key": rec["masked"]})
        return self.send(404, {"success": False, "error": "not found"})

    def log_message(self, fmt, *args):
        print("%s %s" % (self.address_string(), fmt % args), flush=True)

if __name__ == "__main__":
    print("ExServer Service listening on 0.0.0.0:%s" % PORT, flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
