"""Isolated blind review API. Private mappings and SQLite live outside SITE."""
from pathlib import Path
import hashlib, json, mimetypes, random, re, secrets, sqlite3, time, threading
from contextlib import contextmanager
from urllib.parse import urlsplit

PREFIX='/api/md-rm-blind-1202'
TOKEN_RE=re.compile(r'^[a-f0-9]{64}$')
ID_RE=re.compile(r'^[a-zA-Z0-9_-]{8,80}$')

class APIError(Exception):
    def __init__(self, status, message): self.status,self.message=status,message

class BlindRMAPI:
    def __init__(self, private_root='/home/coder/image2md/blind/md-rm-blind-1202', image_root='/home/coder/image2md/site/arena-rm-benchmark-1201/assets'):
        self.root=Path(private_root);self.root.mkdir(parents=True,exist_ok=True)
        self.root.chmod(0o700)
        self.db=self.root/'votes.sqlite3'; self.image_root=Path(image_root)
        dataset=json.loads((self.root/'private-data.json').read_text())
        self.version=dataset['version'];self.cases={x['id']:x for x in dataset['cases']}
        self.images={a['image_id']:a for c in self.cases.values() for a in c['candidates'].values()}
        assert len(self.cases)==len(dataset['cases']) and len(self.images)==2*len(self.cases)
        for a in self.images.values():
            assert Path(a['file']).name==a['file'] and (self.image_root/a['file']).is_file(),a['file']
        with self.connect() as db:
            db.executescript('''
              PRAGMA journal_mode=WAL;
              CREATE TABLE IF NOT EXISTS raters (
                token_hash TEXT PRIMARY KEY, public_id TEXT UNIQUE NOT NULL,
                nickname TEXT NOT NULL, is_test INTEGER NOT NULL,
                created REAL NOT NULL, plan TEXT NOT NULL, dataset_version TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS answers (
                token_hash TEXT NOT NULL, case_id TEXT NOT NULL, choice TEXT NOT NULL,
                winner_slot TEXT, confidence TEXT NOT NULL, familiar INTEGER NOT NULL,
                note TEXT NOT NULL, revision INTEGER NOT NULL, updated REAL NOT NULL,
                PRIMARY KEY(token_hash,case_id));
              CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, token_hash TEXT NOT NULL,
                request_id TEXT NOT NULL, case_id TEXT NOT NULL, payload TEXT NOT NULL,
                answer TEXT NOT NULL, created REAL NOT NULL,
                UNIQUE(token_hash,request_id));
              CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            ''')
            old=db.execute("SELECT value FROM metadata WHERE key='version'").fetchone()
            if old: assert old['value']==self.version,'Do not silently replace an active campaign.'
            else:db.execute("INSERT INTO metadata VALUES('version',?)",(self.version,))
        self.db.chmod(0o600)

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.db,timeout=15);db.row_factory=sqlite3.Row
        db.execute('PRAGMA busy_timeout=15000')
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback();raise
        finally:db.close()

    def authenticate(self, headers):
        v=headers.get('Authorization','')
        if not v.startswith('Bearer ') or not TOKEN_RE.fullmatch(v[7:]): raise APIError(401,'请重新打开评审入口。')
        h=hashlib.sha256(v[7:].encode()).hexdigest()
        with self.connect() as db:r=db.execute('SELECT * FROM raters WHERE token_hash=?',(h,)).fetchone()
        if not r:raise APIError(401,'本浏览器的评审身份未找到。')
        return dict(r)

    @staticmethod
    def public_answer(row):
        return {k:row[k] for k in ['case_id','choice','confidence','familiar','note','revision','updated']}

    def state(self, rater):
        with self.connect() as db: rows=db.execute('SELECT * FROM answers WHERE token_hash=?',(rater['token_hash'],)).fetchall()
        answers={r['case_id']:self.public_answer(r) for r in rows}
        return dict(version=self.version,nickname=rater['nickname'],reviewer=rater['public_id'],is_test=bool(rater['is_test']),
          order=[p['id'] for p in json.loads(rater['plan'])],answers=answers,
          counts=dict(total=len(self.cases),saved=len(rows),rated=sum(r['choice']!='skip' for r in rows),skipped=sum(r['choice']=='skip' for r in rows)))

    def create_session(self, payload):
        name=payload.get('nickname','')
        if not isinstance(name,str) or not 1<=len(name.strip())<=40:raise APIError(400,'请填写 1–40 字的评审代号。')
        if any(ord(c)<32 for c in name):raise APIError(400,'评审代号含有无效字符。')
        token=secrets.token_hex(32);h=hashlib.sha256(token.encode()).hexdigest()
        rng=random.Random(secrets.randbits(256));ids=list(self.cases);rng.shuffle(ids)
        sides=['a']*(len(ids)//2)+['b']*(len(ids)-len(ids)//2);rng.shuffle(sides)
        plan=[dict(id=i,left=s) for i,s in zip(ids,sides)]
        r=dict(token_hash=h,public_id=secrets.token_hex(8),nickname=name.strip(),is_test=int(payload.get('preview') is True),created=time.time(),plan=json.dumps(plan),dataset_version=self.version)
        with self.connect() as db:db.execute('INSERT INTO raters VALUES (:token_hash,:public_id,:nickname,:is_test,:created,:plan,:dataset_version)',r)
        return dict(token=token,state=self.state(r))

    def case(self,rater,cid):
        plan=json.loads(rater['plan']);entry=next((p for p in plan if p['id']==cid),None)
        if not entry:raise APIError(404,'题目不存在。')
        c=self.cases[cid];left=entry['left'];right='b' if left=='a' else 'a'
        def image(slot):
            a=c['candidates'][slot]
            return dict(url=PREFIX+'/image/'+a['image_id'],width=a['width'],height=a['height'])
        with self.connect() as db:a=db.execute('SELECT * FROM answers WHERE token_hash=? AND case_id=?',(rater['token_hash'],cid)).fetchone()
        return dict(id=cid,query=c['query'],query_zh=c.get('query_zh',''),left=image(left),right=image(right),answer=self.public_answer(a) if a else None)

    def vote(self,rater,p):
        cid=p.get('case_id');choice=p.get('choice');confidence=p.get('confidence','unset');note=p.get('note','');familiar=p.get('familiar',False)
        request=p.get('request_id');expected=p.get('expected_revision')
        entry=next((x for x in json.loads(rater['plan']) if x['id']==cid),None)
        if not entry:raise APIError(400,'无效题目。')
        if choice not in ['left','right','tie','skip']:raise APIError(400,'无效选择。')
        if confidence not in ['unset','certain','uncertain']:raise APIError(400,'无效把握程度。')
        if not isinstance(note,str) or len(note)>1000:raise APIError(400,'备注最多 1000 字。')
        if type(familiar) is not bool or type(expected) is not int or expected<0:raise APIError(400,'无效的版本或选项。')
        if not isinstance(request,str) or not ID_RE.fullmatch(request):raise APIError(400,'无效的请求编号。')
        payload=json.dumps(p,sort_keys=True,ensure_ascii=False)
        winner=entry['left'] if choice=='left' else ('b' if entry['left']=='a' else 'a') if choice=='right' else None
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            prior=db.execute('SELECT payload,answer FROM events WHERE token_hash=? AND request_id=?',(rater['token_hash'],request)).fetchone()
            if prior:
                if prior['payload']!=payload:raise APIError(409,'请求编号已用于其他投票。')
                return dict(ok=True,answer=json.loads(prior['answer']),replayed=True)
            old=db.execute('SELECT revision FROM answers WHERE token_hash=? AND case_id=?',(rater['token_hash'],cid)).fetchone()
            if (old['revision'] if old else 0)!=expected:raise APIError(409,'此题已在其他页面修改。请刷新后重试。')
            answer=dict(case_id=cid,choice=choice,confidence=confidence,familiar=familiar,note=note.strip(),revision=expected+1,updated=time.time())
            db.execute('''INSERT INTO answers VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(token_hash,case_id) DO UPDATE SET
              choice=excluded.choice,winner_slot=excluded.winner_slot,confidence=excluded.confidence,familiar=excluded.familiar,
              note=excluded.note,revision=excluded.revision,updated=excluded.updated''',
              (rater['token_hash'],cid,choice,winner,confidence,int(familiar),answer['note'],answer['revision'],answer['updated']))
            db.execute('INSERT INTO events(token_hash,request_id,case_id,payload,answer,created) VALUES(?,?,?,?,?,?)',
              (rater['token_hash'],request,cid,payload,json.dumps(answer,ensure_ascii=False),answer['updated']))
        return dict(ok=True,answer=answer,replayed=False)

    @staticmethod
    def send(handler,status,obj):
        data=json.dumps(obj,ensure_ascii=False).encode()
        handler.send_response(status);handler.send_header('Content-Type','application/json; charset=utf-8')
        handler.send_header('Content-Length',str(len(data)));handler.send_header('Cache-Control','no-store')
        handler.send_header('X-Content-Type-Options','nosniff');handler.end_headers();handler.wfile.write(data)

    def handle(self,h):
        path=urlsplit(h.path).path
        if path!=PREFIX and not path.startswith(PREFIX+'/'):return False
        route=path[len(PREFIX):]
        try:
            if h.command=='GET' and route=='/health':
                self.send(h,200,dict(ok=True,cases=len(self.cases),images=len(self.images),version=self.version));return True
            if h.command=='GET' and route.startswith('/image/'):
                iid=route[len('/image/'):];a=self.images.get(iid)
                if not a:raise APIError(404,'图片不存在。')
                p=self.image_root/a['file']
                h.send_response(200);h.send_header('Content-Type',mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
                h.send_header('Content-Length',str(p.stat().st_size));h.send_header('Cache-Control','private, max-age=86400')
                h.send_header('X-Content-Type-Options','nosniff');h.end_headers()
                with p.open('rb') as f:
                    while chunk:=f.read(1024*256):h.wfile.write(chunk)
                return True
            if h.command=='POST':
                origin=h.headers.get('Origin')
                if origin and urlsplit(origin).netloc not in {h.headers.get('Host'), 'kylelin-clip-twin.highway.canva-internal.dev'}:
                    raise APIError(403,'不接受跨站提交。')
                if h.headers.get('Content-Type','').split(';')[0]!='application/json':raise APIError(415,'需要 JSON 请求。')
                n=int(h.headers.get('Content-Length','0'))
                if not 0<n<=16000:raise APIError(400,'请求大小不正确。')
                try:p=json.loads(h.rfile.read(n))
                except (ValueError,UnicodeError):raise APIError(400,'JSON 格式不正确。')
                if not isinstance(p,dict):raise APIError(400,'需要 JSON 对象。')
                if route=='/session':self.send(h,201,self.create_session(p));return True
                r=self.authenticate(h.headers)
                if route=='/vote':self.send(h,200,self.vote(r,p));return True
            elif h.command=='GET':
                r=self.authenticate(h.headers)
                if route=='/state':self.send(h,200,self.state(r));return True
                if route.startswith('/case/'):self.send(h,200,self.case(r,route[len('/case/'): ]));return True
            raise APIError(404,'接口不存在。')
        except APIError as e:self.send(h,e.status,dict(error=e.message))
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception:
            # Never return exception details, private paths, mappings or request headers.
            self.send(h,500,dict(error='保存服务暂时不可用，请保留页面并稍后重试。'))
        return True

_default_api=None
_init_lock=threading.Lock()
def serve_blind(handler):
    """Lazy initialization keeps unrelated legacy pages independent of this API."""
    global _default_api
    path=urlsplit(handler.path).path
    if path!=PREFIX and not path.startswith(PREFIX+'/'):return False
    if _default_api is None:
        with _init_lock:
            if _default_api is None:
                try:_default_api=BlindRMAPI()
                except Exception:
                    BlindRMAPI.send(handler,503,dict(error='盲评服务暂时不可用，请稍后再试。'))
                    return True
    return _default_api.handle(handler)
