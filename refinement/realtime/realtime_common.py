"""Durable realtime calls; retry explicit throttling, never ambiguous timeouts."""
import fcntl,hashlib,json,threading,time,uuid
from pathlib import Path
import requests
TLS=threading.local()
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_bytes(canonical(x));t.replace(p)
def call(directory,endpoint,body):
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 with (directory/'call.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  digest=sha(canonical(body))
  request=directory/'request.json'
  if request.exists():assert sha(canonical(json.loads(request.read_text())))==digest
  else:save(request,body)
  output=directory/'response.json'
  if output.exists():return json.loads(output.read_text())
  if (directory/'intent.json').exists() and not (directory/'retryable.json').exists():
   raise RuntimeError('Ambiguous prior realtime request: '+str(directory))
  env={}
  for line in Path('/home/coder/image2md/.env').read_text().splitlines():
   if '=' in line and not line.lstrip().startswith('#'):
    k,v=line.split('=',1);env[k.strip()]=v.strip().strip('\"\'')
  base=env.get('OPENAI_BASE_URL','https://api.openai.com/v1').rstrip('/');assert base=='https://api.openai.com/v1'
  # Avoid reusing an HTTP connection after a long idle/cancellation wait.
  if hasattr(TLS,'session'):TLS.session.close()
  TLS.session=requests.Session()
  TLS.session.headers['Connection']='close'
  idem='qpe-argon-1129-'+sha(str(directory).encode())[:32]
  for attempt in range(20):
   save(directory/'intent.json',dict(endpoint=endpoint,sha256=digest,at=time.time(),attempt=attempt,idempotency_key=idem))
   (directory/'retryable.json').unlink(missing_ok=True)
   try:
    r=TLS.session.post(base+endpoint,headers={'Authorization':'Bearer '+env['OPENAI_API_KEY'],'Idempotency-Key':idem},json=body,timeout=(30,360))
   except requests.RequestException as e:
    save(directory/'error.json',dict(error=str(e)[:300],ambiguous=True,at=time.time()));raise
   if r.status_code==429:
    save(directory/'retryable.json',dict(status_code=429,error=r.text[:600],at=time.time()))
    if 'insufficient_quota' in r.text:raise RuntimeError('API quota exhausted')
    time.sleep(min(30,2**min(attempt,5)));continue
   if not r.ok:
    save(directory/'error.json',dict(status_code=r.status_code,error=r.text[:1200],at=time.time()))
    raise RuntimeError(f'API HTTP {r.status_code}: '+r.text[:400])
   out=r.json();save(output,out);return out
  raise RuntimeError('Repeated API throttling')
def parse_response(body):
 assert body.get('status')=='completed',str(body.get('incomplete_details'))
 return json.loads(''.join(c.get('text','') for x in body.get('output',[]) if x.get('type')=='message' for c in x.get('content',[]) if c.get('type')=='output_text'))
