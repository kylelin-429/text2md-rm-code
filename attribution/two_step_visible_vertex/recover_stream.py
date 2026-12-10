"""Transport-only recovery for r001777; frozen generateContent payload retained."""
from pathlib import Path
import json, os, time, fcntl
import run as runner

R=Path(__file__).resolve().parent
SID='r001777'

def assemble(chunks):
    parts=[]; meta={}; candidate={}
    for chunk in chunks:
        if chunk.get('error'):raise RuntimeError(json.dumps(chunk['error']))
        for key in ['usageMetadata','modelVersion','responseId','promptFeedback']:
            if key in chunk:meta[key]=chunk[key]
        for c in chunk.get('candidates',[]):
            assert c.get('index',0)==0, 'Unexpected additional candidate'
            parts.extend(c.get('content',{}).get('parts',[]))
            candidate.update({k:v for k,v in c.items() if k!='content'})
    candidate['content']={'role':'model','parts':parts}
    return {**meta,'candidates':[candidate]}

class StreamingHTTP:
    def __init__(self):self.http=runner.requests.Session()
    def post(self,url,*,json,headers,timeout):
        payload=json
        assert payload['generationConfig']['thinkingConfig']=={'thinkingLevel':'HIGH'}
        d=R/'runs/HIGH'/SID/'02_union'
        a=max((p for p in d.glob('attempt-*') if (p/'intent.json').exists()
               and not (p/'error.json').exists() and not (p/'receipt.json').exists()),key=lambda p:p.name)
        intent=runner.read(a/'intent.json')
        digest=runner.sha(runner.json.dumps(payload,ensure_ascii=False,sort_keys=True).encode())
        assert digest==intent['request_sha256']==runner.read(d/'attempt-01/intent.json')['request_sha256']
        intent.update(transport='streamGenerateContent SSE',same_payload_as_attempt_01=True)
        runner.save(a/'intent.json',intent)
        started=time.time();chunks=[];event=[]
        response=self.http.post(url.replace(':generateContent',':streamGenerateContent'),
            params={'alt':'sse'},json=payload,headers=headers,timeout=(30,900),stream=True)
        if response.status_code!=200:
            response.content
            return response
        def consume(lines,log):
            data='\n'.join(lines)
            if not data or data=='[DONE]':return
            chunk=runner.json.loads(data);chunks.append(chunk)
            log.write(runner.json.dumps(chunk,ensure_ascii=False)+'\n');log.flush()
            runner.save(a/'stream-progress.json',{'chunks':len(chunks),'elapsed_seconds':time.time()-started,
                'usage':chunk.get('usageMetadata'),'has_finish_reason':any(c.get('finishReason') for c in chunk.get('candidates',[]))})
            if chunk.get('error'):raise RuntimeError(runner.json.dumps(chunk['error']))
        try:
            with (a/'response-stream.jsonl').open('w') as log:
                for raw in response.iter_lines():
                    line=raw.decode('utf-8')
                    if not line:
                        consume(event,log);event=[]
                    elif line.startswith('data:'):event.append(line[5:].lstrip())
                    elif not line.startswith((':','event:','id:','retry:')):raise RuntimeError('Unexpected SSE framing')
                    if time.time()-started>1800:raise TimeoutError('Stream exceeded 1800-second total deadline')
                consume(event,log)
        finally:response.close()
        assert chunks,'Empty stream'
        body=assemble(chunks)
        assert body.get('usageMetadata',{}).get('promptTokenCount',0)>0,'Missing final usage'
        # Return a normal response to the original, unchanged validator/receipt writer.
        result=runner.requests.Response();result.status_code=200
        result._content=runner.json.dumps(body,ensure_ascii=False).encode('utf-8')
        result.encoding='utf-8'
        return result

def main():
    lock=(R/'recovery.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=runner.read(R/'recovery.json');state.update(status='running',pid=os.getpid(),active=[SID],
        transport='streamGenerateContent SSE',at=time.time())
    state['retried']=sorted(set(state.get('retried',[]))|{SID})
    runner.save(R/'recovery.json',state)
    runner.save(R/'stream-recovery-protocol.json',{'sample_id':SID,'model':'gemini-4-neon','thinking_level':'HIGH',
        'same_request_payload_sha256':True,'max_total_attempts':6,'per_read_timeout_seconds':900,
        'total_stream_deadline_seconds':1800,'reason':'Repeated non-stream read timeouts; successful union calls p99=287s, max=349s',
        'reference':'https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/projects.locations.publishers.models/streamGenerateContent'})
    runner.C['max_attempts']=6;runner.LOCAL.http=StreamingHTTP()
    x=next(x for x in runner.ROWS if x['sample_id']==SID)
    ok=runner.task((x,'HIGH'))
    state['outcomes'][SID]=bool(ok);state.update(active=[],at=time.time(),
        status='complete' if len(list((R/'results/HIGH').glob('*.json')))==len(runner.ROWS) else 'partial')
    runner.save(R/'recovery.json',state);print(runner.json.dumps(state),flush=True)

if __name__=='__main__':main()
