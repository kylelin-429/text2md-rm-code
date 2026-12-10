"""Generate only from the original query; use pinned official T2I helpers."""
import argparse, hashlib, json, os, pathlib, shutil, sys, sysconfig, time

ROOT=pathlib.Path('/home/coder/qpe_gemini10m_terra_batch_20261128')
sys.path.insert(0,str(ROOT/'official'))
os.environ['PATH']=str(pathlib.Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
# This devbox has CUDA 13.5 nvcc with 13.0 headers. The optional FlashInfer
# sampling JIT cannot build; vLLM's native sampler supports the same parameters.
os.environ['VLLM_USE_FLASHINFER_SAMPLER']='0'
cuda=pathlib.Path(sysconfig.get_paths()['purelib'])/'nvidia'/'cu13'
if (cuda/'bin'/'nvcc').exists():
    os.environ['CUDA_HOME']=str(cuda)
    os.environ['PATH']=str(cuda/'bin')+os.pathsep+os.environ.get('PATH','')
    os.environ['LD_LIBRARY_PATH']=str(cuda/'lib')+os.pathsep+os.environ.get('LD_LIBRARY_PATH','')
for key in ['GLOO_SOCKET_IFNAME','TP_SOCKET_IFNAME','NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME']:
    if os.environ.get(key) and not os.path.isdir('/sys/class/net/'+os.environ[key]):
        del os.environ[key]
import pe_core as core

def main():
    a=argparse.ArgumentParser();a.add_argument('--input',required=True);a.add_argument('--output',required=True)
    a.add_argument('--chunk-size',type=int,default=32);a.add_argument('--max-num-seqs',type=int,default=32);args=a.parse_args()
    assert shutil.which('nvcc') and shutil.which('ninja'),'CUDA compiler/build tools must be on PATH before loading GPU weights'
    from vllm import LLM,SamplingParams
    source=[json.loads(l) for l in pathlib.Path(args.input).open()]
    dest=pathlib.Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    done={}
    if dest.exists():
        for line in dest.open():
            r=json.loads(line);assert r['shuffle_rank'] not in done;done[r['shuffle_rank']]=r
    pending=[]
    for s in source:
        if s['shuffle_rank'] in done:
            assert done[s['shuffle_rank']]['source_sha256']==s['source_sha256']
        else:pending.append(s)
    if not pending:return
    p=json.loads((ROOT/'protocol.json').read_text());ready=json.loads((ROOT/'model-ready.json').read_text())
    assert ready['revision']==p['qpe_revision']
    model=pathlib.Path(ready['path']);system=core.load_system_prompt(None,str(model));profile=core.get_profile('t2i')
    config={'dtype':'bfloat16','tensor_parallel_size':1,'max_model_len':24576,
        'gpu_memory_utilization':0.8,'max_num_seqs':args.max_num_seqs,'enable_prefix_caching':False,
        'enforce_eager':False,'seed':42,'trust_remote_code':False,'limit_mm_per_prompt':{'image':0,'video':0}}
    receipt={'model':p['qpe_model'],'revision':p['qpe_revision'],'engine':config,
        'sampling':profile.__dict__,'system_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),
        'gpu_visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'cuda_home':os.environ.get('CUDA_HOME'),
        'sampler_backend':'vLLM native (VLLM_USE_FLASHINFER_SAMPLER=0)','started_at':time.time(),
        'input_sha256':hashlib.sha256(pathlib.Path(args.input).read_bytes()).hexdigest()}
    dest.with_suffix('.runtime.json').write_text(json.dumps(receipt,indent=2))
    llm=LLM(model=str(model),**config);tokenizer=llm.get_tokenizer()
    sampling=SamplingParams(temperature=profile.temperature,top_p=profile.top_p,top_k=profile.top_k,
        min_p=profile.min_p,presence_penalty=profile.presence_penalty,max_tokens=profile.max_new_tokens,seed=42)
    started=time.time()
    with dest.open('a',buffering=1) as stream:
        for pos in range(0,len(pending),args.chunk_size):
            batch=pending[pos:pos+args.chunk_size];valid=[];conversations=[]
            for s in batch:
                query=s['source']['orig_prompt'];msg=core.build_messages(system,query)
                ids=tokenizer.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,enable_thinking=True)
                if len(ids)+profile.max_new_tokens>config['max_model_len']:
                    result={'shuffle_rank':s['shuffle_rank'],'source_sha256':s['source_sha256'],
                        'source_id':s['source_id'],'ok':False,'error':'query_exceeds_context_without_truncation',
                        'input_tokens':len(ids)}
                    stream.write(json.dumps(result,ensure_ascii=False)+'\n')
                    continue
                valid.append(s);conversations.append(msg)
            outputs=llm.chat(conversations,sampling_params=sampling,chat_template_kwargs={'enable_thinking':True},use_tqdm=False) if valid else []
            for s,out in zip(valid,outputs):
                value=out.outputs[0];thinking,answer=core.split_thinking(value.text)
                parsed=core.parse_answer(answer,profile)
                result={'shuffle_rank':s['shuffle_rank'],'source_sha256':s['source_sha256'],
                    'source_id':s['source_id'],'ok':bool(parsed['parse_ok'] and value.finish_reason=='stop'),
                    'positive_prompt':parsed['positive_prompt'],'qpe_aspect_ratio':parsed['wh_ratio'],
                    'thinking':thinking,'raw_output':value.text,'finish_reason':value.finish_reason,
                    'input_tokens':len(out.prompt_token_ids),'output_tokens':len(value.token_ids),
                    'qpe_revision':p['qpe_revision'],'generated_at':time.time()}
                stream.write(json.dumps(result,ensure_ascii=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
            print(json.dumps({'event':'qpe_progress','done':len(done)+min(pos+args.chunk_size,len(pending)),
                'total':len(source),'elapsed_seconds':time.time()-started}),flush=True)

if __name__=='__main__':main()
