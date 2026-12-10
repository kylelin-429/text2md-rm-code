"""Isolated v18 follow-up. Paid-call persistence inherited from audited transport."""
import argparse,fcntl,hashlib,importlib.util,json,os,time
from decimal import Decimal
from pathlib import Path
import legacy_base_runner as b
R=Path(__file__).resolve().parent
b.ROOT=R
V=R/'versions/sp_v18'
class Experiment(b.Experiment):
 def __init__(self,data,env_file):
  self.data=Path(data);self.env_file=Path(env_file);self.frozen=b.read(R/'frozen_versions.json')
  for p,h in self.frozen.items():assert b.sha((R/p).read_bytes())==h,('Frozen file changed',p)
  source=b.lines(self.data/'dev/pairs.jsonl');assert len(source)==100
  self.pairs=[]
  for p in source:
   assert p['split']=='dev'
   cs=[{k:c[k] for k in ('slot','markdown','image_path')} for c in p['candidates']]
   assert {c['slot'] for c in cs}=={'a','b'}
   self.pairs.append({k:p[k] for k in ('pair_id','query_id','query')}|{'candidates':cs})
  assert len({p['query_id'] for p in self.pairs})==100
  self.config={'model':b.MODEL,'reasoning':'high','image_detail':'high','split':'dev','expected_pairs':100,'input_jsonl_sha256':b.sha((self.data/'dev/pairs.jsonl').read_bytes()),'versions':self.frozen,'max_output_tokens':{'query_to_md':8192,'query_to_image':8192,'md_to_image':8192,'score':16384},'orders':b.ORDERS,'tie_policy':'strict=0; half_credit=0.5','test_accessed':False,'wire_json':'insertion order preserved; exact bytes hashed','rubric_sources':'four fresh, independent calls; source only; no reused v16/v17 evidence'}
  if (R/'config.json').exists():assert b.read(R/'config.json')==self.config
  else:b.save(R/'config.json',self.config)
  spec=importlib.util.spec_from_file_location('aggregation',V/'aggregation.py');self.agg=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.agg)
  self.key=None
 def source(self,kind,p,c):return p['query'] if kind.startswith('query_') else c['markdown']
 def rubric_dir(self,kind,p,c=None):return self.directory(kind,b.sha(self.source(kind,p,c).encode()))
 def job_dir(self,job):
  kind,p,extra=job
  return self.score_dir(p,extra[1],extra[0]) if kind=='score' else self.rubric_dir(kind,p,extra)
 def groups(self,p,order):
  cs={c['slot']:c for c in p['candidates']}
  return {'query_to_md':self.prep_value(self.rubric_dir('query_to_md',p)), 'query_to_image':self.prep_value(self.rubric_dir('query_to_image',p)), 'md_to_image':{label:self.prep_value(self.rubric_dir('md_to_image',p,cs[slot])) for label,slot in b.ORDERS[order].items()}}
 def payload(self,job):
  kind,p,extra=job
  if kind!='score':
   system=(V/(kind+'_system.txt')).read_text();schema=b.read(V/'generator_schema.json');source=self.source(kind,p,extra)
   field='query' if kind.startswith('query_') else 'markdown'
   content=[{'type':'input_text','text':json.dumps({field:source},ensure_ascii=False)}]
   meta={'kind':kind,'source_sha256':b.sha(source.encode()),'input_fields':[field],'source_only':True}
   d=self.rubric_dir(kind,p,extra)
  else:
   version,order=extra;assert version=='sp_v18';system=(V/'system_prompt.txt').read_text();schema=b.read(V/'schema.json')
   q=json.dumps({'original_request':{'prompt':p['query'],'aspect_ratio':None}},ensure_ascii=False);groups=self.groups(p,order)
   common={'shared_query_to_md':groups['query_to_md'],'shared_query_to_image':groups['query_to_image']}
   content=[{'type':'input_text','text':(V/'user_prompt.txt').read_text().replace('{{query_json}}',q)},{'type':'input_text','text':json.dumps(common,ensure_ascii=False)}]
   dependencies={k:b.sha(b.canonical(groups[k])) for k in ('query_to_md','query_to_image')};cs={c['slot']:c for c in p['candidates']}
   for label,slot in b.ORDERS[order].items():
    c=cs[slot];rubric=groups['md_to_image'][label];dependencies[label]=b.sha(b.canonical(rubric))
    item={'candidate_label':label,'candidate_markdown':c['markdown'],'md_to_image_rubric':rubric,'following_image_belongs_to':label}
    content.extend([{'type':'input_text','text':json.dumps(item,ensure_ascii=False)},self.image(c)])
   d=self.score_dir(p,order,version)
   meta={'kind':kind,'version':version,'pair_id':p['pair_id'],'order':order,'display_to_slot':b.ORDERS[order],'query_sha256':b.sha(p['query'].encode()),'dependencies':dependencies,'candidates':{label:{'md_sha256':b.sha(cs[slot]['markdown'].encode()),'image_sha256':Path(cs[slot]['image_path']).stem} for label,slot in b.ORDERS[order].items()}}
  body={'model':b.MODEL,'reasoning':{'effort':'high'},'max_output_tokens':self.config['max_output_tokens'][kind],'store':False,'input':[{'role':'system','content':system},{'role':'user','content':content}],'text':{'format':{'type':'json_schema','name':'pairwise_md_image' if kind=='score' else kind+'_binary_rubric','strict':True,'schema':schema}}}
  return d,body,schema,meta
 def validate_value(self,value,schema,job):
  b.schema_validate(value,schema);assert list(value)==list(schema['properties'])
  kind,p,extra=job
  if kind!='score':
   prefix,cap={'query_to_md':('QM',8),'query_to_image':('QI',10),'md_to_image':('MI',12)}[kind]
   items=value['items'];assert len(items)<=cap
   assert [x['id'] for x in items]==[prefix+str(i+1).zfill(2) for i in range(len(items))]
   source=self.source(kind,p,extra).replace('\u00a0',' ')
   for x in items:assert x['source_quote'] and x['source_quote'].replace('\u00a0',' ') in source,('source_quote not exact',x['id'])
   assert len({x['criterion'] for x in items})==len(items),'Exact duplicate criterion'
  else:
   self.agg.validate({k:v for k,v in value.items() if k!='rubric_checks'})
   groups=self.groups(p,extra[1]);checks=value['rubric_checks']
   def validate_rows(rows,items,labels):
    expected=[x['id'] for x in items];assert [x['rubric_id'] for x in rows]==expected,('rubric ID coverage/order',expected)
    for x in rows:
     for label in labels:
      v=x[label];assert (v['passed'] is None)==(v['evidence_status']=='unjudgeable')
      assert v['passed'] is None or type(v['passed'])==bool
      assert list(v)==['observed','passed','evidence_status']
   for k in ('query_to_md','query_to_image'):validate_rows(checks[k],groups[k]['items'],('A','B'))
   for label in ('A','B'):validate_rows(checks['md_to_image'][label],groups['md_to_image'][label]['items'],('assessment',))
  return value
 def report(self):
  gold={p['pair_id']:p for p in b.lines(self.data/'dev/pairs.jsonl')}
  valid=[b.read(p) for p in (R/'runs/sp_v18/score').glob('*/valid.json')];scored={(v['pair_id'],v['order']):v for v in valid};rows=[]
  for p in self.pairs:
   pid=p['pair_id'];rounds={o:scored[pid,o]['evaluation'] for o in b.ORDERS if (pid,o) in scored}
   agg=self.agg.aggregate({o:{k:v for k,v in x.items() if k!='rubric_checks'} for o,x in rounds.items()}) if len(rounds)==2 else None
   winner=gold[pid]['label']['winner_slot'];margin=Decimal(agg['canonical_a_minus_b_exact'])*(1 if winner=='a' else -1) if agg else None
   rows.append({'pair_id':pid,'query_id':p['query_id'],'query':p['query'],'human_winner':winner,'category':gold[pid]['metadata']['case']['category'],'rounds':rounds,'aggregation':agg,'margin':float(margin) if margin is not None else None,'result':'pending' if margin is None else 'correct' if margin>0 else 'wrong' if margin<0 else 'tie'})
  b.save(R/'runs/sp_v18/pair_results.json',rows)
  done=[r for r in rows if r['result']!='pending'];n=len(done);c=sum(r['result']=='correct' for r in done);t=sum(r['result']=='tie' for r in done)
  old={x['pair_id']:x for x in b.read(R.parent/'baseline-v12-pairs.json')}
  shown={'A':0,'B':0,'tie':0}
  for v in valid:
   s=v['evaluation']['overall_scores'];delta=s['A']['score']-s['B']['score'];shown['A' if delta>0 else 'B' if delta<0 else 'tie']+=1
  m={'completed_pairs':n,'correct':c,'wrong':n-c-t,'ties':t,'strict_hpa':c/n if n else None,'half_credit_hpa':(c+.5*t)/n if n else None,'completed_calls':len(valid),'expected_calls':200,'conflicts':sum(r['aggregation']['consistency']=='opposite_direction' for r in done),'displayed_preference':shown,'gains_vs_original':sum(r['result']=='correct' and old[r['pair_id']]['result']!='correct' for r in done),'regressions_vs_original':sum(r['result']!='correct' and old[r['pair_id']]['result']=='correct' for r in done)}
  usage={};states={}
  for family,kind in [('preparation','query_to_md'),('preparation','query_to_image'),('preparation','md_to_image'),('sp_v18','score')]:
   ds=list((R/'runs'/family/kind).glob('*'));u={'responses':0,'input_tokens':0,'output_tokens':0,'cached_tokens':0,'reasoning_tokens':0}
   for d in ds:
    if not (d/'response.json').exists():continue
    z=b.read(d/'response.json').get('usage') or {};u['responses']+=1
    for k in ('input_tokens','output_tokens'):u[k]+=z.get(k,0)
    u['cached_tokens']+=(z.get('input_tokens_details') or {}).get('cached_tokens',0);u['reasoning_tokens']+=(z.get('output_tokens_details') or {}).get('reasoning_tokens',0)
   key=family+'/'+kind;usage[key]=u;states[key]={'valid':sum((d/'valid.json').exists() for d in ds),'errors':sum((d/'error.json').exists() and not (d/'valid.json').exists() for d in ds),'uncertain_requests':sum((d/'intent.json').exists() and not (d/'response.json').exists() for d in ds)}
  s={'updated_at':time.time(),'experiments':{'sp_v18':m},'states':states,'usage':usage,'test_accessed':False};b.save(R/'summary.json',s);return s
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['verify','preflight','all','report']);a.add_argument('--data',required=True);a.add_argument('--workers',type=int,default=64);args=a.parse_args()
 e=Experiment(args.data,Path.home()/'.config/md-teacher-1202/api.env')
 if args.stage=='report':print(json.dumps(e.report()));return
 for p in e.pairs:
  for c in p['candidates']:
   path=e.data/c['image_path'];assert b.sha(path.read_bytes())==path.stem
 if args.stage=='verify':print('Verified dev100 and 200 original PNGs; generating four independent source-only rubric groups');return
 e.credential()
 with (R/'run.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  b.save(R/'process.json',{'pid':os.getpid(),'stage':args.stage,'status':'running','at':time.time()})
  pairs=e.pairs[:2] if args.stage=='preflight' else e.pairs
  jobs=[(k,p,None) for p in pairs for k in ('query_to_md','query_to_image')]+[('md_to_image',p,c) for p in pairs for c in p['candidates']]
  counts=e.execute(jobs,args.workers)
  if any(counts.get(k,0) for k in ('error','needs_inspection')):raise RuntimeError('Inspect preparation failures before scores')
  counts=e.execute([('score',p,('sp_v18',o)) for p in pairs for o in b.ORDERS],args.workers)
  s=e.report();complete=s['experiments']['sp_v18']['completed_pairs']==len(pairs)
  b.save(R/'process.json',{'pid':os.getpid(),'stage':args.stage,'status':'complete' if complete else 'incomplete','at':time.time()})
  print(json.dumps(s));assert complete,'Inspect failed decisions'
if __name__=='__main__':main()
