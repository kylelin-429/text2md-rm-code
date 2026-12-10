from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote
import hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
SOURCE=Path('/Users/kylelin/Downloads/arena-512-source-20261209.html')
OUT=ROOT.parents[1]/'arena-512-local'
VOID={'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}

class Node:
 def __init__(self,tag='',attrs=()):self.tag=tag;self.attrs=dict(attrs);self.children=[]
 def text(self):return ''.join(c.text() if isinstance(c,Node) else c for c in self.children)
 def find(self,tag=None,cls=None):
  found=[]
  for c in self.children:
   if not isinstance(c,Node):continue
   if (not tag or c.tag==tag) and (not cls or cls in c.attrs.get('class','').split()):found.append(c)
   found.extend(c.find(tag,cls))
  return found

class Parser(HTMLParser):
 def __init__(self):super().__init__(convert_charrefs=True);self.root=Node();self.stack=[self.root]
 def handle_starttag(self,tag,attrs):
  n=Node(tag,attrs);self.stack[-1].children.append(n)
  if tag not in VOID:self.stack.append(n)
 def handle_startendtag(self,tag,attrs):self.handle_starttag(tag,attrs);self.handle_endtag(tag)
 def handle_endtag(self,tag):
  for i in range(len(self.stack)-1,0,-1):
   if self.stack[i].tag==tag:self.stack=self.stack[:i];break
 def handle_data(self,data):self.stack[-1].children.append(data)

p=Parser();p.feed(SOURCE.read_text())
articles=p.root.find('article','case');assert len(articles)==512,len(articles)
OUT.mkdir(exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
cases=[];assets={};seen=set()
for index,a in enumerate(articles,1):
 cid=a.attrs['data-id'];assert cid not in seen,cid;seen.add(cid)
 query=a.find('div','q')[0].text().strip()
 zh=a.find('div','zh');translation=''
 if zh:
  translation=''.join(c.text() if isinstance(c,Node) else c for c in zh[0].children if not(isinstance(c,Node) and 'trl' in c.attrs.get('class','').split())).strip()
 tiles=a.find('div','tile');assert len(tiles)==2,(cid,len(tiles))
 assert [t.attrs['data-sys'] for t in tiles]==['m0','m1']
 row={'index':index,'id':cid,'pair_id':tiles[0].attrs['data-case'],'prompt':query,'prompt_zh':translation}
 for side,t in zip(['left','right'],tiles):
  im=t.find('img')[0];src=(SOURCE.parent/unquote(im.attrs['src'])).resolve();assert src.is_file(),src
  image_id=t.attrs['data-file'];dst=OUT/'images'/(image_id+'.webp');raw=src.read_bytes()
  assert raw[:4]==b'RIFF' and raw[8:12]==b'WEBP' and len(raw)>100,(cid,side,src)
  shutil.copyfile(src,dst);h=hashlib.sha256(raw).hexdigest();assets[dst.name]={'sha256':h,'bytes':len(raw)}
  row[side]={'system':t.attrs['data-sys'],'system_label':'md '+t.attrs['data-sys'][1:],'image_id':image_id,'local':'images/'+dst.name,'width':int(im.attrs['width']),'height':int(im.attrs['height']),'sha256':h}
 assert row['prompt'];cases.append(row)
assert len(assets)==1024,len(assets)
dataset={'task':'20261209-04','title':'benchmark-512','source_url':'https://zekezhai-fee-scene.highway.canva-internal.dev/cases?task=20261209-04','snapshot_date':'2026-12-09','cases':cases}
dataset['fingerprint']=hashlib.sha256(json.dumps(cases,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]
(OUT/'cases.json').write_text(json.dumps(dataset,ensure_ascii=False,indent=2))
html=(ROOT/'web/index.html').read_text().replace('/* STYLE */',(ROOT/'web/style.css').read_text()).replace('/* APP */',(ROOT/'web/app.js').read_text().replace('/* SESSION */',(ROOT/'web/session.js').read_text())).replace('/* DATA */',json.dumps(dataset,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
(OUT/'index.html').write_text(html)
shutil.copyfile(ROOT/'server.py',OUT/'server.py')
shutil.copyfile(ROOT/'start.command',OUT/'start.command')
(OUT/'start.command').chmod(0o755)
(OUT/'README.txt').write_text((ROOT/'README.txt').read_text())

audit={'task':dataset['task'],'cases':len(cases),'unique_case_ids':len(seen),'images':len(assets),'missing_images':0,'prompts':sum(bool(c['prompt']) for c in cases),'chinese_prompts':sum(bool(c['prompt_zh']) for c in cases),'left_system':'m0','right_system':'m1','dataset_fingerprint':dataset['fingerprint'],'source_html_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'asset_bytes':sum(a['bytes'] for a in assets.values()),'assets':assets}
(OUT/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in audit.items() if k!='assets'},indent=2));print(OUT/'index.html')
