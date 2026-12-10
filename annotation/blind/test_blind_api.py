import json, tempfile, unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from blind_rm_api import BlindRMAPI, APIError

class BlindAPITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'images').mkdir();(self.root/'images/a.png').write_bytes(b'fixture')
        cases=[]
        for n in range(7):
            cases.append(dict(id=f'case{n}',query=f'Fixture query {n}',source_pair_id=f'SECRET_PAIR_{n}',split='SECRET_TEST',old_label={'winner':'SECRET_MODEL'},candidates={s:dict(image_id=f'img{n}{s}',file='a.png',width=10,height=10) for s in 'ab'}))
        (self.root/'private-data.json').write_text(json.dumps(dict(version='fixture-v1',cases=cases)))
        self.api=BlindRMAPI(self.root,self.root/'images')
        self.s=self.api.create_session(dict(nickname='test',preview=True))
        self.r=self.api.authenticate({'Authorization':'Bearer '+self.s['token']})
        self.cid=self.s['state']['order'][0]
    def tearDown(self):self.temp.cleanup()
    def payload(self,**kw):
        p=dict(case_id=self.cid,choice='left',confidence='certain',familiar=False,note='visible evidence',expected_revision=0,request_id='request_0001');p.update(kw);return p
    def test_blinding_and_fixed_assignment(self):
        public=json.dumps(self.api.state(self.r))+json.dumps(self.api.case(self.r,self.cid))
        for forbidden in ['SECRET','old_label','source_pair_id','winner_slot','split','a.png']:
            self.assertNotIn(forbidden,public)
        plan=json.loads(self.r['plan']);self.assertEqual(len({p['id'] for p in plan}),7)
        self.assertLessEqual(abs(sum(p['left']=='a' for p in plan)-sum(p['left']=='b' for p in plan)),1)
        reloaded=BlindRMAPI(self.root,self.root/'images')
        self.assertEqual(reloaded.case(self.r,self.cid),self.api.case(self.r,self.cid))
    def test_retry_does_not_duplicate_vote_and_updates_preserve_history(self):
        p=self.payload();first=self.api.vote(self.r,p);again=self.api.vote(self.r,p)
        self.assertEqual(first['answer'],again['answer']);self.assertTrue(again['replayed'])
        self.api.vote(self.r,self.payload(choice='right',expected_revision=1,request_id='request_0002'))
        state=self.api.state(self.r);self.assertEqual(state['counts']['rated'],1);self.assertEqual(state['answers'][self.cid]['revision'],2)
        with self.api.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM events').fetchone()[0],2)
            row=db.execute('SELECT winner_slot FROM answers').fetchone()
            left=next(p['left'] for p in json.loads(self.r['plan']) if p['id']==self.cid)
            self.assertEqual(row['winner_slot'],'b' if left=='a' else 'a')
    def test_two_tabs_cannot_silently_overwrite(self):
        def cast(i):
            try:self.api.vote(self.r,self.payload(request_id=f'request_{i:04d}'));return 200
            except APIError as e:return e.status
        with ThreadPoolExecutor(max_workers=2) as ex:statuses=list(ex.map(cast,[1,2]))
        self.assertEqual(sorted(statuses),[200,409])
    def test_reviewer_isolation_skip_and_persistence(self):
        self.api.vote(self.r,self.payload(choice='skip'))
        other=self.api.create_session(dict(nickname='other'))
        r2=self.api.authenticate({'Authorization':'Bearer '+other['token']})
        self.assertEqual(self.api.state(r2)['answers'],{})
        reloaded=BlindRMAPI(self.root,self.root/'images')
        self.assertEqual(reloaded.state(self.r)['counts'],dict(total=7,saved=1,rated=0,skipped=1))
        with self.api.connect() as db:
            self.assertEqual(db.execute('SELECT is_test FROM raters WHERE token_hash=?',(self.r['token_hash'],)).fetchone()[0],1)
    def test_bad_votes_and_auth_rejected(self):
        for kwargs in [dict(case_id='not-real'),dict(choice='winner'),dict(expected_revision=-1),dict(familiar='yes'),dict(note='x'*1001)]:
            with self.assertRaises(APIError):self.api.vote(self.r,self.payload(**kwargs))
        with self.assertRaises(APIError):self.api.authenticate({'Authorization':'Bearer '+'0'*64})
        with self.api.connect() as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM answers').fetchone()[0],0)

if __name__=='__main__':unittest.main()
