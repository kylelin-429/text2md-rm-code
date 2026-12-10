import copy
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer
from server import Store, Handler, Conflict

ROOT = Path(__file__).resolve().parents[2] / 'arena-512-local'

class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(ROOT, self.temp.name)
        self.ids = list(sorted(self.store.case_ids))
    def tearDown(self):
        self.temp.cleanup()
    def state(self, name, choice):
        return {'task': self.store.dataset['task'], 'fingerprint': self.store.dataset['fingerprint'], 'reviewer': name,
                'current': self.ids[0], 'autoNext': False, 'language': 'original', 'votes': {self.ids[0]: {'choice': choice, 'note': '独立备注', 'flag': True}}}
    def test_names_remain_independent_after_restart(self):
        self.store.write('agent-A', 0, self.state('agent-A', 'left'))
        self.store.write('agent-B', 0, self.state('agent-B', 'right'))
        restarted = Store(ROOT, self.temp.name)
        self.assertEqual(restarted.read('agent-A')['state']['votes'][self.ids[0]]['choice'], 'left')
        self.assertEqual(restarted.read('agent-B')['state']['votes'][self.ids[0]]['choice'], 'right')
        self.assertNotEqual(self.store.path('agent-A'), self.store.path('agent-B'))
    def test_same_name_stale_revision_is_rejected(self):
        self.store.write('same', 0, self.state('same', 'left'))
        with self.assertRaises(Conflict):
            self.store.write('same', 0, self.state('same', 'right'))
        self.assertEqual(self.store.read('same')['state']['votes'][self.ids[0]]['choice'], 'left')
    def test_concurrent_writers_cannot_overwrite(self):
        def write(choice):
            try:
                self.store.write('same', 0, self.state('same', choice))
                return True
            except Conflict:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(write, ['left', 'right'])), 1)
        self.assertEqual(self.store.read('same')['revision'], 1)
    def test_bad_payload_leaves_file_unchanged(self):
        self.store.write('valid', 0, self.state('valid', 'tie'))
        original = self.store.path('valid').read_bytes()
        bad = self.state('valid', 'left'); bad['votes']['unknown'] = {'choice':'right'}
        with self.assertRaises(ValueError):
            self.store.write('valid', 1, bad)
        self.assertEqual(self.store.path('valid').read_bytes(), original)
    def test_http_persistence_and_private_files(self):
        srv = ThreadingHTTPServer(('127.0.0.1', 0), Handler); srv.store = self.store
        thread = threading.Thread(target=srv.serve_forever, daemon=True); thread.start()
        base = 'http://127.0.0.1:'+str(srv.server_port)
        try:
            payload = json.dumps({'revision':0,'state':self.state('http-agent','tie')}).encode()
            request = Request(base+'/api/session?name=http-agent', data=payload, method='PUT', headers={'Content-Type':'application/json'})
            with urlopen(request) as r: self.assertEqual(json.load(r)['revision'],1)
            with urlopen(base+'/api/session?name=http-agent') as r: self.assertEqual(json.load(r)['state']['reviewer'],'http-agent')
            for path in ['/.sessions/'+self.store.path('http-agent').name,'/server.py','/images/../.sessions/'+self.store.path('http-agent').name]:
                with self.assertRaises(HTTPError) as error: urlopen(base+path)
                self.assertEqual(error.exception.code,404)
            request.add_header('Origin','https://unrelated.example')
            with self.assertRaises(HTTPError) as error: urlopen(request)
            self.assertEqual(error.exception.code,403)
        finally:
            srv.shutdown(); srv.server_close(); thread.join()

if __name__ == '__main__': unittest.main(verbosity=2)
