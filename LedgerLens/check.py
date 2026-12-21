"""Integration checks use only published financial data."""
import json
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
from fastapi.testclient import TestClient
from api import create_app
from src.evidence import Evidence

class RealCorpusChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=tempfile.TemporaryDirectory()
        cls.engine=Evidence()
        cls.client=TestClient(create_app(cls.engine,activity=Path(cls.folder.name)/'activity.sqlite'))
    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.folder.cleanup()
    def test_population(self):
        r=self.client.get('/health').json()
        manifest=json.loads(self.engine.db.with_suffix('.json').read_text())
        self.assertEqual(r['passages'],manifest['evidence'])
        self.assertGreater(sum(r['passages'].values()),0)
    def test_search_catalog(self):
        for d in ['finrank','finqa']:
            candidates=self.client.get('/questions',params={'dataset':d}).json()
            self.assertTrue(candidates)
            with closing(self.engine.connect()) as c:
                for q in candidates[:5]:
                    r=self.client.post('/search',json={'dataset':d,'scope':q['scope'],'question':q['question']})
                    self.assertEqual(r.status_code,200)
                    for p in r.json()['passages']:
                        row=c.execute('SELECT * FROM evidence WHERE id=?',(p['passage_id'],)).fetchone()
                        self.assertEqual((row['dataset'],row['scope'],row['text']),(d,q['scope'],p['text']))
                    self.assertNotIn('answer',q)
                    self.assertNotIn('gold',q)
    def test_consent_and_validation(self):
        q=self.engine.questions('finqa')[0]
        body={'dataset':'finqa','scope':q['scope'],'question':q['question']}
        self.assertEqual(self.client.post('/ask',json=body).status_code,403)
        self.assertEqual(self.client.post('/search',json={**body,'limit':0}).status_code,422)
        self.assertEqual(self.client.post('/search',json={**body,'scope':'invalid'}).status_code,404)
    def test_integrity(self):
        with closing(self.engine.connect()) as c:
            self.assertEqual(c.execute('PRAGMA quick_check').fetchone()[0],'ok')
            for row in c.execute('SELECT dataset,scope,gold FROM questions WHERE eligible=1'):
                for key in json.loads(row['gold']):
                    p=c.execute('SELECT dataset,scope FROM evidence WHERE id=?',(key,)).fetchone()
                    self.assertIsNotNone(p)
                    self.assertEqual(tuple(p),(row['dataset'],row['scope']))

if __name__=='__main__': unittest.main(verbosity=2)
