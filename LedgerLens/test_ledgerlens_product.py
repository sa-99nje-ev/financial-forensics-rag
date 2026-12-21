"""Offline integration tests: actual corpus, test-only provider doubles; no paid requests."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
import ledger_release as frozen
from ledgerlens_product import create_app, parse_claims, verified_citation, full_passage

class OfflineProvider:
    """Transport double only. Its test responses are never benchmark predictions."""
    def __init__(self): self.calls=[]; self.fail=False; self.bad=False; self.low=False
    def call(self,kind,body):
        self.calls.append(kind)
        if self.fail: raise frozen.ProviderFailure("PROVIDER_NETWORK_UNCERTAIN")
        if kind.startswith("snap"):
            return {"answers":{k:{"noul":0.1 if self.low and kind=="snap_brief_grounding" else 0.9} for k in body["questions"]}}
        # Extract an actual supplied excerpt for a deterministic integration test.
        context=json.loads(body["messages"][0]["content"].split("\n",1)[1])
        if kind=="savant_evidence_brief":
            key,text=next(iter(context["sources"].items()))
            data={"abstain":False,"claims":("P999" if self.bad else key)+" | "+text[:100].replace("\n"," ")}
        elif kind=="savant_qualitative":
            text=context["passages"][0].split(": ",1)[1]
            data={"abstain":False,"answer":text[:100],"citations":["P999" if self.bad else "P1"]}
        else:
            raise AssertionError(kind)
        return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(data)}}]}

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retrieval=frozen.Retrieval()
        cls.cases={}
        for dataset in ("finrank","finqa"):
            row=cls.retrieval.evidence.questions(dataset,split="dev")[0]
            cls.cases[dataset]={"dataset":dataset,"scope":row["scope"],"question":row["question"]}
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.p=OfflineProvider()
        self.env=patch.dict(os.environ,{"ALLOW_EXTERNAL_DATA":"yes"})
        self.env.start()
        self.client=TestClient(create_app(runtime=Path(self.tmp.name),provider=self.p))
        self.client.__enter__()
    def tearDown(self):
        self.client.__exit__(None,None,None);self.env.stop();self.tmp.cleanup()
    def test_catalog_ui_and_security(self):
        r=self.client.get("/")
        self.assertEqual(r.status_code,200)
        self.assertIn("Content-Security-Policy",r.headers)
        self.assertIn("Research workspace",r.text)
        self.assertEqual(self.client.get("/assets/app.js").status_code,200)
        d=self.client.get("/api/catalog").json()
        self.assertEqual({x["dataset"]:x["passages"] for x in d["datasets"]},json.loads(frozen.DB.with_suffix(".json").read_text())["evidence"])
        self.assertEqual(self.client.post("/api/search",json=self.cases["finrank"],headers={"Sec-Fetch-Site":"cross-site"}).status_code,403)
        self.assertEqual(self.p.calls,[])
    def test_real_local_retrieval_and_offsets_both_datasets(self):
        for dataset,q in self.cases.items():
            r=self.client.post("/api/search",json=q);self.assertEqual(r.status_code,200)
            data=r.json();self.assertEqual(data["ranking"],"local");self.assertTrue(data["passages"])
            for p in data["passages"]:
                full=self.client.get("/api/evidence/"+p["passage_id"]).json()
                self.assertEqual(full["scope"],q["scope"])
                for w in p["windows"]:self.assertEqual(full["text"][w["start"]:w["end"]],w["text"])
        self.assertEqual(self.p.calls,[])
    def test_consent_validation_and_unknown_scope(self):
        q=self.cases["finqa"]
        self.assertEqual(self.client.post("/api/research",json=q).status_code,403)
        self.assertEqual(self.client.post("/api/research",json={**q,"mode":"numeric","allow_external_data":True}).status_code,422)
        self.assertEqual(self.client.post("/api/search",json={**q,"scope":"unknown"}).status_code,404)
        self.assertEqual(self.client.post("/api/search",json={**q,"limit":0}).status_code,422)
        self.assertEqual(self.client.get("/api/evidence/nonexistent").status_code,404)
        with patch.dict(os.environ,{"ALLOW_EXTERNAL_DATA":"no"}):
            self.assertEqual(self.client.post("/api/research",json={**q,"allow_external_data":True}).status_code,403)
        self.assertEqual(self.p.calls,[])
    def test_claim_brief_with_actual_sources(self):
        q=self.cases["finqa"];r=self.client.post("/api/research",json={**q,"mode":"brief","allow_external_data":True})
        self.assertEqual(r.status_code,200);d=r.json();self.assertEqual(d["status"],"candidate_brief")
        self.assertEqual(self.p.calls,["snap_rerank","savant_evidence_brief","snap_brief_grounding"])
        self.assertTrue(d["claims"][0]["citations"][0]["offsets_verified"])
        self.assertIn(d["claims"][0]["citations"][0]["passage_id"],[p["passage_id"] for p in d["passages"]])
    def test_bad_claim_rejected(self):
        self.p.bad=True
        r=self.client.post("/api/research",json={**self.cases["finqa"],"mode":"brief","allow_external_data":True})
        self.assertEqual(r.json()["status"],"abstained")
        self.assertEqual(r.json()["reason"],"INVALID_CLAIM_REFERENCE")
        self.assertNotIn("snap_brief_grounding",self.p.calls)
    def test_low_support_withheld(self):
        self.p.low=True
        r=self.client.post("/api/research",json={**self.cases["finqa"],"mode":"brief","allow_external_data":True})
        self.assertEqual(r.json()["reason"],"CLAIMS_WITHHELD_BY_ADVISORY_CHECK")
        self.assertFalse(r.json()["citations"])
    def test_frozen_answer_citations(self):
        r=self.client.post("/api/research",json={**self.cases["finrank"],"mode":"answer","allow_external_data":True})
        self.assertEqual(r.status_code,200);d=r.json();self.assertEqual(d["status"],"candidate_answer")
        self.assertEqual(self.p.calls,["snap_rerank","savant_qualitative","snap_grounding"])
        self.assertTrue(all(c["offsets_verified"] for c in d["citations"]))
    def test_provider_failure_returns_local_only(self):
        self.p.fail=True
        r=self.client.post("/api/research",json={**self.cases["finqa"],"allow_external_data":True})
        d=r.json();self.assertEqual(d["ranking"],"local_fallback");self.assertEqual(d["status"],"abstained")
        self.assertTrue(d["passages"]);self.assertIsNone(d["answer"])
        self.assertEqual(self.p.calls,["snap_rerank"])
    def test_comparison_and_prevalidation(self):
        q=self.cases["finqa"];other=next(s for s in self.retrieval.evidence.scopes("finqa") if s!=q["scope"])
        body={"dataset":"finqa","question":q["question"],"scopes":[q["scope"],other]}
        r=self.client.post("/api/compare",json=body);self.assertEqual(r.status_code,200)
        self.assertEqual([d["scope"] for d in r.json()["groups"]],body["scopes"])
        self.assertEqual(self.client.post("/api/compare",json={**body,"scopes":[other,other]}).status_code,422)
        self.assertEqual(self.client.post("/api/compare",json={**body,"scopes":[other,"unknown"],"mode":"answer","allow_external_data":True}).status_code,404)
        self.assertEqual(self.p.calls,[])
    def test_operations_and_benchmark_artifact_availability(self):
        r=self.client.post("/api/search",json=self.cases["finqa"]);self.assertEqual(r.status_code,200)
        d=self.client.get("/api/operations").json();self.assertTrue(d["recent"]);self.assertEqual(d["recent"][0]["request_id"],r.json()["request_id"])
        self.assertNotIn("question",d["recent"][0]);self.assertEqual(self.client.get("/api/benchmark").status_code,200)
    def test_tampered_source_offsets_rejected(self):
        q=frozen.Query(**self.cases["finqa"])
        part=self.retrieval.candidates(q)[0];part["windows"][0]["start"]+=1
        with self.assertRaises(frozen.InvalidOutput):verified_citation(self.retrieval,q,part)
    def test_questions_only_development_no_gold(self):
        data=self.client.get("/api/questions",params={"dataset":"finqa","scope":self.cases["finqa"]["scope"]}).json()
        self.assertTrue(data)
        for r in data:self.assertEqual(set(r),{"id","scope","question"})
    def test_small_concurrent_local_api_run(self):
        rows=self.retrieval.evidence.questions("finqa",split="dev")[:8]
        def one(row):return self.client.post("/api/search",json={"dataset":"finqa","scope":row["scope"],"question":row["question"]}).status_code
        with ThreadPoolExecutor(max_workers=4) as pool:statuses=list(pool.map(one,rows))
        self.assertEqual(statuses,[200]*len(rows));self.assertEqual(self.p.calls,[])

if __name__=="__main__":unittest.main(verbosity=2)
