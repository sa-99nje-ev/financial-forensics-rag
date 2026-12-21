"""Optional persistent dense index for the entire real corpus."""
import hashlib
import json
import os
from contextlib import closing
from .datasets import DB
from .evidence import Evidence
from .embeddings import Encoder
from .vector_store import Store

def collection_name(db):
    manifest=db.with_suffix('.json')
    return 'ledger_'+hashlib.sha256(manifest.read_bytes()).hexdigest()[:24]

class Dense:
    def __init__(self,db=DB,build=False):
        from qdrant_client import models
        self.models=models
        self.encoder=Encoder()
        self.store=Store(collection=collection_name(db))
        self.db=db
        with closing(Evidence(db).connect()) as c:
            total=c.execute('SELECT count(*) FROM evidence').fetchone()[0]
            if build:
                cursor=c.execute('SELECT * FROM evidence ORDER BY id')
                done=0
                while rows:=cursor.fetchmany(64):
                    parts=[dict(chunk_id=r['id'],document_id=r['id'],text=r['text'],kind='financial',dataset=r['dataset'],scope=r['scope']) for r in rows]
                    vec=self.encoder.encode([p['text'] for p in parts])
                    if not done: self.store.ensure(vec.shape[1])
                    self.store.upsert(parts,vec)
                    done+=len(parts)
                    print(f'{done}/{total}',flush=True)
            if not self.store.client.collection_exists(self.store.collection) or self.store.client.count(self.store.collection,exact=True).count!=total:
                raise RuntimeError('Dense index incomplete. Run python -m src.dense')

    def search(self,q,dataset,scope):
        m=self.models
        filt=m.Filter(must=[m.FieldCondition(key=k,match=m.MatchValue(value=v)) for k,v in [('dataset',dataset),('scope',scope)]])
        return [p.payload['chunk_id'] for p in self.store.client.query_points(self.store.collection,query=self.encoder.encode([q],query=True)[0].tolist(),query_filter=filt,limit=30,with_payload=True).points]

if __name__=='__main__':
    Dense(build=True)
