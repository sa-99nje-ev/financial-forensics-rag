"""Authenticated Render deployment using Supabase S3 and Upstash Redis.
Original Product, Retrieval and citation checks are reused without modifying frozen code.
"""
from __future__ import annotations
import base64, collections, hashlib, json, logging, os, secrets, threading, time, uuid
from contextlib import asynccontextmanager, closing
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
import redis
from fastapi import FastAPI, HTTPException, Query as Param, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cloud.real_cloud import ROOT, config, need, storage, fetch_bundle, canonical
import ledger_release as frozen
import ledgerlens_product as product

LOG=logging.getLogger("ledgerlens.cloud")
TTL=600

class Offline:
    def call(self,kind,body):
        raise frozen.ProviderFailure("HOSTED_INFERENCE_DISABLED")

class CloudRetrieval(frozen.Retrieval):
    def __init__(self,db,cache,run):
        super().__init__(db)
        self.cache,self.run=cache,run
        self.local=threading.local()

    @lru_cache(maxsize=1)
    def window_index(self,scope):
        # Keep at most one company TF-IDF matrix in the free hosting tier.
        return frozen.Retrieval.window_index.__wrapped__(self,scope)

    def key(self,q):
        raw=canonical(q.model_dump(exclude={"allow_external_data"}))
        return "ledgerlens:cloud:v1:"+self.run+":"+hashlib.sha256(raw).hexdigest()

    def candidates(self,q):
        key=self.key(q);self.local.status="miss"
        try:
            raw=self.cache.get(key)
            if raw is not None:
                results=json.loads(raw)
                if not isinstance(results,list) or any(not isinstance(p,dict) or not {"passage_id","text","windows","source"}<=p.keys() for p in results):
                    raise ValueError("Invalid cache entry")
                self.local.status="hit";return results
        except (redis.RedisError,ValueError,TypeError):
            self.local.status="bypass"
        result=super().candidates(q)
        try:self.cache.setex(key,TTL,canonical(result))
        except redis.RedisError:self.local.status="bypass"
        return result

def redis_connection():
    url=need("LEDGER_REDIS_URL")
    p=urlsplit(url)
    if p.scheme!="rediss" or not p.hostname or not p.hostname.endswith(".upstash.io"):
        raise ValueError("LEDGER_REDIS_URL must be the Upstash TLS TCP URL")
    return redis.Redis.from_url(url,socket_connect_timeout=3,socket_timeout=3,
                               ssl_cert_reqs="required",health_check_interval=30,
                               max_connections=4)

def build_app(db,report,manifest,run,cache,password,host,provider=None,live=False):
    if len(password)<24:raise ValueError("Demo password must have at least 24 characters")
    r=CloudRetrieval(db,cache,run)
    engine=product.Product(r,provider or Offline())
    lock=threading.BoundedSemaphore(1)
    counts={};recent=collections.deque(maxlen=20);metrics_lock=threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        try:yield
        finally:
            cache.close()
            if provider is not None:provider.close()

    app=FastAPI(title="LedgerLens · Cloud Evidence API",lifespan=lifespan,docs_url="/docs")
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=[host,"localhost","127.0.0.1","testserver"])
    expected=("ledger:"+password).encode()
    @app.middleware("http")
    async def security(req:Request,call_next):
        if req.url.path!="/healthz":
            auth=req.headers.get("authorization","")
            try:valid=auth.startswith("Basic ") and secrets.compare_digest(base64.b64decode(auth[6:],validate=True),expected)
            except (ValueError,TypeError):valid=False
            if not valid:return JSONResponse({"detail":"Authentication required"},status_code=401,headers={"WWW-Authenticate":'Basic realm="LedgerLens"',"Cache-Control":"no-store"})
            if req.method=="POST" and req.headers.get("sec-fetch-site")=="cross-site":
                return JSONResponse({"detail":"Cross-site submission blocked"},status_code=403)
        response=await call_next(req)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["X-Frame-Options"]="DENY"
        if req.url.path=="/":
            response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        return response

    def execute(q,mode):
        if mode!="search" and (not live or not q.allow_external_data):
            raise HTTPException(403,"Hosted generation disabled or source authorization missing")
        if not lock.acquire(False):raise HTTPException(429,"Busy; retry")
        t=time.perf_counter();rid=uuid.uuid4().hex;outcome="error"
        try:
            result=engine.run(q,mode);outcome=result["status"]
            result["cache_status"]=r.local.status
            result["trace"].insert(0,{"step":"managed_redis","outcome":r.local.status})
            return {**result,"request_id":rid,"elapsed_ms":round((time.perf_counter()-t)*1000,2)}
        except LookupError:
            outcome="unknown_scope";raise HTTPException(404,"Unknown source scope")
        except Exception as exc:
            LOG.error("Cloud request failed: %s",type(exc).__name__)
            raise HTTPException(503,"Evidence processing unavailable")
        finally:
            elapsed=(time.perf_counter()-t)*1000
            with metrics_lock:
                key=(mode,q.dataset,outcome);prev=counts.setdefault(key,[0,0.0]);prev[0]+=1;prev[1]+=elapsed
                recent.append({"request_id":rid,"created":time.time(),"action":mode,"dataset":q.dataset,"outcome":outcome,"elapsed_ms":elapsed})
            lock.release()

    app.mount("/assets",StaticFiles(directory=product.UI),name="assets")
    @app.get("/",include_in_schema=False)
    def home():return FileResponse(product.UI/"index.html")
    @app.get("/healthz")
    def health():return {"status":"ready"}
    @app.get("/api/cloud/status")
    def status():
        try:connected=bool(cache.ping())
        except redis.RedisError:connected=False
        return {"deployment_id":run,"storage_verified":True,"redis_connected":connected,
                "counts":manifest["counts"],"ttl_seconds":TTL,"live_generation":live,
                "license":manifest.get("license"),"sources":manifest.get("sources",[])}
    @app.get("/api/catalog")
    def catalog():
        with closing(r.connect()) as c:
            datasets=[dict(x) for x in c.execute("SELECT dataset,count(*) passages,count(DISTINCT scope) scopes FROM evidence GROUP BY dataset")]
            questions=[dict(x) for x in c.execute("SELECT dataset,split,count(*) count,sum(eligible) eligible FROM questions GROUP BY dataset,split")]
        return {"datasets":datasets,"questions":questions,"external_allowed":live,"provider_configured":live,
                "models":{"rerank":frozen.SNAP,"synthesis":frozen.SAVANT}}
    @app.get("/api/scopes")
    def scopes(dataset:frozen.Dataset,filter:str=Param("",max_length=500),offset:int=Param(0,ge=0,le=100000)):
        return r.evidence.scopes(dataset,filter,offset)
    @app.get("/api/questions")
    def questions(dataset:frozen.Dataset,scope:str|None=Param(None,max_length=500),offset:int=Param(0,ge=0,le=100000)):
        return r.evidence.questions(dataset,scope,"dev",offset)
    @app.get("/api/evidence/{pid}")
    def evidence(pid:str):
        if len(pid)>200:raise HTTPException(422,"Invalid passage ID")
        try:return product.full_passage(r,pid)
        except LookupError:raise HTTPException(404,"Passage not found")
    @app.get("/api/benchmark")
    def benchmarks():return report
    @app.get("/api/operations")
    def operations():
        with metrics_lock:
            groups=[{"action":k[0],"dataset":k[1],"outcome":k[2],"requests":v[0],"mean_ms":round(v[1]/v[0],2)} for k,v in counts.items()]
            entries=list(reversed(recent))
        return {"groups":groups,"recent":entries,"journal":provider.metrics() if live else [],
                "token_usage":frozen.token_accounting(provider) if live else {},
                "note":"Current instance only; provider journal is ephemeral."}
    @app.post("/api/search")
    async def search(q:frozen.Query):return await run_in_threadpool(execute,q,"search")
    @app.post("/api/research")
    async def research(q:product.ResearchQuery):
        if not live or not q.allow_external_data:raise HTTPException(403,"Hosted generation disabled or source authorization missing")
        base=frozen.Query(**q.model_dump(exclude={"mode"}))
        return await run_in_threadpool(execute,base,q.mode)
    @app.post("/api/compare")
    async def compare(q:product.Comparison):
        if q.mode!="search" and (not live or not q.allow_external_data):raise HTTPException(403,"Source authorization required")
        def work():
            with closing(r.connect()) as c:
                for scope in q.scopes:
                    if not c.execute("SELECT 1 FROM evidence WHERE dataset=? AND scope=? LIMIT 1",(q.dataset,scope)).fetchone():raise HTTPException(404,"Unknown source scope")
            groups=[execute(frozen.Query(dataset=q.dataset,scope=s,question=q.question,allow_external_data=q.allow_external_data),q.mode) for s in q.scopes]
            return {"status":"comparison","groups":groups,"note":"Independent scopes","request_id":uuid.uuid4().hex,"elapsed_ms":sum(x["elapsed_ms"] for x in groups)}
        return await run_in_threadpool(work)
    @app.post("/api/cloud/evict")
    def evict(q:frozen.Query):
        try:cache.delete(r.key(q))
        except redis.RedisError:raise HTTPException(503,"Redis unavailable")
        return {"evicted":True}
    return app

def create_app():
    config()
    run=need("LEDGER_DEPLOY_ID");password=need("LEDGER_DEMO_PASSWORD")
    if len(password)<24:raise ValueError("Demo password must have at least 24 characters")
    host=need("RENDER_EXTERNAL_HOSTNAME")
    runtime=Path(os.getenv("LEDGERLENS_RUNTIME","/tmp/ledgerlens"))
    client,bucket=storage()
    try:db,report,manifest=fetch_bundle(client,bucket,run,runtime)
    finally:client.close()
    cache=redis_connection()
    live=os.getenv("LEDGER_CLOUD_LIVE")=="yes"
    provider=None
    if live:
        if os.getenv("ALLOW_EXTERNAL_DATA")!="yes":raise ValueError("External data authorization missing")
        provider=frozen.SubQ(runtime/"requests.sqlite")
        if not provider.key:raise ValueError("SubQ API key missing")
    print("LedgerLens cloud snapshot verified; hosted API starting",flush=True)
    return build_app(db,report,manifest,run,cache,password,host,provider,live)
