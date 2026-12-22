"""Publish a private LedgerLens deployment bundle and verify the real HTTPS app.
Use only with authorized dataset rights. Never upload raw evaluation gold or keys.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, os, re, shutil, sqlite3, statistics, sys, tempfile, time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import boto3
import httpx
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREFIX = "ledgerlens/deployment-v1/"
HEX = re.compile(r"[0-9a-f]{64}")
MAX_COMPRESSED = 49_000_000
MAX_DB = 200_000_000

def config():
    load_dotenv(ROOT / ".env", override=False)

def need(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError("Missing environment variable: " + name)
    return value

def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def filehash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def settings():
    url = need("LEDGER_S3_ENDPOINT")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".supabase.co") or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Use the HTTPS Supabase S3 endpoint displayed in Storage settings")
    return url, need("LEDGER_S3_BUCKET")

def storage():
    endpoint, bucket = settings()
    client = boto3.client("s3", endpoint_url=endpoint, region_name=need("LEDGER_S3_REGION"),
                          aws_access_key_id=need("LEDGER_S3_ACCESS_KEY"),
                          aws_secret_access_key=need("LEDGER_S3_SECRET_KEY"),
                          config=Config(signature_version="s3v4", s3={"addressing_style":"path"},
                                        request_checksum_calculation="when_required",
                                        response_checksum_validation="when_required",
                                        connect_timeout=10, read_timeout=120,
                                        retries={"mode":"standard","total_max_attempts":3}))
    return client, bucket

def base(run):
    if not HEX.fullmatch(run):
        raise ValueError("Invalid deployment ID")
    return PREFIX + run + "/"

def snapshot(source, target):
    """Preserve evidence and FTS index. Remove answer/gold data and non-dev questions."""
    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro",uri=True)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
        counts = dict(src.execute("SELECT dataset,count(*) FROM evidence GROUP BY dataset"))
        dst.execute("PRAGMA secure_delete=ON")
        dst.execute("DELETE FROM questions WHERE split != 'dev'")
        dst.execute("UPDATE questions SET answer='',gold='[]'")
        # Remove gold-role and record associations from source metadata; preserve source text and passage IDs.
        for pid, raw in dst.execute("SELECT id,source FROM evidence WHERE dataset='finrank'").fetchall():
            value = json.loads(raw)
            if isinstance(value,list):
                value = [{k:v for k,v in row.items() if k not in ("role","record_id")} for row in value]
                dst.execute("UPDATE evidence SET source=? WHERE id=?",(json.dumps(value,ensure_ascii=False),pid))
        dst.commit()
        dst.execute("VACUUM")
        if dst.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Snapshot integrity check failed")
        if dict(dst.execute("SELECT dataset,count(*) FROM evidence GROUP BY dataset")) != counts:
            raise RuntimeError("Evidence count changed")
        if dst.execute("SELECT count(*) FROM questions WHERE split!='dev' OR answer!='' OR gold!='[]'").fetchone()[0]:
            raise RuntimeError("Protected evaluation fields remain")
    return counts

def compress(source,target):
    with Path(source).open("rb") as src, Path(target).open("wb") as out:
        with gzip.GzipFile(filename="",mode="wb",fileobj=out,compresslevel=5,mtime=0) as gz:
            shutil.copyfileobj(src,gz,1024*1024)
    if Path(target).stat().st_size > MAX_COMPRESSED:
        raise RuntimeError("Compressed database exceeds the free storage file limit")

def download(client,bucket,key,target,max_bytes):
    target = Path(target)
    response = client.get_object(Bucket=bucket,Key=key)
    size = 0
    with response["Body"] as stream,target.open("wb") as out:
        while block := stream.read(1024*1024):
            size += len(block)
            if size > max_bytes:
                raise ValueError("Object exceeds size limit")
            out.write(block)
    return size

def upload_verified(client,bucket,key,path,content_type):
    """Single writer, content-addressed key. Verify existing or newly uploaded bytes."""
    expected = filehash(path)
    with tempfile.TemporaryDirectory() as tmp:
        check = Path(tmp)/"check"
        try:
            download(client,bucket,key,check,path.stat().st_size)
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in ("404","NoSuchKey","NotFound"):
                raise
            with path.open("rb") as body:
                client.put_object(Bucket=bucket,Key=key,Body=body,ContentLength=path.stat().st_size,ContentType=content_type)
            download(client,bucket,key,check,path.stat().st_size)
        if check.stat().st_size != path.stat().st_size or filehash(check) != expected:
            raise RuntimeError("Stored bytes mismatch; refusing to publish: "+key)

def publish():
    if os.getenv("LEDGER_CLOUD_UPLOAD_APPROVED") != "yes":
        raise RuntimeError("Review dataset licenses and authorize private noncommercial cloud upload first")
    import ledger_release as frozen
    import ledgerlens_product as product
    report = product.benchmark_artifacts()
    if report["alignment"] != "verified":
        raise RuntimeError("Original frozen release alignment failed")
    for name in ("release","ragas","finqa_program","independent_review"):
        if report["artifacts"].get(name) is None:
            raise RuntimeError("Missing aggregate report: "+name)
    if report["artifacts"]["independent_review"].get("complete") is not True:
        raise RuntimeError("Independent review incomplete")
    client,bucket=storage()
    try:
        client.head_bucket(Bucket=bucket)
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            db=tmp/"evidence.sqlite"; gz=tmp/"evidence.sqlite.gz"; metrics=tmp/"benchmark.json"
            counts=snapshot(frozen.DB,db)
            compress(db,gz)
            report["scope"] += " Original frozen evaluation; not a new cloud end-to-end evaluation."
            metrics.write_bytes(canonical(report))
            manifest={"schema":1,"original_corpus_sha256":filehash(frozen.DB),
                      "release_script_sha256":filehash(ROOT/"ledger_release.py"),
                      "snapshot_sha256":filehash(db),"snapshot_bytes":db.stat().st_size,
                      "compressed_sha256":filehash(gz),"compressed_bytes":gz.stat().st_size,
                      "benchmark_sha256":filehash(metrics),"benchmark_bytes":metrics.stat().st_size,
                      "counts":counts,"questions":"development questions only, no answers or gold",
                      "license":"FinQA MIT; FinRank CC BY-NC 4.0; private noncommercial demo",
                      "sources":["https://github.com/czyssrs/FinQA","https://github.com/datanxt/FinRank","https://creativecommons.org/licenses/by-nc/4.0/"]}
            raw=canonical(manifest); run=digest(raw); prefix=base(run)
            m=tmp/"manifest.json"; m.write_bytes(raw)
            for key,path,kind in [("evidence.sqlite.gz",gz,"application/gzip"),
                                  ("benchmark.json",metrics,"application/json"),
                                  ("manifest.json",m,"application/json")]:
                upload_verified(client,bucket,prefix+key,path,kind)
    finally:
        client.close()
    result={"deployment_id":run,"real_storage":"Supabase S3-compatible via Boto3",
            "verified_objects":3,"source_passages":counts,"compressed_bytes":manifest["compressed_bytes"],
            "uploaded_gold":False,"complete":True}
    out=ROOT/"cloud"/"runtime";out.mkdir(parents=True,exist_ok=True)
    (out/"live_publish.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

def fetch_bundle(client,bucket,run,runtime):
    runtime=Path(runtime);runtime.mkdir(parents=True,exist_ok=True)
    prefix=base(run)
    with tempfile.TemporaryDirectory(dir=runtime) as td:
        temp=Path(td);m=temp/"manifest.json"
        download(client,bucket,prefix+"manifest.json",m,100_000)
        if filehash(m)!=run:
            raise RuntimeError("Manifest hash mismatch")
        manifest=json.loads(m.read_bytes())
        if manifest["schema"]!=1 or manifest["release_script_sha256"]!=filehash(ROOT/"ledger_release.py"):
            raise RuntimeError("Local release source differs from published bundle")
        gz=temp/"db.gz"; report=temp/"benchmark.json"
        for name,path,length,expected,cap in [
            ("evidence.sqlite.gz",gz,manifest["compressed_bytes"],manifest["compressed_sha256"],MAX_COMPRESSED),
            ("benchmark.json",report,manifest["benchmark_bytes"],manifest["benchmark_sha256"],10_000_000)]:
            if not 0<length<=cap or download(client,bucket,prefix+name,path,length)!=length or filehash(path)!=expected:
                raise RuntimeError("Invalid bundle object: "+name)
        db=temp/"evidence.sqlite"; n=0
        with gzip.open(gz,"rb") as src, db.open("wb") as dst:
            while block:=src.read(1024*1024):
                n+=len(block)
                if n>min(MAX_DB,manifest["snapshot_bytes"]):
                    raise RuntimeError("Decompressed database exceeds limit")
                dst.write(block)
        if n!=manifest["snapshot_bytes"] or filehash(db)!=manifest["snapshot_sha256"]:
            raise RuntimeError("Snapshot SHA-256 mismatch")
        with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True)) as c:
            if c.execute("PRAGMA quick_check").fetchone()[0]!="ok" or dict(c.execute("SELECT dataset,count(*) FROM evidence GROUP BY dataset"))!=manifest["counts"]:
                raise RuntimeError("Snapshot validation failed")
            if c.execute("SELECT count(*) FROM questions WHERE split!='dev' OR answer!='' OR gold!='[]'").fetchone()[0]:
                raise RuntimeError("Snapshot contains protected fields")
        data=json.loads(report.read_bytes())
        db.replace(runtime/"evidence.sqlite")
    return runtime/"evidence.sqlite", data, manifest

def verify(url):
    parsed=urlsplit(url)
    if parsed.scheme!="https" or not parsed.hostname or not parsed.hostname.endswith(".onrender.com") or parsed.username or parsed.password or parsed.path not in ("","/") or parsed.query or parsed.fragment:
        raise ValueError("Provide the exact HTTPS Render service URL")
    import ledger_release as frozen
    baseline=frozen.Retrieval()
    def signature(parts):
        return [(p["passage_id"],p["text"],p["source"],[(w["start"],w["end"],w["text"]) for w in p["windows"]]) for p in parts]
    rows=[]
    with httpx.Client(base_url=url.rstrip("/"),auth=("ledger",need("LEDGER_DEMO_PASSWORD")),
                      timeout=httpx.Timeout(120,connect=20),follow_redirects=False) as api:
        def get(path,**kwargs):
            r=api.get(path,**kwargs);r.raise_for_status();return r.json()
        def post(path,body):
            t=time.perf_counter();r=api.post(path,json=body);r.raise_for_status()
            return r.json(),(time.perf_counter()-t)*1000
        status=get("/api/cloud/status")
        if not status["storage_verified"] or not status["redis_connected"]:
            raise RuntimeError("Hosted storage or Redis is not ready")
        if status["deployment_id"]!=need("LEDGER_DEPLOY_ID"):
            raise RuntimeError("Render is serving a different deployment")
        for dataset in ("finqa","finrank"):
            questions=get("/api/questions",params={"dataset":dataset})[:5]
            if len(questions)!=5:
                raise RuntimeError("Insufficient real development questions")
            for q in questions:
                body={"dataset":dataset,"scope":q["scope"],"question":q["question"]}
                post("/api/cloud/evict",body)
                a,cold=post("/api/search",body);b,warm=post("/api/search",body)
                if a["cache_status"]!="miss" or b["cache_status"]!="hit" or not a["passages"] or a["passages"]!=b["passages"]:
                    raise RuntimeError("Cloud cache equivalence test failed")
                local=baseline.candidates(frozen.Query(**body))[:8]
                if signature(a["passages"])!=signature(local):
                    raise RuntimeError("Hosted retrieval differs from original local evidence")
                rows.append({"dataset":dataset,"cold_ms":cold,"warm_ms":warm,
                             "cold_backend_ms":a["elapsed_ms"],"warm_backend_ms":b["elapsed_ms"]})
                print("PASS",dataset,len(rows),flush=True)
        report={"complete":True,"services":{"compute":"Render","storage":"Supabase S3-compatible","cache":"Upstash Redis"},
                "deployment_id":status["deployment_id"],"queries":len(rows),"hits":len(rows),"misses":len(rows),
                "identical_passages":True,"original_local_evidence_parity":True,"provider_calls":0,"median_https_cold_ms":statistics.median(x["cold_ms"] for x in rows),
                "median_https_warm_ms":statistics.median(x["warm_ms"] for x in rows),
                "median_backend_cold_ms":statistics.median(x["cold_backend_ms"] for x in rows),
                "median_backend_warm_ms":statistics.median(x["warm_backend_ms"] for x in rows),
                "protocol":"Five published development questions per dataset; exact cache eviction, one miss and one hit. Cold can include local index construction. No LLM calls."}
        out=ROOT/"cloud"/"runtime";out.mkdir(parents=True,exist_ok=True)
        (out/"live_cloud_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))

if __name__=="__main__":
    config()
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("publish")
    v=sub.add_parser("verify");v.add_argument("--url",required=True)
    args=p.parse_args()
    if args.command=="publish":publish()
    else:verify(args.url)
