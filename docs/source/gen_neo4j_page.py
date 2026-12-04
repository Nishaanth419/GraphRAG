import json, html
from graphrag_demo.neo4j_store import connect, Neo4jGraphRAG, OVERFETCH
from graphrag_demo.graph import question_spans
from graphrag_demo.embed import embed
D=json.load(open("docs/source/neo4j_dump.json"))
drv=connect(); n4=Neo4jGraphRAG(drv)
def q(c,**p):
    with drv.session() as s: return s.run(c,**p).data()
QL="Whose teams are affected if Corvus Cloud goes down?"
QG="What are the biggest vendor risks across our systems?"
spans=question_spans(QL); link=[]
for sp,v in zip(spans,embed(spans)):
    r=q("CALL db.index.vector.queryNodes('entity_embedding',$k,$v) YIELD node,score RETURN node.name AS n,score ORDER BY score DESC LIMIT 3",k=OVERFETCH,v=[float(x) for x in v])
    link.append((sp,[(x["n"],round(2*x["score"]-1,3),round(x["score"],3)) for x in r]))
seeds,edges=n4.local_search(QL,5)
vg=[float(x) for x in embed([QG])[0]]
gl=q("CALL db.index.vector.queryNodes('community_embedding',$k,$v) YIELD node,score RETURN node.id AS id,node.summary AS s,score ORDER BY score DESC",k=10,v=vg)
e=html.escape
def tbl(head,rows):
    return "<table><tr>"+"".join(f"<th>{e(h)}</th>" for h in head)+"</tr>"+"".join("<tr>"+"".join(f"<td>{e(str(c))}</td>" for c in r)+"</tr>" for r in rows)+"</table>"
comm={}
for x in D["entities"]: comm.setdefault(x["comm"],[]).append(x)
cc="".join(f"<div class='card'><b>Community {c['id']}</b> <span class='m'>embedding: {c['dims']} floats, starts {[round(v,3) for v in c['head']]}</span><p>{e(c['summary'])}</p><p class='m'>Entities: "+", ".join(e(x['name']) for x in comm.get(c['id'],[]))+"</p></div>" for c in D["comms"])
idx=tbl(["name","type","on","state","detail"],[[i["name"],i["type"],f"{i['labelsOrTypes']}.{i['properties']}" if i["labelsOrTypes"] else i["entityType"],f"{i['state']} {i['populationPercent']:.0f}%", ("HNSW m=%s, ef_construction=%s, quantization=%s, %s, dims=%s"%(i['options']['indexConfig']['vector.hnsw.m'],i['options']['indexConfig']['vector.hnsw.ef_construction'],i['options']['indexConfig']['vector.quantization.enabled'],i['options']['indexConfig']['vector.similarity_function'],i['options']['indexConfig']['vector.dimensions'])) if i["type"]=="VECTOR" else i["options"]["indexProvider"]] for i in D["indexes"]])
ent=tbl(["Entity.name","IN_COMMUNITY","len(embedding)","embedding[0..4]"],[[x["name"],x["comm"],x["dims"],[round(v,3) for v in x["head"]]] for x in D["entities"]])
ed=tbl(["(a)","[:REL {rel}]","(b)","{doc}"],[[x["s"],x["rel"],x["o"],x["doc"]] for x in D["edges"]])
lk="".join(f"<h4>span: “{e(sp)}”</h4>"+tbl(["nearest Entity","cosine","Neo4j score=(1+cos)/2"],r) for sp,r in link if r and r[0][1]>=0.5)
lk_hit=[(sp,r[0]) for sp,r in link if r and r[0][1]>=0.75]
gt=tbl(["Community","Neo4j score","summary (start)"],[[g["id"],round(g["score"],3),g["s"][:110]+"…"] for g in gl])
ls=tbl(["(a)","rel","(b)","doc"],edges)
page=f"""<!doctype html><html><head><meta charset=utf-8><title>Neo4j in GraphRAG</title><style>
body{{font:15px/1.55 system-ui;max-width:1100px;margin:24px auto;padding:0 16px;color:#1a1a1a}}
h1{{margin-bottom:4px}}h2{{margin-top:36px;border-bottom:2px solid #ddd;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}th,td{{border:1px solid #ddd;padding:4px 8px;text-align:left;vertical-align:top}}th{{background:#f4f4f4}}
code,pre{{background:#f4f4f6;border-radius:4px;font-size:13px}}pre{{padding:10px;overflow:auto}}code{{padding:1px 4px}}
.card{{border:1px solid #ddd;border-radius:8px;padding:8px 12px;margin:8px 0}}.m{{color:#666;font-size:12px}}
.box{{background:#eef6ff;border-left:4px solid #3b82f6;padding:8px 12px;margin:10px 0}}.warn{{background:#fff6e5;border-left:4px solid #f59e0b;padding:8px 12px;margin:10px 0}}
@media(prefers-color-scheme:dark){{body{{background:#16171a;color:#e8e8e8}}th{{background:#25272c}}td,th,.card{{border-color:#3a3d44}}code,pre{{background:#25272c}}.box{{background:#16263a}}.warn{{background:#33290f}}.m{{color:#999}}}}
</style></head><body>
<h1>Neo4j in this GraphRAG project</h1><div class=m>Live data read from your running database ({sum(c['c'] for c in D['counts'])} nodes, {sum(c['c'] for c in D['rels'])} relationships). Source: graphrag_demo/neo4j_store.py</div>

<h2>0. The big picture</h2>
<p>Neo4j holds <b>three things</b> in one database: (1) the <b>graph</b> (entities and facts), (2) the <b>community summaries</b>, and (3) <b>vectors</b> for entity names and summaries, with a <b>vector index</b> over each. Python does the extraction, Louvain clustering and embedding; Neo4j <b>stores and searches</b>.</p>
<pre>(:Entity {{name, embedding[384]}}) -[:REL {{rel, doc}}]-&gt; (:Entity)
(:Entity) -[:IN_COMMUNITY]-&gt; (:Community {{id, summary, embedding[384]}})</pre>

<h2>1. Indexes and constraints that exist right now</h2>{idx}
<div class=box><b>The two VECTOR indexes are the GraphRAG ones.</b> <code>entity_embedding</code> finds the entity nearest to a phrase in the question; <code>community_embedding</code> finds the summary nearest to the question. The RANGE index <code>entity_name</code> is created automatically by the UNIQUE constraint so <code>MATCH (e:Entity {{name:…}})</code> is fast. The two LOOKUP indexes are Neo4j defaults (find nodes by label / relationships by type).</div>
<p>Index settings explained: <b>dims=384</b> must equal the model's output size (all-MiniLM-L6-v2). <b>cosine</b> compares direction, not length. <b>HNSW</b> is a layered "small-world" graph of neighbours: <code>m=16</code> links per vector, <code>ef_construction=100</code> candidates considered when inserting (higher = better recall, slower build). <b>quantization=true</b> stores compressed vectors for speed and memory, another reason the search is approximate.</p>

<h2>2. What is stored: entities and their vectors</h2>{ent}
<p class=m>Only the first 4 of 384 numbers are shown. Each vector was made by embedding the entity <i>name</i> with all-MiniLM-L6-v2 and is stored as a property with <code>db.create.setNodeVectorProperty</code>.</p>

<h2>3. What is stored: facts (relationships)</h2>{ed}
<p class=m><code>doc</code> is the source document. It is how retrieval gets back to documents, which is what the scoreboard measures.</p>

<h2>4. What is stored: communities</h2>
<p>Louvain runs in Python (networkx), then each community is written as a node with its summary text and the summary's embedding.</p>{cc}

<h2>5. How it is used: three live walkthroughs</h2>
<h3>5a. Entity linking (vector index → seeds)</h3>
<p>Question: <b>“{e(QL)}”</b>. The code cuts it into 1-4 word spans, embeds each, and asks the index for the nearest entities.</p>
<pre>CALL db.index.vector.queryNodes('entity_embedding', 10, $vector) YIELD node, score
RETURN node.name, score ORDER BY score DESC LIMIT 1</pre>
{lk}
<p><b>Spans that pass the 0.75 cosine threshold become seeds:</b> {e(', '.join(f'“{s}” → {r[0]} ({r[1]})' for s,r in lk_hit))}. Final seeds: <b>{e(str(seeds))}</b>.</p>
<div class=warn>Neo4j reports score = (1 + cosine) / 2, so the code converts it back with <code>2*score - 1</code> before comparing with 0.75. It asks for 10 candidates, not 1, because HNSW is approximate and the true nearest can be missed.</div>

<h3>5b. Local search (Cypher paths, 5 hops)</h3>
<pre>MATCH (s:Entity) WHERE s.name IN $seeds
MATCH p = (s)-[:REL*0..5]-(n:Entity)
RETURN n.name, min(length(p)) AS d        -- distance of every reachable entity</pre>
<p>A second query then fetches the <code>:REL</code> edges among those entities, and their <code>doc</code> values are the retrieved documents. Result: {len(edges)} facts from {len({d for *_,d in edges})} documents.</p>{ls}

<h3>5c. Global search (vector index → communities)</h3>
<p>Question: <b>“{e(QG)}”</b>. Same idea, on <code>community_embedding</code>:</p>
<pre>CALL db.index.vector.queryNodes('community_embedding', 10, $vector) YIELD node, score
RETURN node.id, node.summary ORDER BY score DESC LIMIT 2</pre>
{gt}
<p>The top communities' summaries become the context, and the docs behind their internal edges are the retrieved documents.</p>

<h2>6. What Python does vs what Neo4j does</h2>
{tbl(["Step","Where","Why"],[["LLM triple extraction (Groq)","Python","needs an API call"],["Entity resolution","Python","string cleanup"],["Louvain communities","Python (networkx)","Neo4j's GDS plugin is not installed"],["LLM community summaries","Python (Groq, cached)","LLM call"],["Embeddings (MiniLM)","Python (sentence-transformers)","local model"],["Store graph + vectors","Neo4j","persistence"],["Nearest-vector search","Neo4j vector index","HNSW, fast approximate"],["k-hop traversal","Neo4j Cypher","what graph databases are good at"],["LLM scoring / answers","Python (Groq)","LLM call"]])}

<h2>7. Interview cheat-sheet</h2>
<div class=card><b>What is a vector index?</b> A search structure over a vector property that finds the nearest vectors without scanning all of them. Neo4j uses HNSW.</div>
<div class=card><b>Why approximate?</b> HNSW greedily hops across neighbour links and may miss the true nearest neighbour; quantization adds more approximation. Fix: over-fetch k (here 10) and re-rank. This actually happened in this project with k=1.</div>
<div class=card><b>Why cosine?</b> Text embeddings carry meaning in direction. The vectors are also L2-normalized, so cosine equals dot product.</div>
<div class=card><b>Why a graph DB and not just a vector DB?</b> The vector index answers “what looks similar”. Cypher paths answer “what is connected”, which multi-hop questions need. GraphRAG uses vectors only to <i>enter</i> the graph (entity linking) and to rank summaries.</div>
<div class=card><b>Where is the vector stored?</b> As a property on the node, in the database's volume. The index is a separate structure Neo4j maintains from those properties.</div>
<div class=card><b>Why is the dimension 384?</b> The embedding model's output size. The index dimension must match or inserts fail.</div>
<div class=card><b>What does GraphRAG add over RAG?</b> Multi-hop recall (deep chain 100% vs 38%) and paraphrase handling via dense entity linking, at the cost of an expensive index build and lower precision (28% vs 38%).</div>
<div class=card><b>Weaknesses to admit</b> 6 self-written questions on 14 docs; threshold and prompt tuned on the test set; communities drop cross-community edges; Louvain is outside the database.</div>
<p class=m>To explore it yourself, open http://localhost:7474 (user neo4j, password in neo4j.env) and try: <code>SHOW INDEXES</code>, <code>MATCH p=(:Entity)-[:REL]-&gt;(:Entity) RETURN p</code>, <code>MATCH (e:Entity) RETURN e.name, size(e.embedding)</code>.</p>
</body></html>"""
open("docs/neo4j-explained.html","w").write(page)
print("ok",seeds,len(edges))
