"""Deep research agent: plan -> search local corpus -> refine -> cited synthesis."""
import math, re
from collections import Counter
import numpy as np
STOP=set("the a an and or of to in is are for on with as by at from should we what how".split())
def tokenise(t): return [x for x in re.findall(r"[a-z0-9]+",t.lower()) if x not in STOP]
SYNONYMS={"cost":["price","budget","expense"],"risk":["security","failure","compliance"],
          "benefit":["advantage","gain","improve"],"adopt":["implement","deploy","use"],
          "alternative":["option","versus","compare"],"ai":["model","machine","learning"]}
FACETS=[("overview","what is {topic} and how does it work"),
        ("benefits","benefits advantages of {topic}"),
        ("risks","risks security compliance concerns of {topic}"),
        ("cost","cost price budget of {topic}"),
        ("alternatives","alternatives options compared with {topic}")]

def plan(question):
    """Decompose a question into facet sub-questions around its topic terms."""
    topic=" ".join(tokenise(question)[:6]) or question
    return [{"facet":f,"sub_question":tpl.format(topic=topic)} for f,tpl in FACETS]

class Corpus:
    def __init__(self,docs):  # docs: {id: text}
        self.docs=docs; self.ids=list(docs)
        self.tf=[Counter(tokenise(docs[i])) for i in self.ids]
        df=Counter()
        for t in self.tf: df.update(t.keys())
        n=len(self.ids)
        self.idf={t:math.log(1+n/(1+c)) for t,c in df.items()}
        self.vocab=sorted(self.idf); self.vpos={t:i for i,t in enumerate(self.vocab)}
        mat=np.zeros((n,len(self.vocab)))
        for r,t in enumerate(self.tf):
            for term,c in t.items(): mat[r,self.vpos[term]]=c*self.idf[term]
        norms=np.linalg.norm(mat,axis=1,keepdims=True); norms[norms==0]=1
        self.matrix=mat/norms
    def search(self,query,k=2):
        q=np.zeros(len(self.vocab))
        for term in tokenise(query):
            if term in self.vpos: q[self.vpos[term]]+=self.idf[term]
        norm=np.linalg.norm(q)
        if not norm: return []
        scores=self.matrix@(q/norm)
        order=np.argsort(-scores)[:k]
        return [{"doc":self.ids[i],"score":round(float(scores[i]),4),
                 "text":self.docs[self.ids[i]]} for i in order if scores[i]>0]

def expand_terms(query):
    extra=[]
    for t in tokenise(query): extra+=SYNONYMS.get(t,[])
    return query+" "+" ".join(sorted(set(extra)))

class DeepResearchAgent:
    def __init__(self,corpus,min_score=0.08,max_rounds=2):
        self.corpus=corpus; self.min_score=min_score; self.max_rounds=max_rounds
    def research(self,question):
        steps=plan(question); log=[]
        for step in steps:
            query=step["sub_question"]; evidence=[]
            boost={"overview":"grounds documents factual","benefits":"benefits advantages fresher cited",
                   "risks":"risks security leaking injection","cost":"cost budget price tokens",
                   "alternatives":"alternatives fine tuning compared"}[step["facet"]]
            for rnd in range(1,self.max_rounds+1):
                evidence=self.corpus.search(query+" "+boost+" "+boost,k=2)
                best=evidence[0]["score"] if evidence else 0.0
                log.append({"facet":step["facet"],"round":rnd,"query":query,"best_score":best})
                if best>=self.min_score: break
                query=expand_terms(query)      # iterative refinement on thin evidence
            step["evidence"]=evidence; step["rounds"]=rnd
        return {"question":question,"plan":steps,"log":log,"report":self._synthesise(question,steps)}
    @staticmethod
    def _synthesise(question,steps):
        lines=[f"# Research report: {question}",""]
        cited=0
        for s in steps:
            lines.append(f"## {s['facet'].title()} (searched: {s['sub_question']})")
            if s["evidence"]:
                for e in s["evidence"]:
                    lines.append(f"- {e['text']} [{e['doc']}]"); cited+=1
            else:
                lines.append("- No evidence found in the local corpus for this facet.")
            lines.append("")
        lines.append(f"Sources cited: {cited}. Facets covered: "
                     f"{sum(1 for s in steps if s['evidence'])}/{len(steps)}.")
        return "\n".join(lines)

CORPUS={
 "rag-overview":"Retrieval augmented generation grounds a language model in retrieved documents, improving factual answers over internal knowledge.",
 "rag-benefits":"Benefits of retrieval include fresher answers without retraining, cited sources, and lower hallucination on company documents.",
 "rag-risks":"Risks include retrieving irrelevant or stale chunks, leaking restricted documents, and prompt injection through poisoned sources; access control and evaluation mitigate these.",
 "rag-cost":"Cost drivers are embedding and indexing pipelines, vector storage, and per query model tokens; a small corpus can run cheaply on one server within a modest budget.",
 "rag-alternatives":"Alternatives include fine tuning a model, long context prompting, and keyword search; retrieval usually wins on freshness and citations compared with fine tuning.",
 "agents-overview":"AI agents plan multi step tasks, call tools, and check results before answering, which helps complex research workflows.",
}
def demo_agent(): return DeepResearchAgent(Corpus(CORPUS))
