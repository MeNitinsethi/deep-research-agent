import sys,os,unittest
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from deep_research.agent import DeepResearchAgent, Corpus, plan, expand_terms, demo_agent, CORPUS
class T(unittest.TestCase):
    def test_plan_facets(self):
        facets=[s["facet"] for s in plan("Should we adopt RAG?")]
        self.assertEqual(facets,["overview","benefits","risks","cost","alternatives"])
    def test_corpus_search(self):
        hits=Corpus(CORPUS).search("retrieval cited sources hallucination")
        self.assertTrue(hits); self.assertIn(hits[0]["doc"],["rag-overview","rag-benefits"])
    def test_expand_terms(self): self.assertIn("budget",expand_terms("cost of adoption"))
    def test_report_has_citations(self):
        r=demo_agent().research("Should we adopt retrieval augmented generation?")
        self.assertIn("[rag-",r["report"]); self.assertIn("Sources cited:",r["report"])
    def test_report_sections(self):
        r=demo_agent().research("Should we adopt retrieval augmented generation?")
        for h in ["## Overview","## Benefits","## Risks","## Cost","## Alternatives"]:
            self.assertIn(h,r["report"])
    def test_refinement_triggers_on_thin_evidence(self):
        agent=DeepResearchAgent(Corpus(CORPUS),min_score=0.99)  # impossible bar -> refine
        r=agent.research("Should we adopt retrieval augmented generation?")
        self.assertTrue(any(s["rounds"]==2 for s in r["plan"]))
    def test_log_recorded(self):
        r=demo_agent().research("Should we adopt retrieval augmented generation?")
        self.assertGreaterEqual(len(r["log"]),5)
    def test_empty_corpus_query(self):
        self.assertEqual(Corpus(CORPUS).search("zzzqqq unknownterm"),[])
if __name__=="__main__": unittest.main()
