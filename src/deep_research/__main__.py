from .agent import demo_agent
def main():
    result=demo_agent().research("Should we adopt retrieval augmented generation?")
    print("Plan:")
    for s in result["plan"]: print(f"  [{s['facet']}] {s['sub_question']} (rounds={s['rounds']})")
    print("\nSearch log:")
    for entry in result["log"]: print(" ",entry)
    print("\n"+result["report"])
if __name__=="__main__": main()
