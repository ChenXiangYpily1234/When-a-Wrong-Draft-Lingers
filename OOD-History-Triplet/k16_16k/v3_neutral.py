BASE='Qwen3-4B-Base'
STOPS=['\n\nProblem:', '\n\nQuestion:', '\n\n---']
def render(m,tok,x,v):
 assert v in ('clean','wrong','unrelated')
 s='Problem:\n'+x['problem']
 if v!='clean':s+='\n\nDiscarded scratchwork (unverified):\n'+x[v]
 s+='\n\nWorking state:\n'+x['state']
 s+='\n\nContinue the derivation from the last step of the working state. Show the remaining steps concisely. Put your final answer in \\boxed{}.'
 if m==BASE:return s+'\n\n'
 return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True)
