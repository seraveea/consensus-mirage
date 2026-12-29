from protocol import *
def prompts(e,items):
    messages=[request(x,'S') for x in items]
    native=[e.tok.apply_chat_template([dict(role='user',content=m)],tokenize=False,add_generation_prompt=True,
              **({'enable_thinking':False} if e.alias in ['q8','q14'] else {})) for m in messages]
    return native,[m+'\nAnswer:' for m in messages]
def cohort(model,split):
    n=200 if model in ['q14','ol'] else 600
    return [x for task in ['pop','triv'] for x in dataset(split,task)[:n]]
def completed(dst,payload):
    temp=dst.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False))
    temp.replace(dst)
