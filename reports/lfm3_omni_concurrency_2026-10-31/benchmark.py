import asyncio,json,time,subprocess,statistics
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parent
URL='http://127.0.0.1:8088'
MODEL='/Users/ivansamuel/.lmstudio/models/LiquidAI/LFM3-Omni-2B-MLX-4bit'
def pressure():return int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))
async def request(client,i,gate):
 await gate.wait();began=time.monotonic();events=[];text='';usage=None;finish=None
 try:
  async with client.stream('POST',URL+'/v1/chat/completions',json={'model':MODEL,'messages':[{'role':'system','content':'Provide the requested content directly. Respond with text.'},{'role':'user','content':f'Explain how a hash table works, including collisions and resizing. Write a detailed technical explanation of at least 600 words. Example identifier: sample_{i}.'}],'temperature':0,'max_tokens':192,'stream':True,'stream_options':{'include_usage':True}}) as response:
   if response.status_code!=200:raise RuntimeError((await response.aread()).decode())
   async for line in response.aiter_lines():
    if not line.startswith('data: '):continue
    payload=line[6:]
    if payload=='[DONE]':continue
    d=json.loads(payload)
    if d.get('usage'):usage=d['usage']
    for choice in d.get('choices',[]):
     delta=choice.get('delta',{}).get('content') or ''
     if delta:text+=delta;events.append({'time':time.monotonic(),'chars':len(delta)})
     if choice.get('finish_reason'):finish=choice['finish_reason']
  return {'id':i,'start':began,'end':time.monotonic(),'events':events,'usage':usage,'finish_reason':finish,'text':text}
 except Exception as e:return {'id':i,'start':began,'end':time.monotonic(),'events':events,'error':repr(e),'text':text}
async def main():
 ROOT.joinpath('power.txt').write_text(subprocess.check_output(['pmset','-g','custom'],text=True)+subprocess.check_output(['pmset','-g','batt'],text=True))
 async with httpx.AsyncClient(timeout=90,limits=httpx.Limits(max_connections=16)) as client:
  gate=asyncio.Event();gate.set();warmup=await request(client,99,gate);ROOT.joinpath('warmup.json').write_text(json.dumps(warmup,indent=2))
  if warmup.get('error'):print(warmup);return
  with ROOT.joinpath('results.jsonl').open('w',buffering=1) as f:
   for n in [1,2,4,8]:
    for repeat in range(2):
     if pressure()==4:print('Stopped before batch: critical memory pressure',flush=True);return
     gate=asyncio.Event();tasks=[asyncio.create_task(request(client,i,gate)) for i in range(n)]
     await asyncio.sleep(.05);gate.set();peak=1
     while not all(t.done() for t in tasks):
      peak=max(peak,pressure())
      if peak==4:
       for t in tasks:t.cancel()
       await asyncio.gather(*tasks,return_exceptions=True);print('Stopped: critical memory pressure',flush=True);return
      await asyncio.sleep(.2)
     results=await asyncio.gather(*tasks);wall=max(r['end'] for r in results)-min(r['start'] for r in results)
     tokens=sum((r.get('usage') or {}).get('completion_tokens',0) for r in results)
     intervals=[(r['events'][0]['time'],r['events'][-1]['time']) for r in results if r['events']]
     overlap=sum(max(0,min(a[1],b[1])-max(a[0],b[0])) for i,a in enumerate(intervals) for b in intervals[i+1:])
     d={'concurrency':n,'repeat':repeat,'wallSeconds':wall,'outputTokens':tokens,'aggregateTokensPerSecond':tokens/wall,'pairwiseOverlapSeconds':overlap,'peakPressure':peak,'results':results}
     f.write(json.dumps(d)+'\n');print(f'n={n} repeat={repeat} aggregate={tokens/wall:.2f} tok/s wall={wall:.2f}s overlap={overlap:.2f}s pressure={peak} errors={[r.get("error") for r in results if r.get("error")]}',flush=True)
     if peak==4 or any(r.get('error') for r in results):return
asyncio.run(main())
