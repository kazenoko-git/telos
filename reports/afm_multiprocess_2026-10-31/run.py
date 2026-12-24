import subprocess,json,time,selectors,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
(root/'power.txt').write_text(subprocess.check_output(['pmset','-g','custom'],text=True)+subprocess.check_output(['pmset','-g','batt'],text=True))
def pressure():return int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))
def run(n,repeat):
 processes=[];records=[[] for _ in range(n)];sel=selectors.DefaultSelector();peak=pressure()
 try:
  for i in range(n):
   p=subprocess.Popen(['/tmp/telos_afm_process_worker',str(i)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
   processes.append(p);records[i].append(json.loads(p.stdout.readline()))
  for i,p in enumerate(processes):sel.register(p.stdout,selectors.EVENT_READ,i)
  for p in processes:p.stdin.write('go\n');p.stdin.flush()
  start=time.monotonic();last=0
  while sel.get_map():
   if time.monotonic()-start>75:raise TimeoutError('75 second batch timeout')
   if time.monotonic()-last>1:
    level=pressure();peak=max(peak,level);last=time.monotonic()
    if level==4:raise RuntimeError('critical memory pressure')
   for key,_ in sel.select(.2):
    line=key.fileobj.readline()
    if not line:sel.unregister(key.fileobj);continue
    records[key.data].append(json.loads(line))
  for p in processes:p.wait(timeout=3)
  result={'processes':n,'repeat':repeat,'peakPressure':peak,'records':records}
  ends=[next((e for e in r if e['event']=='end'),None) for r in records]
  starts=[e['time'] for r in records for e in r if e['event']=='start']
  if all(ends):
   result['wallSeconds']=max(e['time'] for e in ends)-min(starts)
   result['aggregateTokensPerSecond']=sum(e['tokens'] for e in ends)/result['wallSeconds']
   result['intervals']=[{'id':i,'start':min(e['time'] for e in r if e['event']=='chunk')-min(starts),'end':ends[i]['time']-min(starts)} for i,r in enumerate(records)]
  return result
 finally:
  sel.close()
  for p in processes:
   if p.poll() is None:p.kill()
   p.wait()
   for stream in (p.stdin,p.stdout,p.stderr):stream.close()
with (root/'results.jsonl').open('w',buffering=1) as output:
 for n,repeat in [(1,0),(1,1),(2,0),(2,1),(4,0),(4,1),(8,0)]:
  if pressure()!=1:print('Stopped: warning memory pressure before batch',flush=True);break
  try:d=run(n,repeat)
  except Exception as e:print('Stopped:',repr(e),flush=True);break
  output.write(json.dumps(d)+'\n')
  print('n=',n,'repeat=',repeat,'aggregate=',round(d.get('aggregateTokensPerSecond',0),2),'wall=',round(d.get('wallSeconds',0),2),'pressure=',d['peakPressure'],'intervals=',d.get('intervals'),'errors=',[e for r in d['records'] for e in r if e['event']=='error'],flush=True)
  if d['peakPressure']!=1 or 'aggregateTokensPerSecond' not in d:break
