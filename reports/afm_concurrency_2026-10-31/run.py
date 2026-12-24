import subprocess,json,time,statistics,platform
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'results.jsonl').open('w',buffering=1) as f:
 for n in [1,2,4,8,16,32]:
  for repeat in range(2):
   pressure=int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))
   if pressure!=1: print('STOP pressure',pressure,flush=True);raise SystemExit()
   try:r=subprocess.run(['/tmp/telos_concurrency_benchmark',str(n)],capture_output=True,text=True,timeout=60)
   except subprocess.TimeoutExpired: print('STOP batch timeout',n,flush=True);raise SystemExit()
   if r.returncode: print('STOP',r.returncode,r.stderr,flush=True);raise SystemExit()
   d=json.loads(r.stdout);d['repeat']=repeat;d['pressure_before']=pressure
   d['pressure_after']=int(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']))
   f.write(json.dumps(d)+'\n')
   good=[x for x in d['results'] if not x.get('error')]
   print(f'n={n} repeat={repeat} success={len(good)}/{n} aggregate={d["aggregateTokensPerSecond"]:.1f} tok/s wall={d["wallSeconds"]:.2f}s median_ttft={statistics.median(x["ttft"] for x in good):.2f}s lowPower={d["lowPower"]} thermal={d["thermal"]}',flush=True)
   if len(good)!=n or d['pressure_after']!=1 or d['thermal']>=2:
    print('STOP errors, pressure or thermal threshold',flush=True);raise SystemExit()
