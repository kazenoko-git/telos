import os,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
records=json.loads((OUT/'download_manifest.json').read_text())
for r in records:
 for mode,suite,extra in [('functional','humaneval',[]),('functional','private_unseen',[]),('probes','private_unseen',['--probe-type','both','--num-probes','1000']),('anticheat','private_unseen',['--num-probes','1000'])]:
  name=f"{r['label']}_{suite}_{mode}"; output=OUT/f'{name}.json'
  if output.exists():
   print('SKIP completed',name,flush=True)
   continue
  cmd=[sys.executable,'-m','telos.cli','eval','--checkpoint',r['checkpoint'],'--backend','telos_native','--device','cpu','--type','code','--mode',mode,'--suite',suite,'--output',str(output),*extra]
  print('START',name,flush=True)
  with (OUT/f'{name}.log').open('w') as log:
   result=subprocess.run(cmd,cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
  print('FINISH',name,result.returncode,flush=True)
  if result.returncode:print((OUT/f'{name}.log').read_text()[-3000:],flush=True)
print('ALL EVALUATIONS FINISHED',flush=True)
