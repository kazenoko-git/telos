import os,json,hashlib,subprocess,sys
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
api=HfApi(); info=api.model_info('Kazenowoko/telos',files_metadata=True); rev=info.sha
prefixes=sorted({str(Path(f.rfilename).parent) for f in info.siblings if 'v120_20261021' in f.rfilename and f.rfilename.endswith('/checkpoint_final.pt')})
records=[]
for prefix in prefixes:
 label=('corosred_' if '/corosred/' in prefix else 'ar_')+('100m' if '/100m_' in prefix else '50m')
 dest=OUT/'downloads'; selected=[f for f in info.siblings if str(Path(f.rfilename).parent)==prefix and (not f.rfilename.endswith('.pt') or f.rfilename.endswith('checkpoint_final.pt'))]
 for f in selected:
  p=Path(hf_hub_download('Kazenowoko/telos',f.rfilename,revision=rev,local_dir=dest))
  assert p.stat().st_size==f.size
  sha=hashlib.sha256(p.read_bytes()).hexdigest(); lfs=f.lfs
  expected=getattr(lfs,'sha256',None)
  if expected:assert sha==expected
  print('Verified',label,p.name,flush=True)
 records.append({'label':label,'checkpoint':str(dest/prefix/'checkpoint_final.pt'),'revision':rev})
(OUT/'download_manifest.json').write_text(json.dumps(records,indent=2))
for r in records:
 for mode,suite,extra in [('functional','humaneval',[]),('functional','private_unseen',[]),('probes','private_unseen',['--probe-type','both','--num-probes','1000']),('anticheat','private_unseen',['--num-probes','1000'])]:
  name=f"{r['label']}_{suite}_{mode}"; output=OUT/f'{name}.json'
  cmd=[sys.executable,'-m','telos.cli','eval','--checkpoint',r['checkpoint'],'--backend','telos_native','--device','cpu','--type','code','--mode',mode,'--suite',suite,'--output',str(output),*extra]
  print('START',name,flush=True)
  with (OUT/f'{name}.log').open('w') as log:
   result=subprocess.run(cmd,cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT)
  print('FINISH',name,result.returncode,flush=True)
  if result.returncode:print((OUT/f'{name}.log').read_text()[-3000:],flush=True)
print('ALL EVALUATIONS FINISHED',flush=True)
