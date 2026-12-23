from pathlib import Path
import json,subprocess,concurrent.futures,time
root=Path(__file__).resolve().parent
jobs=json.loads((root/'jobs.json').read_text())
def run(job):
 name,tool,model,lens=job
 prompt=(root/(name+'.prompt.txt')).read_text()
 cmd=(["agy","--model",model,"--mode","plan","--output-format","json","--print-timeout","600s","-p",prompt] if tool=="agy" else ["opencode","run","--model",model,"--agent","plan","--format","json","--title",name,prompt])
 work=root/name;work.mkdir(exist_ok=True)
 start=time.time()
 try:
  r=subprocess.run(cmd,cwd=work,capture_output=True,text=True,timeout=720,start_new_session=True)
  (root/(name+'.stdout')).write_text(r.stdout)
  (root/(name+'.stderr')).write_text(r.stderr)
  status={"name":name,"model":model,"exit_code":r.returncode,"elapsed":round(time.time()-start),"stdout_bytes":len(r.stdout),"stderr_bytes":len(r.stderr)}
 except subprocess.TimeoutExpired as e:
  (root/(name+'.stdout')).write_bytes(e.stdout or b'')
  (root/(name+'.stderr')).write_bytes(e.stderr or b'')
  status={"name":name,"model":model,"timeout":True,"elapsed":round(time.time()-start)}
 (root/(name+'.status.json')).write_text(json.dumps(status,indent=2))
 print(json.dumps(status),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
 list(ex.map(run,jobs))
