"""Offline notebook integration checks. Does not initialize a model or TPU."""
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
CONFIGS = json.loads((ROOT/'verified_resolved_configs.json').read_text())
RESULTS = []

class FakeHub:
    def __init__(self, mode):
        self.mode = mode
        self.files = {}
        self.uploads = 0
        self.attempts = 0
    def upload_folder(self, folder_path, path_in_repo, **kwargs):
        self.attempts += 1
        if self.mode == 'transient_upload' and self.attempts == 1:
            raise ConnectionError('simulated transient disconnect')
        self.uploads += 1
        for path in Path(folder_path).rglob('*'):
            if path.is_file():
                self.files[path_in_repo+'/'+str(path.relative_to(folder_path))] = path.read_bytes()
        return SimpleNamespace(oid=f'commit{self.uploads}', commit_url=f'https://example.invalid/commit{self.uploads}')
    def model_info(self, *args, **kwargs):
        siblings=[]
        for key,value in self.files.items():
            sha=hashlib.sha256(value).hexdigest()
            if self.mode=='remote_hash_mismatch' and key.endswith('.pt'):
                sha='0'*64
            siblings.append(SimpleNamespace(rfilename=key,size=len(value),lfs={'sha256':sha}))
        return SimpleNamespace(siblings=siblings)
    def upload_file(self, **kwargs):
        return SimpleNamespace(oid='receipt')


def exercise(filename, mode):
    nb=json.loads((ROOT/filename).read_text())
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code': compile(''.join(cell['source']),f'{filename}:cell{i}','exec')
    with tempfile.TemporaryDirectory(prefix='telos_pipeline_check_') as temp:
        base=Path(temp)
        (base/'runtime.json').write_text('{}')
        (base/'dataset_source.json').write_text('{}')
        (base/'tpu_workers_verified.json').write_text('[]')
        scope=dict(BASE=base,Path=Path,sys=sys,json=json,subprocess=subprocess,shutil=shutil,
                   os=os,hashlib=hashlib,time=time)
        source=''.join(nb['cells'][2]['source'])
        # Use only run definitions/functions, not the real HF authentication or subprocess checks.
        definitions=source.split('# This invokes the real wheel')[0]
        exec(definitions,scope)
        helper=source[source.index('def retry_transfer(operation):'):source.index('from huggingface_hub import HfApi')]
        exec(helper,scope)
        scope['sha256_file']=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        configs={item['run']['run_id']:item['config'] for item in CONFIGS if item['notebook']==filename}
        for run in scope['RUNS']:
            (base/f"{run['run_id']}.resolved_config.json").write_text(json.dumps(configs[run['run_id']]))
        api=FakeHub(mode); scope['api']=api
        calls=[]
        def fake_popen(cmd,**kwargs):
            calls.append(cmd)
            ckpt=Path(cmd[cmd.index('--checkpoint-dir')+1])
            cfg=configs[ckpt.name]
            (ckpt/'config.json').write_text(json.dumps(cfg))
            (ckpt/'checkpoint_final.pt').write_bytes(b'checkpoint fixture bytes')
            ranks=range(7) if mode=='missing_rank' else range(8)
            lines=[f'  [Hardware] Detected PyTorch-XLA TPU Topology (8 Cores, Rank {r}).\n' for r in ranks]
            lines.append('  AR PyTorch Training Complete! Total time: 1 minutes.\n')
            return SimpleNamespace(stdout=iter(lines),wait=lambda:1 if mode=='training_failure' else 0)
        error=None
        with patch.object(subprocess,'Popen',fake_popen), patch.object(time,'sleep',lambda _:None),contextlib.redirect_stdout(io.StringIO()):
            try:exec(compile(''.join(nb['cells'][4]['source']),filename,'exec'),scope)
            except RuntimeError as exc:error=str(exc)
        expected_failure=mode in {'missing_rank','training_failure','remote_hash_mismatch'}
        assert bool(error)==expected_failure,(filename,mode,error)
        if expected_failure:
            assert len(calls)==1,'Second model must not start after failure'
            assert (scope['checkpoint_dir'](scope['RUNS'][0])/'checkpoint_final.pt').is_file(),'Failure must preserve checkpoint'
        else:
            assert len(calls)==len(scope['RUNS'])
            for run in scope['RUNS']:
                assert not scope['checkpoint_dir'](run).exists(),'Successful verified upload must reclaim directory'
                assert (base/f"{run['run_id']}.train.log").exists(),'Logs must survive cleanup'
                receipt=json.loads((base/f"{run['run_id']}.upload_verified.json").read_text())
                assert receipt['status']=='completed_and_verified'
                assert 'train.log' in receipt['files']
                assert 'artifact_manifest.json' in receipt['files']
            assert api.uploads==len(scope['RUNS'])
            if mode=='transient_upload':assert api.attempts==api.uploads+1
        RESULTS.append({'notebook':filename,'scenario':mode,'passed':True,'expected_error':error})

for name in ['ar_50m_then_100m.ipynb','corosred_50m.ipynb']:
    for mode in ['success','transient_upload','training_failure','missing_rank','remote_hash_mismatch']:
        exercise(name,mode)
(ROOT/'offline_pipeline_checks.json').write_text(json.dumps(RESULTS,indent=2)+'\n')
print(f'{len(RESULTS)} notebook integration scenarios passed; no model or TPU was initialized.')
