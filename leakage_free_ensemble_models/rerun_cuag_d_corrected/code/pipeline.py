"""Submit the real-allocation gate, then verified production and dependent analysis."""
import json,os,subprocess,sys
from pathlib import Path
import rpi_common as c
run=c.run

def main():
 p=c.protocol();out=Path(p['output']);out.mkdir(parents=True,exist_ok=True)
 for folder in ['logs','gate','progress','locks','members','sisso_members']: (out/folder).mkdir(exist_ok=True)
 manifest=out/'PIPELINE_SUBMISSION.json'
 if manifest.exists():
  entry=run.read(manifest);assert entry['protocol_sha256']==p['protocol_sha256'];gate=entry['gate_job_id']
 else:
  response=subprocess.run(['sbatch','--parsable',str(c.HERE/'gate.sbatch')],capture_output=True,text=True,check=True)
  gate=response.stdout.strip().split(';')[0];assert gate.isdigit()
  entry=dict(protocol_sha256=p['protocol_sha256'],gate_job_id=gate,UTC=run.now());run.write(manifest,entry)
 print('ACTUAL_ALLOCATION_GATE_SUBMITTED',gate,flush=True)
 subprocess.run([sys.executable,'-u',str(c.HERE/'submit_production.py'),'--gate-job',gate,'--wait'],check=True)
 subprocess.run([sys.executable,'-u',str(c.HERE/'monitor_production.py')],check=True)
 state=run.read(out/'MONITOR_STATUS.json');assert state['state']=='complete',state
 if 'analysis_job_id' not in entry:
  response=subprocess.run(['sbatch','--parsable',str(c.HERE/'analysis.sbatch')],capture_output=True,text=True,check=True)
  entry['analysis_job_id']=response.stdout.strip().split(';')[0];assert entry['analysis_job_id'].isdigit();run.write(manifest,entry)
 print('VERIFIED_FITS_COMPLETE_ANALYSIS_SUBMITTED',entry['analysis_job_id'],flush=True)

if __name__=='__main__':main()
