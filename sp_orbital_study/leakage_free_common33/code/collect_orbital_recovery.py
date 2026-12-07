"""Collect the missing D1 members; retain the independently completed D2 audit.

No KRR is fitted on ICAMS. Cluster checkpoints and the frozen scientific
protocol are checked by the existing collector before entering canonical HDF5.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import elysium_orbital_control as control

run = control.run
HERE = Path(__file__).resolve().parent


def collect():
    plan = control.get_plan()
    protocol = run.protocol()
    imported = {}
    cache = {}
    task_file = control.ROOT / 'CV_AUDIT_PARALLEL_TASKS_D1.json'
    scope = None
    if task_file.exists():
        tasks = run.read(task_file)
        assert tasks['scientific_protocol_sha256'] == protocol['protocol_sha256']
        scope = {f"D1_{x['variant']}_r{x['level']:02d}_s{x['split']:03d}.json.gz"
                 for x in tasks['records']}
    with (control.ROOT / 'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        control.controller_status('opening_D1_recovery_packages', scoped_ensemble_packages=len(scope) if scope else None)
        with ExitStack() as resources:
            handles = control.open_packages(resources, protocol, 'D1')
            while True:
                states = control.requeue_interrupted(plan, control.job_states(plan))
                incoming = control.pull()
                added = 0
                for path in incoming.glob('D1_*.json.gz'):
                    if scope is not None and path.name not in scope:
                        continue
                    info = path.stat()
                    stamp = (info.st_size, info.st_mtime_ns)
                    if imported.get(path.name) == stamp:
                        continue
                    added += control.ingest(path, handles, protocol, cache)
                    imported[path.name] = stamp
                counts, ensembles = control.update_progress(handles, plan, states)
                control.controller_status('collecting_D1_recovery', completed_members=counts,
                                          newly_imported=added, jobs=states)
                if counts['D1'] == 48000 and all(n == 150 for n in ensembles['D1'].values()):
                    break
                active = {'PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING'}
                if len(states) == 10 and not any(s['state'] in active for s in states.values()):
                    raise RuntimeError('Recovery job ended before all missing D1 members completed')
                time.sleep(60)
        state = run.read(run.OUT / 'D1' / 'STATUS.json')
        state.update(UTC=run.now(), state='complete', all_packages_closed=True,
                     active_cluster_cpus_total=0)
        run.write(run.OUT / 'D1' / 'STATUS.json', state)
        control.controller_status('auditing_D1_recovery', completed_members=counts)
        subprocess.run([sys.executable, str(HERE / 'analyze_orbitals.py'),
                        'analyze', '--dataset', 'D1'], check=True)
        audits = {}
        for dataset in ('D1', 'D2'):
            audit = run.read(HERE.parent / dataset / 'results' / 'FINAL_AUDIT.json')
            assert audit['protocol_sha256'] == protocol['protocol_sha256']
            assert audit['completed_new_members'] == 48000
            assert audit['analysis_source_sha256'] == run.core.sha256(HERE / 'analyze_orbitals.py')
            audits[dataset] = audit['UTC']
        control.controller_status('complete', completed_members={'D1': 48000, 'D2': 48000},
                                  completed_audits=audits, D2_audit_reused=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'run'])
    args = parser.parse_args()
    if args.action == 'start':
        control.get_plan()
        with (control.ROOT / 'controller.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (control.ROOT / 'controller.log').open('ab', buffering=0) as stream:
            process = subprocess.Popen([sys.executable, str(Path(__file__)), 'run'],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        run.write(control.ROOT / 'CONTROLLER_LAUNCH.json',
                  dict(pid=process.pid, UTC=run.now(), host=os.uname().nodename,
                       scope='D1 recovery; completed D2 audit retained'))
        print('D1 recovery collector started', process.pid, flush=True)
        return
    retries = 0
    while True:
        try:
            collect()
            return
        except control.RemoteTransportError as error:
            retries += 1
            control.controller_status('waiting_for_cluster_connection',
                                      connection_retries=retries, error=str(error),
                                      scope='D1 recovery')
            time.sleep(60)
        except Exception:
            control.controller_status('error', error=run.traceback.format_exc(),
                                      scope='D1 recovery')
            raise


if __name__ == '__main__':
    main()
