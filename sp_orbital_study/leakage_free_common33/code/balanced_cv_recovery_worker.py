"""Use an explicit balanced execution assignment for the frozen missing fits.

The old failed shard has hash%10==2, so remapping it with a divisible world
size concentrates it again. Here ownership is a precomputed, disjoint mapping
based only on candidate feature counts and remaining member counts. Scientific
fitting uses the already gated memory-order-correct audit launcher.
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_audit_fixed_worker import run, worker


def main():
    task_path = Path(sys.argv[sys.argv.index('--tasks') + 1])
    tasks = run.read(task_path)
    assert tasks['source_execution_launcher_sha256'] == run.core.sha256(Path(__file__))
    assert tasks['recovery_world_size'] == 20
    owners = {}
    for record in tasks['records']:
        key = (record['dataset'], record['variant'], record['level'], record['split'])
        assert key not in owners
        owner = int(record['recovery_owner_rank'])
        assert 0 <= owner < tasks['recovery_world_size']
        owners[key] = owner
    assert len(owners) == len(tasks['records'])

    def explicit_owner(identity, world):
        assert world == tasks['recovery_world_size']
        key = (identity['dataset'], identity['variant'], identity['level'], identity['split'])
        return owners[key]

    worker.owner = explicit_owner
    worker.main()


if __name__ == '__main__':
    main()
