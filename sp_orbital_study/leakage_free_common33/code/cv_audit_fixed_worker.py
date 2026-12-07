"""Resume the frozen orbital calculation with a memory-order-correct CV audit.

The only executable change to fit_member is materializing its post-fit audit
matrix in C order, matching scikit-learn's candidate-by-fold score array.
Selection, GridSearchCV, final fitting, predictions and calibration run before
this matrix is constructed and are unchanged. Original frozen files stay exact.
This module is loaded in both the parent and each spawned Python worker.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_orbital as run

FROZEN_RUN_SHA256 = '5bc9aa7b8c7ddbc7a75b7bbf45d8b435f37274a27dd3838c2ab7db4dbde2819e'
assert hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest() == FROZEN_RUN_SHA256

original_source = inspect.getsource(run.fit_member)
old = "cv = np.array([-search.cv_results_[f'split{i}_test_score'] for i in range(10)]).T"
new = old + ".copy(order='C')"
assert original_source.count(old) == 1
repaired_source = original_source.replace(old, new, 1)
assert repaired_source.replace(new, old, 1) == original_source

# Check structurally that just this one assignment changes. Every fit, chosen
# parameter, calibration calculation and returned expression stays identical.
before = ast.parse(original_source)
after = ast.parse(repaired_source)
before_body = before.body[0].body
after_body = after.body[0].body
changed = [i for i, (a, b) in enumerate(zip(before_body, after_body))
           if ast.dump(a) != ast.dump(b)]
assert len(before_body) == len(after_body) and len(changed) == 1
assignment = before_body[changed[0]]
assert isinstance(assignment, ast.Assign)
assert len(assignment.targets) == 1 and assignment.targets[0].id == 'cv'

exec(compile(repaired_source, str(Path(__file__).resolve()) + ':cv-audit-only', 'exec'), run.__dict__)

import elysium_orbital_worker as worker

if __name__ == '__main__':
    worker.main()
