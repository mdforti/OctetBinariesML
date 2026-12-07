# 17 November 2026: Cu/Ag d-onsite full-chain comparison

Physical question: does replacing the legacy Cu/Ag p onsite values assigned to
the d shell with the tabulated d onsite energies improve the reported ensembles?
The sole feature change is the supplied recomputed recursion table for eight
Cu/Ag halides, from manuscript commit 0445d58b79 and issue #22 comment 6946786487.
All other compounds are identical. r_pi remains corrected in both arms; targets,
outer/member partitions, SFS, common33 tuning, weighting and SISSO settings are
fixed. The full new main-family chain is separate from the reported models.

Prior evidence: the coauthor's variant-C fair test reported D1 Rec4 RMSE 0.069
and D2 Rec6 0.053 eV/atom. These are source-reported pilot values, not results of
this new all-level campaign. The original corrected-r_pi and eV-SISSO packets
remain controls; this run is needed for the requested full 150-split, nine-level
KRR/SISSO/PFI comparison. No automatic adoption or new manuscript claim is made.

Inspection and checks: both input tables have the same 82 rows/120 columns.
Matching NaNs in unused raw higher-order columns initially caused a naive
inequality to flag extra rows; an equality check treating paired NaNs as equal
confirms that only the specified eight halides change. Every level-0--8 ML input
is finite, targets are identical, and atomic-only input controls are exact.
The source gate's expected predictions are extracted from the reported
corrected-r_pi KRR archives, not the older wrong-r_pi packages. AST checks show
only the data function changes; native worker, KRR worker and array reader are
byte-identical to the audited campaign. Settings and all 150 partitions match.

Limitations and next test: SSH authentication currently blocks staging and
submission on Elysium; user login requested. The actual-allocation gate must
reproduce 40 reference KRR members and pass new Cu/Ag fits plus native 2D/3D
SISSO replay/calibration before the ten 96-CPU jobs are released. Collection
replays predictions and calibration, retains every finite outcome, and computes
all-level PFI with the original 20-permutation rule. Orbital-resolved corrected
coefficients were not supplied; the paired orbital comparison is not rerun.


## Allocation and production update — 2026-11-17T20:23:30.403127+00:00

Elysium access through marauder is restored. The actual-allocation gate
7298948 passed at 2026-11-17T20:18:22.119989+00:00: all 40 reported-reference
KRR members reproduced their features, chosen parameters, predictions, kernel
scores and calibration; all four new corrected member cases passed KRR
roundtrip and native SISSO 2D/3D prediction/calibration checks. The scientific
protocol remains 36b704c12c0e8bb64f0b6c872d71b6066b9de8d4d242fbc088ff80c1da618f73.

The ten production jobs 7298974–7298983 are running, each
with 96 CPUs (960 allocated CPUs; current placement shares five 192-core nodes).
The saved snapshot has 5467 of 54,000 KRR members complete, zero reported
fit failures and no early traceback markers. Five initial checkpoint packages
passed payload-checksum and protocol-identity checks. This is an early-progress
record, not final model validation or an accuracy result. The production SISSO
phase has not started at this snapshot. The background pipeline submits the
separate analysis/PFI job only after all production stages succeed.

Large outputs remain separate under /lustre/kumarrn7/octet_cuag_d_corrected_20261117.
The reported models and manuscript are unchanged. No fixed 70/30 weighting is
used. Gate, submission and live-status receipts are in code/GATE_PASSED.json,
code/SUBMISSION.json and code/LATEST_STATUS.json.


## Completion, collection and comparison — 2026-11-18T10:56:52.255320+00:00

Direct Elysium status confirms all ten production jobs and analysis job
7299251 completed with exit 0:0. The analysis completed at
2026-11-17T20:52:48.213441+00:00. All 54,000 KRR members and 54,000 native SISSO searches
(108,000 dimensional models) finished, with zero failed fits. All 2,700 PFI
outer cases with 20 permutations are complete. The live queue is empty for
these jobs, and the pipeline/monitor/submit processes are absent; their actual
exit was verified. No calculation was launched or restarted during this check.
The run used CPU partitions throughout, with no GPU worker allocation.

All 36 model archives are collected once on canonical storage, with home model
links. All 2823 transferred manifest entries match their source
checksums. All 16,200 train/test metric groups were independently rederived
from archived predictions (maximum difference 4.44e-16).
Descriptor-only inference passes for both reported cases and both SISSO
dimensions, with positive normalized weights and no fitting. The reused
notebook functions generated 72 PDF/PNG plots. Physical D1/D2 results,
data, code and plots are in their own directories; relative analysis aliases
preserve source-manifest paths without duplicate data trees.

Results are mixed. KRR D1 Rec4 test MAE/RMSE change from 0.04085/0.06531 to
0.04251/0.06864 eV/atom, mean R2 from 0.92686 to 0.90780, but its worst
individual error decreases from 1.23094 to 0.82874 eV/atom. KRR D2 Rec6
MAE/RMSE change from 0.03133/0.04532 to 0.03522/0.05252 eV/atom, mean R2
from 0.94821 to 0.92844, and worst individual error from 0.40475 to 0.42494.
Both SISSO dimensions improve mean MAE and RMSE in these two cases, but D1
3D R2 and tails worsen; D2 3D improves all displayed case metrics. This is not
an across-metric or all-level improvement. The complete eight-statistic
comparisons are retained for all nine levels and both partitions.

Negative evidence/control limitation: unchanged-input atomic KRR metrics agree
within 1e-12. Native SISSO atomic controls differ in 4 split/dimension cases
(5 partition rows): D1 3D split33, D2 2D split56, D2 3D splits29/80.
The cause is unassigned. Raw changes are retained in ATOMIC_CONTROL_VARIATION.csv;
no outcome is replaced to force equality. Pair-count equality uses 1e-12 in
metric units, and raw means/SDs plus strict floating-point counts remain. This
is a numerical convention, not a significance threshold.

Conclusion/next decision: all requested calculations and PFI are complete and
the comparison is ready for coauthor assessment. No Cu/Ag trial model, figure
or number is adopted into the reported manuscript or the public-deposit
snapshot. The reported models and Overleaf remain unchanged.
