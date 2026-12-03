# code/ — MATLAB source for reproducing the incoherent-frame experiments

Self-contained MATLAB implementation of the three methods compared in the paper:
**IDB**, **GNC-IDBMS** (with and without momentum) and **TAAP**.
Requires base MATLAB only — no toolboxes.

## Quick start

Open `run_experiment.m`, edit the configuration block, and run it:

```matlab
frames  = [ 90 100        % one [m n] pair per row
            64 256
            23 500 ];
methods = {'idb', 'idbms', 'idbms_mom', 'taap'};
seed    = 0;
```

It designs a frame with each method for each size and prints the mutual
coherence, the lower bound and the run time. That single file is the only one
you need to edit to change the frame sizes or the methods.

To call a single design directly:

```matlab
addpath('code');
[F, mu] = design_frame('idbms', 90, 100, 'seed', 0);
```

## Methods

| name | description |
|---|---|
| `idb` | Distance-barrier baseline: weighted quadratic + hinge barrier, block-coordinate descent under a bisection on the target coherence; `lambda` follows the published `n/m` rule. |
| `idbms` | **GNC-IDBMS**: the hinge is replaced by an annealed multi-similarity (log-sum-exp) barrier, `c = beta*mu` run from 2 to 500, `lambda = 12`. Best for `n/m <~ 3`. |
| `idbms_mom` | GNC-IDBMS plus per-atom heavy-ball momentum `0.6` with adaptive restart. Best for `n/m >~ 4`. |
| `taap` | Targeted Accelerated Alternating Projections, with the authors' settings. |

Aliases `gnc` and `gnc_mom` map to `idbms` and `idbms_mom`.

## Files

```
run_experiment.m     single driver: set frame sizes + methods, then run
run_ablation.m       ablation of annealing and momentum (six variants)
design_frame.m       method dispatcher; the tuned recipes live here
idb_frame.m          block-coordinate solver (barrier, GNC annealing, momentum)
bisection_frame.m    bisection on the target coherence
frame_grad_idb.m     IDB gradient: weighted quadratic + hinge barrier
frame_grad_idbms.m   GNC-IDBMS gradient: quadratic + multi-similarity barrier
stable_softmax.m     numerically stable softmax used by the barrier
taap.m               TAAP (port of the authors' reference implementation)
taap_bound.m         composite coherence lower bound used by TAAP
getBound.m           Welch-type lower bound (Tahir et al., see file header)
normcols.m           unit-norm columns (replaces the toolbox function normc)
gen_rand_untf.m      random unit-norm tight frame (Dumitrescu, see file header)
```

## Protocol

The published tables use one run per cell at seed 0, with a common budget for
every method: `K = 2000` sweeps, 5 step halvings, `gamma0 = 0.1`, `rho = 0.999`,
tolerance `1e-4`, and 15 bisection steps. These are the defaults of
`design_frame`, so the numbers in the paper are reproduced by

```matlab
[~, mu] = design_frame(method, m, n, 'seed', 0);
```

Note that results can move by a few units in the fifth decimal between machines
or thread counts: the solver is chaotic, so the different summation order of a
different BLAS reduction is amplified by the bisection. The ordering of the
methods is unaffected.

## Ablation

`run_ablation.m` separates the two ingredients of GNC-IDBMS: the annealing of
the barrier temperature and the per-atom momentum. For each frame size it runs
six variants: IDB, with and without momentum; the multi-similarity barrier at
the fixed temperature `c = 500`, i.e. GNC-IDBMS without annealing, with and
without momentum; and GNC-IDBMS, with and without momentum. Momentum is always
`0.6` with the adaptive restart, and every run follows the protocol above.

The default configuration is a quick check at 50 x 60; the sizes of the
ablation reported in the paper are listed, commented, in the configuration
block. Each run is appended to `ablation.csv` as soon as it finishes.

## Initialisation

Every method starts from a random frame with normalised Gaussian columns. A
random unit-norm tight frame can be used instead, for any method, with

```matlab
[~, mu] = design_frame('idbms', 90, 100, 'seed', 0, 'init', 'untf');
```

which draws the initial frame with `gen_rand_untf`. Tightness is the natural
starting point for methods derived under that assumption, so the option is
provided for comparison against them, but it buys nothing here. Over
50 x 60, 90 x 100 and 64 x 128, with a fresh frame at every bisection step, the
two initialisations differ by 1e-5 to 4e-4 for IDB and GNC-IDBMS, in both
directions and with neither one ahead: four of the six differences are at the
1e-5 level, i.e. within the spread the fifth decimal already shows between
machines. The barrier reshapes the Gram matrix over the first sweeps and does
not remember where it started.

## Citing

If you use this code, or build on it, please cite our work:

> D. C. Ilie-Ablachim and B. Dumitrescu, "Incoherent frame design via graduated
> non-convexity of a multi-similarity barrier", National University of Science
> and Technology Politehnica Bucharest, Department of Automatic Control and
> Computers, 313 Spl. Independenței, 060042 Bucharest, Romania.

```bibtex
@article{IlieAblachim_gncidbms,
  author  = {Ilie-Ablachim, Denis C. and Dumitrescu, Bogdan},
  title   = {Incoherent frame design via graduated non-convexity of a
             multi-similarity barrier},
  journal = {},
  year    = {},
  note    = {}
}
```

The method built on here was introduced in

> D. C. Ilie-Ablachim and B. Dumitrescu, "Incoherent frames design and dictionary
> learning using a distance barrier", *Signal Processing*, 2023.

## TAAP

The TAAP baseline is not ours. It is adapted from the authors' reference
implementation, released at

> https://github.com/bastmas6/taap

by Bastien Massion and Estelle Massart (UCLouvain), "Grassmannian Frame
Computation via Accelerated Alternating Projections", SampTA 2025,
https://openreview.net/pdf?id=vng6moOJ9L. `taap.m` and `taap_bound.m` are a
MATLAB port of their Python code, cross-validated against it to about 1e-13 on
a shared initial frame. Please cite their work, and follow the terms of their
repository, if you use these two files.
