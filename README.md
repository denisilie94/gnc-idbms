# MATLAB source for reproducing the incoherent-frame experiments

Self-contained MATLAB implementation of the compared methods: **IDB**,
**GNC-IDBMS** (with and without momentum), **TAAP**, and **IMSQ** (with and
without momentum). Requires base MATLAB only — no toolboxes.

## Quick start

Open `run_experiment.m`, edit the configuration block, and run it:

```matlab
frames  = [ 90 100        % one [m n] pair per row
            64 256
            23 500 ];
methods = {'idb', 'idbms', 'idbms_mom', 'taap', 'imsq', 'imsq_mom'};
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
| `imsq` | **IMSQ**: both terms collapsed into one weighted quadratic, `w_i = e^{beta(|v_i| - mu)}`, with the Welch clamp. Same `c: 2 -> 500` anneal as `idbms`, no barrier and no `lambda`. Best for `n/m <~ 2`. |
| `imsq_mom` | IMSQ plus per-atom heavy-ball momentum `0.6` with adaptive restart, at half the step size. Best for `n/m >~ 2`. |

Aliases `gnc` and `gnc_mom` map to `idbms` and `idbms_mom`.

## Files

```
run_experiment.m     single driver: set frame sizes + methods, then run
design_frame.m       method dispatcher; the tuned recipes live here
idb_frame.m          block-coordinate solver (barrier, GNC annealing, momentum)
bisection_frame.m    bisection on the target coherence
frame_grad_idb.m     IDB gradient: weighted quadratic + hinge barrier
frame_grad_idbms.m   GNC-IDBMS gradient: quadratic + multi-similarity barrier
imsq_frame.m         block-coordinate solver for the single-term objective
frame_grad_imsq.m    IMSQ gradient: one weighted quadratic, with the Welch clamp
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

## IMSQ

IDB and GNC-IDBMS both minimise a weighted quadratic **plus** a separate
barrier. IMSQ collapses the two into one, by carrying the multi-similarity
exponential scores inside the weight matrix of the quadratic:

```
IDB     f_j(d) = 1/2 sum_i w_i (d_i'd)^2 + lambda B(d),  w_i = max(|v_i|/mu, 1)
IMSQ    f_j(d) = 1/2 sum_i w_i (d_i'd)^2,                w_i = e^{beta(|v_i|-mu)}
```

with `w` frozen when the gradient is taken, so `g = F(w .* v)`. Normalised,
`sum_i w~_i v_i^2` is the expectation of `v^2` under a Boltzmann distribution
over the pairs, with the worst pair as the ground state and `beta` as inverse
temperature. Annealing `beta` therefore sweeps the single term from the plain
unweighted quadratic — the frame potential, minimised by tight frames — toward
the coherence itself. The anneal is the same one `idbms` uses, `c = beta*mu`
from 2 to 500; there is no barrier and no `lambda` to set.

**The Welch clamp.** At high `beta` the weights of well-separated pairs vanish
and the objective keeps no global restoring force, which is the one thing the
two-term formulation still has. Adding a constant to the weights restores it,
and an additive constant *is* a clamp on the energies from below:

```
e^{b(|v_i|-smax)} + e^{b(s0-smax)}  ~=  e^{b(max(|v_i|,s0)-smax)}
```

Taking `s0 = mu_W`, the Welch bound, says a pair is never rewarded for beating
a bound no frame can beat for every pair at once — pushing one pair below it
only steals coherence from its neighbours. That gives

```
phi = e^{beta(mu_W - smax)} = e^{-c G},   c = beta*mu_W,   G = smax/mu_W - 1
```

with **no free parameter and no schedule**. It anneals itself as `beta` ramps
and the atom's relative Welch gap `G` closes, and it gates itself on `n/m`:
where that gap is wide, as at high redundancy, `phi` underflows and the clamp
switches off.

**Step size and which variant.** `gamma0` follows a fixed two-branch rule —
`1` for `n/m < 2`, `0.5` otherwise — in the same spirit as IDB's `n/m` rule for
`lambda`; nothing is tuned per size. Use plain `imsq` near the square case and
`imsq_mom` from `n/m = 2` upward, the same switch and the same direction as
between `idbms` and `idbms_mom`. Momentum at the *full* step degrades the
method; halving the step is what makes it pay, because the failure mode is the
size of `gamma*||g||` rather than momentum itself.

**One configuration needs care.** At `20 x 5000` the rule's step of `0.5` is far
too large: plain `imsq` fails in the first bisection round and returns a
collapsed frame near coherence 1, which `imsq_frame` warns about. `imsq_mom`,
at half the step, is the variant for that size. A step near `2m/n` also
recovers a valid design if plain IMSQ is wanted there:

```matlab
[~, mu] = design_frame('imsq', 20, 5000, 'seed', 0, 'gamma0', 0.008);
```

This is the same kind of per-size step exception the published tables already
make for IDB at that configuration.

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
