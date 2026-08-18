function g = frame_grad_imsq(v, d, F, j, p)
%FRAME_GRAD_IMSQ  IMSQ atom gradient: one weighted quadratic, not two terms.
%  IDB and GNC-IDBMS minimise a weighted quadratic plus a separate barrier.
%  IMSQ collapses the pair into a single quadratic whose weight matrix carries
%  the multi-similarity exponential scores:
%
%     f_j(d) = 1/2 * sum_{i~=j} w_i * (d_i' d)^2,      w_i = e^{beta(|v_i| - mu)}
%
%  with w treated as fixed when the gradient is taken, exactly as IDB treats its
%  own max(|v_i|/mu, 1), so that
%
%     g = F * (w .* v).
%
%  Why one term suffices. Normalised, sum_i w~_i v_i^2 is the expectation of
%  v^2 under a Boltzmann distribution over the pairs, with the worst pair as the
%  ground state and beta as inverse temperature. It is therefore a smooth
%  surrogate for max_i v_i^2, and tends to it as beta grows. Annealing beta
%  sweeps the single term from the plain unweighted quadratic -- the frame
%  potential, minimised by tight frames -- toward the exact ell-infinity
%  objective, which is what mutual coherence is. IDB's max(|v_i|/mu, 1) is a
%  piecewise-linear stand-in for the same self-pacing, and it needs the hinge
%  barrier alongside it to target ell-infinity at all.
%
%  Note the gradient weight is w_i * v_i, not w_i * sign(v_i) as in the
%  multi-similarity barrier: the quadratic form scales each repulsion by the
%  correlation itself, so a pair that is already nearly orthogonal is left alone
%  even at small beta.
%
%  Scaling. The weights are computed shifted by the largest score,
%  w_i = e^{beta(|v_i| - s_max)}, which is the same objective up to one global
%  factor and cannot overflow; beta reaches the low thousands here and the raw
%  exponent would not survive it. The shift also removes mu from the weights
%  entirely: what remains is each pair's score relative to the current worst
%  pair, which is what an ell-infinity surrogate should measure. The target
%  still drives the search, through the bisection outside this function.
%
%  The Welch clamp. At high beta the weights of well-separated pairs vanish and
%  the objective keeps no global restoring force, which is the one thing the
%  two-term formulation still has over this one. Adding a constant to the
%  weights restores it, and an additive constant IS a clamp on the energies:
%
%     e^{b(|v_i|-smax)} + e^{b(s0-smax)}  ~=  e^{b(max(|v_i|,s0)-smax)},
%
%  so choosing s0 = mu_W, the Welch bound, states that a pair is never rewarded
%  for beating a bound no frame can beat for every pair at once -- pushing one
%  pair below it only steals coherence from its neighbours. That choice gives
%
%     phi = e^{beta(mu_W - smax)} = e^{-c G},   c = beta*mu_W,  G = smax/mu_W - 1
%
%  with no free parameter and no schedule. It anneals itself as beta ramps and
%  the atom's relative Welch gap G closes, and it gates itself on n/m: where the
%  gap is wide, as it is at high redundancy, phi underflows and the clamp
%  switches itself off.
%
%  Input:
%    v  - correlations F'*d of atom j with the others, with v(j) = 0   (n x 1)
%    d  - the current atom F(:,j), unit norm                           (m x 1)
%    F  - the full frame                                               (m x n)
%    j  - index of the current atom
%    p  - parameters: p.beta (inverse temperature), p.bound (Welch bound)
%  Output:
%    g  - gradient for atom j                                          (m x 1)

    s = abs(v);
    s(j) = -inf;                       % exclude the atom itself
    smax = max(s);

    w = exp(p.beta*(s - smax));        % exponent <= 0, so exp cannot overflow
    w(j) = 0;

    phi = min(exp(p.beta*(p.bound - smax)), 1);   % the Welch clamp
    if phi > 0
        w = w + phi;
        w(j) = 0;                      % the clamp must not revive the anchor
    end

    g = F*(w .* v);
end
