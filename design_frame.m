function [F, mu, info] = design_frame(method, m, n, varargin)
%DESIGN_FRAME  Design an incoherent m x n frame with one of the compared methods.
%  This is the single place where the tuned recipe of each method is defined.
%
%  [F, mu]       = design_frame(method, m, n)
%  [F, mu, info] = design_frame(method, m, n, 'seed', 0, 'K', 2000, ...)
%
%  method (case-insensitive):
%    'idb'        Distance-barrier baseline: weighted quadratic + hinge barrier,
%                 block-coordinate descent under a bisection on the target
%                 coherence. lambda follows the published n/m rule.
%    'idbms'      GNC-IDBMS: the IDB quadratic with the hinge replaced by an
%                 annealed multi-similarity (log-sum-exp) barrier, c: 2 -> 500,
%                 lambda = 12.                       [best for n/m <~ 3]
%    'idbms_mom'  GNC-IDBMS plus per-atom heavy-ball momentum 0.6 with adaptive
%                 restart.                           [best for n/m >~ 4]
%    'imsq'       IMSQ: the two terms collapsed into a single weighted
%                 quadratic, w_i = e^{beta(|v_i| - mu)}, with the Welch clamp.
%                 Same c: 2 -> 500 anneal as IDBMS, no barrier and no barrier
%                 weight.                             [best for n/m <~ 2]
%    'imsq_mom'   IMSQ plus per-atom heavy-ball momentum 0.6 with adaptive
%                 restart, at half the step size.     [best for n/m >~ 2]
%    'taap'       Targeted Accelerated Alternating Projections, authors'
%                 settings.
%  Aliases: 'gnc' = 'idbms', 'gnc_mom' = 'idbms_mom'.
%
%  The IMSQ step size follows a fixed two-branch rule, gamma0 = 1 for n/m < 2
%  and 0.5 otherwise, in the same spirit as IDB's n/m rule for lambda; nothing
%  is tuned per size. The one configuration it does not suit is 20 x 5000,
%  where plain 'imsq' collapses and 'imsq_mom' is the variant to use; see the
%  README.
%
%  Name/value options (defaults):
%    'seed'    (0)      RNG seed for the random initial frame
%    'K'       (2000)   sweeps per bisection step (IDB / IDBMS family)
%    'Kbis'    (15)     number of bisection steps
%    'gamma0'  ([])     initial step size; [] uses the method's default
%    'field'   ('real') TAAP field: 'real' | 'complex'
%    'init'    ('randn') initial frame, one of
%                         'randn'  normalised Gaussian columns, the default
%                                  and what the published tables used
%                         'untf'   random unit-norm tight frame, drawn by
%                                  gen_rand_untf
%                       The choice applies to every method, and to the random
%                       frame that fixes the upper end of the bisection
%                       interval. The two differ by at most a few units in the
%                       fourth decimal, in both directions and with neither
%                       ahead; see the README.
%    'verbose' (false)  print per-bisection / per-TAAP-round progress
%
%  Output:
%    F     - designed m x n frame with unit-norm columns
%    mu    - its mutual coherence, max_{i~=j} |f_i' f_j|
%    info  - struct with the parameters actually used

    ip = inputParser;
    ip.addParameter('seed',    0);
    ip.addParameter('K',       2000);
    ip.addParameter('Kbis',    15);
    ip.addParameter('gamma0',  []);
    ip.addParameter('field',   'real');
    ip.addParameter('init',    'randn');
    ip.addParameter('verbose', false);
    ip.parse(varargin{:});
    o = ip.Results;

    switch lower(method)                  % accept the paper's short names
        case 'gnc',     method = 'idbms';
        case 'gnc_mom', method = 'idbms_mom';
    end

    bound = getBound(m, n);
    nm    = n/m;
    info  = struct('method',lower(method),'m',m,'n',n,'seed',o.seed, ...
                   'bound',bound,'nm',nm,'K',o.K,'Kbis',o.Kbis,'init',o.init);

    % ---------------------------- TAAP ----------------------------------
    if strcmpi(method, 'taap')
        rng(o.seed);
        F0   = init_frame(m, n, o.init);
        opts = struct('beta',2,'N_budg',100000,'tau',1e-6,'N_p',100, ...
                      'eps_p',1e-3,'eps_s',1e-1,'accel',true, ...
                      'verbose',o.verbose);
        [F, mu, N] = taap(F0, m, n, o.field, opts);
        info.N_tot = N;
        info.opts  = opts;
        return
    end

    % ------------------- IDB / IDBMS family recipes ----------------------
    switch lower(method)
        case 'idb'
            % published trade-off rule for the barrier weight
            if     nm <  2,  lam = 0.2;
            elseif nm < 10,  lam = 0.5;
            elseif nm <= 20, lam = 1;
            else,            lam = 2;
            end
            p = struct('lambda', lam);
            btype = 'IDB';  g0 = 0.1;
            info.lambda = lam;

        case 'idbms'
            p = struct('lambda', 12, 'bsched', gnc_schedule(bound));
            p.beta = p.bsched(1);
            btype = 'IDBMS'; g0 = 0.1;
            info.lambda = 12; info.bsched = p.bsched;

        case 'idbms_mom'
            p = struct('lambda', 12, 'bsched', gnc_schedule(bound), ...
                       'momentum', 0.6, 'mom_restart', true);
            p.beta = p.bsched(1);
            btype = 'IDBMS'; g0 = 0.1;
            info.lambda = 12; info.bsched = p.bsched; info.momentum = 0.6;

        case {'imsq','imsq_mom'}
            % Single term: no lambda, and the gradient handle stands in for the
            % barrier name. bound reaches frame_grad_imsq as the clamp point.
            p = struct('bsched', gnc_schedule(bound), 'bound', bound);
            p.beta = p.bsched(1);
            btype = @frame_grad_imsq;
            if nm < 2, g0 = 1; else, g0 = 0.5; end   % the two-branch step rule
            if strcmpi(method, 'imsq_mom')
                p.momentum = 0.6;  p.mom_restart = true;
                g0 = g0/2;                % momentum pays only at a halved step
                info.momentum = 0.6;
            end
            info.bsched = p.bsched;

        otherwise
            error('design_frame:unknownMethod', ...
                  ['unknown method "%s" ' ...
                   '(idb | idbms | idbms_mom | imsq | imsq_mom | taap)'], method);
    end

    % the published special case for the extreme 20 x 5000 configuration
    if m == 20 && n == 5000 && strcmpi(method,'idb'), g0 = 0.01; end
    if ~isempty(o.gamma0), g0 = o.gamma0; end
    info.gamma0 = g0;
    info.btype  = btype;

    p.init = o.init;                 % passed through bisection_frame to the solver

    % search interval: Welch bound below, coherence of a random frame above
    rng(o.seed);
    Fr     = init_frame(m, n, o.init);
    mu_max = max(max(abs(Fr'*Fr - eye(n))));
    rng(o.seed);                     % re-seed: the solver draws its own frame
    [F, mu] = bisection_frame(bound, mu_max, o.Kbis, m, n, o.K, g0, ...
                              0.999, 5, 1e-4, btype, p, o.verbose);
end

function F = init_frame(m, n, init)
%INIT_FRAME  Random initial frame of the requested kind.
%  'randn' normalises a Gaussian matrix and is what the published runs use;
%  'untf' draws a random unit-norm tight frame instead. UNTF initialisation is
%  the natural choice for methods whose derivation assumes tightness, and is
%  offered here so that such a comparison can be reproduced; for the barrier
%  methods of this repository it makes no measurable difference.
    switch lower(init)
        case 'randn', F = normcols(randn(m,n));
        case 'untf',  F = normcols(gen_rand_untf(m,n));
        otherwise
            error('design_frame:unknownInit', ...
                  'unknown init "%s" (randn | untf)', init);
    end
end

function bs = gnc_schedule(bound)
%GNC_SCHEDULE  Annealing range for the barrier temperature beta.
%  The schedule is specified through the dimensionless product c = beta*mu,
%  run from c_0 = 2 to c_K = 500; here mu is approximated by the coherence
%  lower bound, which fixes the range once per frame size.
    bs = [max(round(2/bound), 2), round(500/bound)];
end
