function [F, cohv] = imsq_frame(m, n, desired_coh, K, gamma0, rho, search_it, ...
                                tol_stop, gradfun, p)
%IMSQ_FRAME  Block-coordinate frame design for the single-term IMSQ objective.
%  The counterpart of idb_frame for a method that has no barrier: it takes the
%  atom gradient as a function handle rather than a barrier name, since IMSQ's
%  whole objective is the one weighted quadratic that frame_grad_imsq
%  differentiates.
%
%  Atoms are visited in a random order each sweep. For each, the step
%
%     d <- (d - gamma*g + mom*P_j) / ||.||
%
%  is accepted by a step-halving line search on the atom's own worst
%  correlation. With dn = (d - gamma*g)/||.||, F'*dn = (v - gamma*F'*g)/||.||,
%  so each trial costs O(n) rather than a fresh O(mn) product. The frame with
%  the best coherence over all sweeps is returned, not the last one.
%
%  Input:
%    m, n         - frame size (m x n, m < n)
%    desired_coh  - target mutual coherence. It drives the stopping test only;
%                   the IMSQ weights are shifted by the largest score and so do
%                   not use it (see frame_grad_imsq).
%    K            - maximum number of sweeps
%    gamma0       - initial step size
%    rho          - per-sweep step decay (< 1)
%    search_it    - maximum halvings in the line search
%    tol_stop     - stopping tolerance
%    gradfun      - handle to the atom gradient, called gradfun(v, d, F, j, p)
%    p            - parameter struct, passed to gradfun untouched, plus
%                     .bsched      [beta_lo beta_hi], geometric anneal over K
%                     .momentum    heavy-ball coefficient (0 disables)
%                     .mom_restart reset the momentum when coherence rebounds
%                     .init        'randn' (default) or 'untf'
%                     .F0          supply the initial frame directly
%  Output:
%    F            - frame with the best coherence found over the sweeps
%    cohv         - mutual coherence after each sweep

    if nargin < 8  || isempty(tol_stop), tol_stop = 1e-4; end
    if nargin < 10 || isempty(p),        p = struct(); end
    p.mu = desired_coh;                  % kept in sync, as idb_frame does

    if isfield(p,'F0') && ~isempty(p.F0)
        F = p.F0;                        % shared initial frame / warm start
    elseif isfield(p,'init') && strcmpi(p.init,'untf')
        F = normcols(gen_rand_untf(m,n));   % random unit-norm tight frame
    else
        F = normcols(randn(m,n));           % 'randn', the default
    end

    cohv     = zeros(1,K);
    coh_min  = 1;
    F_best   = F;
    diag_idx = 1:n+1:n*n;

    anneal = isfield(p,'bsched') && ~isempty(p.bsched);
    if anneal
        b_lo = p.bsched(1);
        b_hi = p.bsched(2);
    end

    mom = 0; if isfield(p,'momentum'), mom = p.momentum; end
    mom_restart = isfield(p,'mom_restart') && p.mom_restart;
    if mom > 0, Pv = zeros(m,n); end

    for k = 1 : K
        if anneal
            t = (k-1)/max(K-1,1);
            p.beta = b_lo * (b_hi/b_lo)^t;
        end

        perm = randperm(n-1) + 1;
        for j = perm
            d = F(:,j);
            v = F'*d;
            v(j) = 0;

            g = gradfun(v, d, F, j, p);

            Fg = F'*g;
            Fg(j) = 0;
            c_max = max(abs(v));
            g_now = gamma0;

            if mom > 0
                pj = Pv(:,j);  Fpj = F'*pj;  Fpj(j) = 0;
                for i = 1 : search_it
                    dvec = d - g_now*g + mom*pj;
                    nrm  = norm(dvec);
                    vn   = (v - g_now*Fg + mom*Fpj)/nrm;
                    if max(abs(vn)) < c_max, break; end
                    g_now = g_now/2;
                end
                newd    = dvec/nrm;
                Pv(:,j) = newd - d;
                F(:,j)  = newd;
            else
                for i = 1 : search_it
                    dvec = d - g_now*g;
                    nrm  = norm(dvec);
                    vn   = (v - g_now*Fg)/nrm;
                    if max(abs(vn)) < c_max, break; end
                    g_now = g_now/2;
                end
                F(:,j) = dvec/nrm;
            end
        end
        gamma0 = gamma0*rho;

        G = F'*F;
        G(diag_idx) = 0;
        cohv(k) = max(abs(G(:)));
        if cohv(k) < coh_min
            coh_min = cohv(k);
            F_best  = F;
        end
        if mom > 0 && mom_restart && cohv(k) > 1.02*coh_min
            Pv = zeros(m,n);
        end
        if coh_min - desired_coh < tol_stop
            cohv = cohv(1:k);
            break
        end
    end

    F = F_best;
    if coh_min > 0.5                 % a design never legitimately ends here
        warning('imsq_frame:collapsed', ...
                ['best coherence %.5f at %dx%d: the frame collapsed rather ' ...
                 'than converged; the step size is too large for this size'], ...
                coh_min, m, n);
    end
end
