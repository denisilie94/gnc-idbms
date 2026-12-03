%RUN_ABLATION  Ablation of the two ingredients of GNC-IDBMS: annealing and momentum.
%
%  Runs six variants on each frame size of the CONFIGURATION block and prints
%  the resulting mutual coherences. The variants cross the barrier and its
%  temperature schedule with the per-atom heavy-ball momentum:
%
%    'idb'          hinge barrier (IDB)
%    'idb_mom'      hinge barrier + momentum
%    'ms_fix'       multi-similarity barrier at the fixed temperature
%                   beta = c_fix/bound, i.e. GNC-IDBMS without annealing
%    'ms_fix_mom'   the same + momentum
%    'gnc'          GNC-IDBMS: multi-similarity barrier annealed, c: 2 -> 500
%    'gnc_mom'      GNC-IDBMS + momentum
%
%  Momentum is always eta = 0.6 with the adaptive restart of idb_frame. The
%  'idb', 'gnc' and 'gnc_mom' runs go through design_frame unchanged; the
%  other three reuse its recipes and differ only in the temperature schedule
%  or in the momentum. Every run follows the protocol of the published tables:
%  seed 0, K = 2000 sweeps, 15 bisection steps, 5 halvings, gamma0 = 0.1,
%  rho = 0.999, tolerance 1e-4.
%
%  Each finished run is appended to the CSV file at once, so an interrupted
%  run keeps its results. Run time grows quickly with n, from seconds at
%  64 x 128 to about half an hour per variant at 30 x 1000 on a single core;
%  to go faster, start several MATLAB sessions on disjoint rows of 'frames'.
%
%  Requires only base MATLAB (no toolboxes).

clear; clc;
addpath(fileparts(mfilename('fullpath')));

%% ============================ CONFIGURATION ============================

% Frame sizes, one [m n] pair per row. The default is a quick check that
% takes about half a minute in total.
frames = [ 50   60 ];   % FLIP, near square (n/m = 1.2)

% The sizes of the ablation reported in the paper (n/m from 4 to 33);
% uncomment to reproduce it.
% frames = [ 64  256      % CPM,   n/m = 4
%            64  640      % CPM,   n/m = 10
%            25  800      % TELET, n/m = 32
%            30 1000 ];   % TELET, n/m = 33.3

% Variants to run (any subset, in any order).
variants = {'idb', 'idb_mom', 'ms_fix', 'ms_fix_mom', 'gnc', 'gnc_mom'};

c_fix   = 500;      % fixed temperature of 'ms_fix*', as beta = c_fix/bound;
                    % 500 is the sharp end of the GNC-IDBMS schedule
seed    = 0;        % RNG seed for the random initial frame
K       = 2000;     % sweeps per bisection step
Kbis    = 15;       % number of bisection steps on the target coherence
savecsv = 'ablation.csv';   % results are appended here; '' disables

%% =======================================================================

nF  = size(frames, 1);
nV  = numel(variants);
coh = nan(nF, nV);

if ~isempty(savecsv) && ~isfile(savecsv)
    fid = fopen(savecsv, 'w');
    fprintf(fid, 'm,n,variant,c_fix,seed,coherence,seconds\n');
    fclose(fid);
end

fprintf('\nAblation | seed %d | K = %d | Kbis = %d | c_fix = %g\n', ...
        seed, K, Kbis, c_fix);

for i = 1:nF
    m = frames(i,1);
    n = frames(i,2);
    bound = getBound(m, n);
    fprintf('\n%d x %d   (n/m = %.1f, bound %.5f)\n', m, n, n/m, bound);

    for jv = 1:nV
        v = variants{jv};
        tic;
        switch v
            case 'idb'
                [~, mu] = design_frame('idb', m, n, ...
                                       'seed', seed, 'K', K, 'Kbis', Kbis);
            case 'gnc'
                [~, mu] = design_frame('idbms', m, n, ...
                                       'seed', seed, 'K', K, 'Kbis', Kbis);
            case 'gnc_mom'
                [~, mu] = design_frame('idbms_mom', m, n, ...
                                       'seed', seed, 'K', K, 'Kbis', Kbis);
            otherwise
                [p, btype, g0] = ablation_recipe(v, m, n, bound, c_fix);
                mu = run_bisection(m, n, seed, K, Kbis, g0, btype, p, bound);
        end
        t = toc;
        coh(i,jv) = mu;
        fprintf('  %-11s %.5f   (%.0f s)\n', v, mu, t);

        if ~isempty(savecsv)
            fid = fopen(savecsv, 'a');
            fprintf(fid, '%d,%d,%s,%g,%d,%.6f,%.1f\n', ...
                    m, n, v, c_fix, seed, mu, t);
            fclose(fid);
        end
    end
end

% --- summary -------------------------------------------------------------
fprintf('\n%5s %5s', 'm', 'n');
fprintf(' %11s', variants{:});
fprintf('\n');
for i = 1:nF
    fprintf('%5d %5d', frames(i,1), frames(i,2));
    fprintf(' %11.5f', coh(i,:));
    fprintf('\n');
end


function [p, btype, g0] = ablation_recipe(v, m, n, bound, c_fix)
%ABLATION_RECIPE  Parameters of the variants that design_frame does not offer.
    nm = n/m;
    g0 = 0.1;
    switch v
        case 'idb_mom'
            % the 'idb' recipe of design_frame, plus momentum
            if     nm <  2,  lam = 0.2;
            elseif nm < 10,  lam = 0.5;
            elseif nm <= 20, lam = 1;
            else,            lam = 2;
            end
            p = struct('lambda', lam, 'momentum', 0.6, 'mom_restart', true);
            btype = 'IDB';
            if m == 20 && n == 5000, g0 = 0.01; end   % published special case
        case {'ms_fix', 'ms_fix_mom'}
            % the 'idbms' recipe without 'bsched': idb_frame keeps beta fixed
            p = struct('lambda', 12, 'beta', round(c_fix/bound));
            if strcmp(v, 'ms_fix_mom')
                p.momentum    = 0.6;
                p.mom_restart = true;
            end
            btype = 'IDBMS';
        otherwise
            error('run_ablation:unknownVariant', ...
                  'unknown variant "%s" (idb | idb_mom | ms_fix | ms_fix_mom | gnc | gnc_mom)', v);
    end
    p.init = 'randn';
end


function mu = run_bisection(m, n, seed, K, Kbis, g0, btype, p, bound)
%RUN_BISECTION  Same setup as the IDB/IDBMS branch of design_frame.
    rng(seed);
    Fr     = normcols(randn(m, n));
    mu_max = max(max(abs(Fr'*Fr - eye(n))));
    rng(seed);                      % re-seed: the solver draws its own frame
    [~, mu] = bisection_frame(bound, mu_max, Kbis, m, n, K, g0, ...
                              0.999, 5, 1e-4, btype, p, false);
end
