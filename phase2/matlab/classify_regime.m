function [lab, info] = classify_regime(p)
%CLASSIFY_REGIME  Analytical classification of the governance regime.
%   lab is one of 'E1'...'E8' when exactly one vertex is stable, or 'none'
%   when no vertex satisfies the local-stability conditions (the
%   non-convergent band of Proposition 7).
%
%   info collects the derived thresholds used in the paper:
%       u2star  threshold above which E7 is stable (Proposition 3)
%       u2dag   threshold below which E6 is stable (Proposition 5)
%       Eubar   premium required for the trap to exist (Proposition 2)

A = p.fp - p.Cp2;
B = p.Em + p.Cb - (1 - p.u1) * p.Eu;
H = p.fb1 + p.Rb;
u2 = p.u2;  Cu = p.Cu;  fu = p.fu;  Rp2 = p.Rp2;
K = (1 - p.u1) * p.Eu + p.fb1 + p.fb2;
L = (1 - p.u1) * p.Eu + p.fb2;

info.u2star = ((1 - p.u1) * p.Eu - p.Em - p.Cb) / ...
              ((1 - p.u1) * p.Eu + p.fb1 + p.fb2);
info.u2dag  = ((1 - p.u1) * p.Eu - p.Em - p.Cb - p.fb1 - p.Rb) / ...
              ((1 - p.u1) * p.Eu + p.fb2);
info.Eubar  = (p.Em + p.Cb + p.Rb + p.fb1) / (1 - p.u1);

% Priority order follows the economic reading, so that when several vertices
% pass the sign test (a measure-zero coincidence) the reported label is the
% one the paper discusses.
lam = struct( ...
    'E2', [A + Rp2, B + H, Cu - fu], ...
    'E3', [A, -B, -Cu], ...
    'E6', [-A - Rp2, B + H + u2 * L, Cu - (1 - u2) * fu], ...
    'E7', [-A, -B - u2 * K, -Cu]);

order = {'E2','E3','E6','E7'};
lab = 'none';
for k = 1:numel(order)
    if all(lam.(order{k}) < 0)
        lab = order{k};
        return
    end
end
end
