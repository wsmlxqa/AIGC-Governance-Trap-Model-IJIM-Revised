function T = corner_eigenvalues(p)
%CORNER_EIGENVALUES  Eigenvalues of the eight vertex configurations.
%   At every vertex of the unit cube the Jacobian of the replicator system is
%   diagonal (Lemma 1 of the paper), so the three eigenvalues are the diagonal
%   entries.  Returns a table with one row per vertex.
%
%   Columns: vertex, alpha, beta, gamma, lambda1, lambda2, lambda3, stable

A = p.fp - p.Cp2;
B = p.Em + p.Cb - (1 - p.u1) * p.Eu;
H = p.fb1 + p.Rb;
K = (1 - p.u1) * p.Eu + p.fb1 + p.fb2;
L = (1 - p.u1) * p.Eu + p.fb2;
u2 = p.u2;  Cu = p.Cu;  fu = p.fu;  Rp2 = p.Rp2;

name = {'E1';'E2';'E3';'E4';'E5';'E6';'E7';'E8'};
abc  = [0 0 0; 0 0 1; 0 1 0; 0 1 1; 1 0 0; 1 0 1; 1 1 0; 1 1 1];

lam = [ A,          B,                       fu - Cu
        A + Rp2,    B + H,                   Cu - fu
        A,         -B,                      -Cu
        A,         -B - H,                   Cu
       -A,          B + u2 * K,             (1 - u2) * fu - Cu
       -A - Rp2,    B + H + u2 * L,          Cu - (1 - u2) * fu
       -A,         -B - u2 * K,             -Cu
       -A,         -B - H - u2 * L,          Cu ];

stable = all(lam < 0, 2);

T = table(name, abc(:,1), abc(:,2), abc(:,3), ...
          lam(:,1), lam(:,2), lam(:,3), stable, ...
    'VariableNames', {'vertex','alpha','beta','gamma', ...
                      'lambda1','lambda2','lambda3','stable'});
end
