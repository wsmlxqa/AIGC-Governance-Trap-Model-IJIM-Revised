function [t, X] = integrate_replicator(p, ic, T, npts)
%INTEGRATE_REPLICATOR  Solve the replicator system in logit coordinates.
%   x = sigmoid(q) with q_i = logit(x_i) gives qdot_i = Delta_i, which removes
%   the stiffness that arises when a share approaches 0 or 1.  The sigmoid is
%   written as 0.5*(1+tanh(q/2)) so that large |q| neither overflows nor
%   introduces a discontinuity in the vector field (a discontinuity makes the
%   stiff solver grind near the faces).
%
%   ic    : 3x1 initial shares in (0,1), default [0.3;0.5;0.4]
%   T     : integration horizon, default 400
%   npts  : number of output points, default 4001

if nargin < 2 || isempty(ic),   ic   = [0.3; 0.5; 0.4]; end
if nargin < 3 || isempty(T),    T    = 400;             end
if nargin < 4 || isempty(npts), npts = 4001;            end

q0 = log(ic ./ (1 - ic));
opts = odeset('RelTol', 1e-9, 'AbsTol', 1e-12, 'MaxStep', T/50, ...
              'Vectorized', 'off');
rhs = @(tt, q) payoff_delta(0.5 * (1 + tanh(0.5 * q)), p);

[t, Q] = ode15s(rhs, linspace(0, T, npts), q0, opts);
X = (0.5 * (1 + tanh(0.5 * Q))).';   % 3 x numel(t), one row per strategy
end
