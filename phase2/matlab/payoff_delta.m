function d = payoff_delta(x, p)
%PAYOFF_DELTA  Net payoff differentials of the tripartite replicator system.
%   x = [alpha; beta; gamma] is the strategy-share vector, p is the parameter
%   struct built by set_base_params.  Returns d = [dP; dB; dU], so that
%   xdot_i = x_i (1 - x_i) d_i.

a = x(1);  b = x(2);  g = x(3);

dP = p.fp + g * (1 - b) * p.Rp2 - p.Cp2;

dB = p.Em + p.Cb + g * p.Rb ...
     + (g + a * p.u2 * (1 - g)) * p.fb1 ...
     + a * p.u2 * p.fb2 ...
     - (1 - p.u1) * (1 - a * p.u2) * p.Eu;

dU = (1 - p.u2 * a) * (1 - b) * p.fu - p.Cu;

d = [dP; dB; dU];
end
