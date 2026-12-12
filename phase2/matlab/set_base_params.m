function p = set_base_params(varargin)
%SET_BASE_PARAMS  Baseline calibration of Table 5, optionally overridden.
%   p = set_base_params('fp', 55, 'u2', 0.1, 'Eu', 650)
%   All values are in normalized monetary units per period; the reference
%   scale is E_m = 100 (here set to 80 as in the paper).

p = struct( ...
    'Cp1', 50, 'Cp2', 80, ...
    'Rp1', 40, 'Rp2', 30, ...
    'Em',  80, 'Eu', 200, ...
    'Cb',  60, 'Rb',  25, ...
    'fb1', 50, 'fb2', 100, ...
    'Cu',   5, 'fu',  20, ...
    'u1', 0.6, 'u2', 0.4, ...
    'fp',  30);

if mod(numel(varargin), 2) ~= 0
    error('name-value pairs expected');
end
for k = 1:2:numel(varargin)
    name = varargin{k};
    if ~isfield(p, name)
        error('unknown parameter: %s', name);
    end
    p.(name) = varargin{k+1};
end
end
