%% run_all.m -- regenerate every number and figure of Section 5
%  Manuscript JJIM-D-26-00584R1 (second revision)
%  Requires: MATLAB R2020b or later; base MATLAB only (no toolboxes).
%  Runtime:  about 20 s on a laptop.
%
%  Execution order: run this file.  Helper functions in the same folder:
%     set_base_params.m, payoff_delta.m, corner_eigenvalues.m,
%     classify_regime.m, integrate_replicator.m
%
%  Expected outputs (printed to the command window and saved to ../figures_matlab):
%     table_eigenvalues.txt   corrected Table 4
%     fig2_regime_map.png     analytical regime map
%     fig3_threshold.png      corrected u2*(Eu) vs. the submitted Eq. (8)
%     fig4_scenarios.png      four cases, three initial conditions each
%     fig5_reactive_E6.png    convergence to E6(1,0,1)
%     fig6_oscillation.png    neutral closed orbits
%     fig7_factorial.png      2x2 design at Eu = 650

clear; clc; close all;
outdir = fullfile(fileparts(mfilename('fullpath')), '..', 'figures_matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end

blue = [0.247 0.490 0.549]; red = [0.820 0.286 0.357]; amber = [0.929 0.682 0.286];

%% ---------------------------------------------------------------- Table 4
fid = fopen(fullfile(outdir, 'table_eigenvalues.txt'), 'w');
cases = { 'Scenario I as submitted (fp=30, u2=0.4, Eu=200)', 30, 0.4, 200
          'Scenario I high premium   (fp=30, u2=0.4, Eu=650)', 30, 0.4, 650
          'Scenario II stress test   (fp=400, u2=0.3, Eu=200)', 400, 0.3, 200
          'Scenario III maturity     (fp=120, u2=0.9, Eu=200)', 120, 0.9, 200 };

for c = 1:size(cases, 1)
    p = set_base_params('fp', cases{c,2}, 'u2', cases{c,3}, 'Eu', cases{c,4});
    T = corner_eigenvalues(p);
    fprintf(fid, '\n=== %s ===\n', cases{c,1});
    fprintf(fid, '%-4s %6s %6s %6s %10s %10s %10s %8s\n', ...
            'vert','a','b','g','l1','l2','l3','stable');
    for r = 1:height(T)
        fprintf(fid, '%-4s %6.0f %6.0f %6.0f %10.2f %10.2f %10.2f %8d\n', ...
                T.vertex{r}, T.alpha(r), T.beta(r), T.gamma(r), ...
                T.lambda1(r), T.lambda2(r), T.lambda3(r), T.stable(r));
    end
    [lab, info] = classify_regime(p);
    fprintf(fid, 'regime = %s ; u2* = %.3f ; u2-dagger = %.3f ; Eubar = %.1f\n', ...
            lab, info.u2star, info.u2dag, info.Eubar);
end
fclose(fid);
type(fullfile(outdir, 'table_eigenvalues.txt'));

%% ------------------------------------------------------- Figure 2: regimes
fpv = linspace(20, 140, 121);  euv = linspace(150, 800, 131);
M = zeros(numel(euv), numel(fpv));
for i = 1:numel(euv)
    for j = 1:numel(fpv)
        p = set_base_params('fp', fpv(j), 'u2', 0.4, 'Eu', euv(i));
        M(i,j) = regime_code(classify_regime(p));
    end
end
cmap = [ 0.820 0.286 0.357   % E2
         0.553 0.600 0.682   % E3
         0.929 0.682 0.286   % E6
         0.247 0.490 0.549   % E7
         0.910 0.890 0.773 ];% none
figure('Position',[100 100 760 300]);
subplot(1,2,1);
imagesc(fpv, euv, M); axis xy; colormap(cmap); caxis([0.5 5.5]);
hold on; yl = ylim;
plot([50 50], yl, 'k:', [80 80], yl, 'k--');
plot(xlim, [537.5 537.5], 'k-.');
xlabel('f_p'); ylabel('E_u'); title('(a) u_2 = 0.4');
subplot(1,2,2);
u2v = linspace(0.01, 0.99, 99);
M2 = zeros(numel(u2v), numel(fpv));
for i = 1:numel(u2v)
    for j = 1:numel(fpv)
        p = set_base_params('fp', fpv(j), 'u2', u2v(i), 'Eu', 650);
        M2(i,j) = regime_code(classify_regime(p));
    end
end
imagesc(fpv, u2v, M2); axis xy; colormap(cmap); caxis([0.5 5.5]);
hold on;
plot([50 50], ylim, 'k:', [80 80], ylim, 'k--');
plot(xlim, [0.125 0.125], 'k-', xlim, [0.293 0.293], 'k-');
xlabel('f_p'); ylabel('u_2'); title('(b) E_u = 650');
print(gcf, fullfile(outdir,'fig2_regime_map.png'), '-dpng', '-r220');

%% ----------------------------------------------------- Figure 3: threshold
eu = linspace(200, 900, 400);
p0 = set_base_params();
us = arrayfun(@(e) u2star_of(set_base_params('Eu', e)), eu);
old = (eu - p0.Em - p0.Cb) ./ (eu * (1 - p0.u1));
figure('Position',[100 100 440 320]);
plot(eu, us, 'Color', blue, 'LineWidth', 1.8); hold on;
plot(eu, old, '--', 'Color', red, 'LineWidth', 1.4);
plot([200 900], [1 1], ':', 'Color', [0.4 0.4 0.4]);
xlabel('E_u'); ylabel('u_2^{*}'); ylim([0 2.4]);
legend({'corrected u_2^{*}','submitted Eq. (8)'}, 'Location','northwest');
print(gcf, fullfile(outdir,'fig3_threshold.png'), '-dpng', '-r220');

%% ----------------------------------------------------- Figure 4: scenarios
cs = { 30,0.4,200 ; 30,0.4,650 ; 80,0.7,200 ; 120,0.9,200 };
figure('Position',[100 100 760 520]);
for s = 1:4
    subplot(2,2,s);
    p = set_base_params('fp', cs{s,1}, 'u2', cs{s,2}, 'Eu', cs{s,3});
    ics = {[0.3;0.5;0.4], '-'; [0.1;0.3;0.2], '--'; [0.7;0.7;0.6], ':'};
    for k = 1:3
        [t, X] = integrate_replicator(p, ics{k,1}, 60, 1201);
        plot(t, X(1,:), ics{k,2}, 'Color', blue,  'LineWidth', 1.1); hold on;
        plot(t, X(2,:), ics{k,2}, 'Color', red,   'LineWidth', 1.1);
        plot(t, X(3,:), ics{k,2}, 'Color', amber, 'LineWidth', 1.1);
    end
    xlim([0 12]); ylim([-0.02 1.02]);
    xlabel('t'); ylabel('strategy share');
    [lab,~] = classify_regime(p);
    title(sprintf('case %d  (regime %s)', s, lab));
end
print(gcf, fullfile(outdir,'fig4_scenarios.png'), '-dpng', '-r220');

%% ---------------------------------------------- Figure 5: reactive E6
p6 = set_base_params('fp', 55, 'u2', 0.1, 'Eu', 650);
[t, X] = integrate_replicator(p6, [0.3;0.5;0.4], 200, 4001);
figure('Position',[100 100 700 280]);
subplot(1,2,1);
plot(t, X(1,:), 'Color', blue, 'LineWidth', 1.3); hold on;
plot(t, X(2,:), 'Color', red,  'LineWidth', 1.3);
plot(t, X(3,:), 'Color', amber,'LineWidth', 1.3);
xlabel('t'); ylabel('strategy share');
legend({'alpha','beta','gamma'}, 'Location','east');
title('(a) convergence to E_6(1,0,1)');
subplot(1,2,2);
plot(X(1,:), X(3,:), 'Color', [0.373 0.059 0.251], 'LineWidth', 1.0);
xlabel('alpha'); ylabel('gamma'); title('(b) phase portrait');
print(gcf, fullfile(outdir,'fig5_reactive_E6.png'), '-dpng', '-r220');

%% ------------------------------------------- Figure 6: neutral orbits
po = set_base_params('fp', 60, 'u2', 0.2, 'Eu', 650);
figure('Position',[100 100 700 280]);
subplot(1,2,1);
[t, X] = integrate_replicator(po, [0.3;0.5;0.99], 10, 4001);
plot(t, X(1,:), 'Color', blue, 'LineWidth', 1.0); hold on;
plot(t, X(2,:), 'Color', red,  'LineWidth', 1.0);
plot(t, X(3,:), 'Color', amber,'LineWidth', 1.0);
xlim([0 10]); xlabel('t'); ylabel('strategy share');
title('(a) no decay in amplitude');
subplot(1,2,2);
ics = {[0.30;0.50;0.99], blue ; [0.70;0.20;0.99], red ; [0.10;0.90;0.99], amber};
for k = 1:3
    [~, Y] = integrate_replicator(po, ics{k,1}, 300, 60001);
    plot(Y(1,:), Y(2,:), 'Color', ics{k,2}, 'LineWidth', 1.0); hold on;
    tail = Y(:, round(0.67*end):end);
    amp = max(tail(1,:)) - min(tail(1,:));
    fprintf('ic %d: amplitude(alpha) = %.4f\n', k, amp);
end
xlabel('alpha'); ylabel('beta'); title('(b) three closed orbits');
print(gcf, fullfile(outdir,'fig6_oscillation.png'), '-dpng', '-r220');

%% --------------------------------------------------- Figure 7: factorial
cells = { 'A (low f_p, low u_2)',  30, 0.1
          'B (high f_p, low u_2)', 120, 0.1
          'C (low f_p, high u_2)', 30, 0.9
          'D (high f_p, high u_2)',120, 0.9 };
figure('Position',[100 100 760 500]);
for s = 1:4
    subplot(2,2,s);
    p = set_base_params('fp', cells{s,2}, 'u2', cells{s,3}, 'Eu', 650);
    [t, X] = integrate_replicator(p, [0.3;0.5;0.4], 120, 2401);
    plot(t, X(1,:), 'Color', blue, 'LineWidth', 1.3); hold on;
    plot(t, X(2,:), 'Color', red,  'LineWidth', 1.3);
    plot(t, X(3,:), 'Color', amber,'LineWidth', 1.3);
    [lab,~] = classify_regime(p);
    title(sprintf('%s -> %s', cells{s,1}, lab));
    xlabel('t'); ylabel('strategy share'); ylim([-0.02 1.02]);
end
print(gcf, fullfile(outdir,'fig7_factorial.png'), '-dpng', '-r220');

fprintf('\nAll outputs written to %s\n', outdir);

%% ------------------------------------------------------------- local helpers
function c = regime_code(lab)
    switch lab
        case 'E2', c = 1;
        case 'E3', c = 2;
        case 'E6', c = 3;
        case 'E7', c = 4;
        otherwise, c = 5;
    end
end

function u = u2star_of(p)
    u = ((1 - p.u1) * p.Eu - p.Em - p.Cb) / ...
        ((1 - p.u1) * p.Eu + p.fb1 + p.fb2);
end
