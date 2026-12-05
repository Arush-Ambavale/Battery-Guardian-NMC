%% merge_and_retrain_v2_pure_nmc.m
% =========================================================================
% UNIFIED PURE NMC RETRAINING & BENCHMARK
% Merges 48 KIT cells (0°C, 10°C, 25°C, 40°C) with 21 Sandia cells (15°C, 25°C, 35°C)
% Total: 69 Pure NMC 18650 cells, 59,244 cycles.
%
% Evaluates under Grouped LOCO (holding out entire condition triplets)
% with 10 random seeds, SOH trajectory extrapolation to 80% crossing,
% and conformal uncertainty intervals.
% =========================================================================

clearvars; clc;
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
data_dir  = fullfile(repo_root, 'data');
res_dir   = fullfile(repo_root, 'results', 'soh_rul');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end

fprintf('[%s] Loading extracted KIT data and Sandia NMC data...\n', datetime('now','Format','HH:mm:ss'));
load(fullfile(data_dir, 'kit_extracted_pure_nmc.mat'), 'T_kit', 'T_kit_meta');
load(fullfile(data_dir, 'clean_unified_preprocessed.mat'), 'T_ext', 'T_master');

% Filter T_ext to Sandia only
snl_mask = ismember(T_ext.source, {'SNL', 'Sandia National Labs'});
T_snl = T_ext(snl_mask, :);
T_snl.source = repmat("Sandia National Labs", height(T_snl), 1);

snl_m_mask = ismember(T_master.source, {'SNL', 'Sandia National Labs'});
T_snl_meta = T_master(snl_m_mask, :);

% Harmonize column types and names
common_cols = {'cell_name','group_id','source','nominal_Ah','cycle','SOH_norm', ...
    'QCharge','IR','Tavg','Tmax','Tmin','chargetime','RUL_true'};

T_snl_sub = T_snl(:, common_cols);
T_kit_sub = T_kit(:, common_cols);

% Combine cycles
T_all = [T_snl_sub; T_kit_sub];

% Combine metadata
meta_cols = {'cell_id','group_id','source','nominal_Ah','start_capacity_Ah', ...
    'temperature_C','total_cycles','eol_cycle_80pct'};

T_snl_meta_sub = T_snl_meta(:, meta_cols);
T_kit_meta_sub = table(T_kit_meta.cell_id, T_kit_meta.group_id, T_kit_meta.source, ...
    T_kit_meta.nominal_Ah, T_kit_meta.start_capacity_Ah, T_kit_meta.temperature_C, ...
    T_kit_meta.total_cycles, T_kit_meta.eol_cycle_80pct, 'VariableNames', meta_cols);

T_master_all = [T_snl_meta_sub; T_kit_meta_sub];

fprintf('[%s] Master Pure NMC Corpus: %d cells (%d cycles).\n', ...
    datetime('now','Format','HH:mm:ss'), height(T_master_all), height(T_all));

% -------------------------------------------------------------------------
% Pre-EOL Filter for Training (SOH >= 80%)
% -------------------------------------------------------------------------
cell_eol_map = containers.Map(T_master_all.cell_id, T_master_all.eol_cycle_80pct);
is_pre_eol = false(height(T_all), 1);
for i = 1:height(T_all)
    cid = T_all.cell_name{i};
    if isKey(cell_eol_map, cid)
        is_pre_eol(i) = (T_all.cycle(i) <= cell_eol_map(cid));
    else
        is_pre_eol(i) = true;
    end
end

% Strict Set B Features
qchg_norm = T_all.QCharge ./ T_all.nominal_Ah;
X_soh = [qchg_norm, T_all.IR, T_all.Tavg, T_all.Tmax, T_all.Tmin, T_all.chargetime];
Y_soh = T_all.SOH_norm;

X_tr_pool   = X_soh(is_pre_eol, :);
Y_tr_pool   = Y_soh(is_pre_eol);
grp_tr_pool = T_all.group_id(is_pre_eol);

u_groups = unique(T_all.group_id);
n_groups = numel(u_groups);
u_cells  = unique(T_all.cell_name);
n_cells  = numel(u_cells);

SEEDS   = [42, 7, 13, 99, 123, 256, 512, 1024, 2048, 31415];
N_SEEDS = numel(SEEDS);

v2_master_res = NaN(N_SEEDS, n_cells, 8);

fprintf('[%s] Starting 10-seed Grouped LOCO retraining over %d groups x %d cells...\n', ...
    datetime('now','Format','HH:mm:ss'), n_groups, n_cells);

for s = 1:N_SEEDS
    rng(SEEDS(s));
    fprintf('[%s] Seed %d/%d (seed=%d)...\n', datetime('now','Format','HH:mm:ss'), s, N_SEEDS, SEEDS(s));
    
    soh_pred_all = zeros(height(T_all), 1);
    
    for g = 1:n_groups
        grp = u_groups{g};
        te_mask = strcmp(T_all.group_id, grp);
        tr_mask = ~strcmp(grp_tr_pool, grp);
        
        rf = TreeBagger(80, X_tr_pool(tr_mask, :), Y_tr_pool(tr_mask), ...
            'Method', 'regression', 'MinLeafSize', 5, 'OOBPrediction', 'off');
        soh_pred_all(te_mask) = predict(rf, X_soh(te_mask, :));
    end
    
    % Conformal margin across pre-EOL points
    abs_resids = abs(Y_soh(is_pre_eol) - soh_pred_all(is_pre_eol));
    q_margin_80 = prctile(abs_resids, 80);
    
    % Evaluate per-cell
    for c = 1:n_cells
        cid = u_cells{c};
        c_mask = strcmp(T_all.cell_name, cid);
        idx_m = find(strcmp(T_master_all.cell_id, cid));
        eol_c = T_master_all.eol_cycle_80pct(idx_m);
        
        cycs = T_all.cycle(c_mask);
        y_s  = Y_soh(c_mask);
        p_s  = soh_pred_all(c_mask);
        
        mae_s  = mean(abs(y_s - p_s));
        rmse_s = sqrt(mean((y_s - p_s).^2));
        cov_80 = mean(abs(y_s - p_s) <= q_margin_80) * 100;
        
        op_mask = (cycs <= eol_c);
        cycs_op = cycs(op_mask);
        y_rul   = eol_c - cycs_op;
        p_rul   = NaN(numel(cycs_op), 1);
        
        for j = 1:numel(cycs_op)
            k_cyc = cycs_op(j);
            if k_cyc < 10, continue; end
            
            hist_cycs = cycs(1:j);
            hist_soh  = p_s(1:j);
            
            fade_hist = max(0, 100 - hist_soh);
            A_mat = [sqrt(hist_cycs), hist_cycs];
            c_coeffs = lsqnonneg(A_mat, fade_hist);
            
            if sum(c_coeffs) < 1e-6
                c_coeffs = [0.1; 0.01];
            end
            
            c1 = c_coeffs(1);
            c2 = c_coeffs(2);
            if c2 > 1e-6
                u_sol = (-c1 + sqrt(c1^2 + 4 * c2 * 20)) / (2 * c2);
                n_eol_pred = u_sol^2;
            elseif c1 > 1e-6
                u_sol = 20 / c1;
                n_eol_pred = u_sol^2;
            else
                n_eol_pred = 500;
            end
            
            n_eol_pred = max(k_cyc, min(1500, n_eol_pred));
            p_rul(j) = n_eol_pred - k_cyc;
        end
        
        valid = ~isnan(p_rul);
        if sum(valid) > 0
            mae_r = mean(abs(y_rul(valid) - p_rul(valid)));
            rel_r = (mae_r / eol_c) * 100;
            
            v_cycs = cycs_op(valid);
            v_y    = y_rul(valid);
            v_p    = p_rul(valid);
            
            st1 = v_cycs <= eol_c / 3;
            st2 = v_cycs > eol_c / 3 & v_cycs <= 2 * eol_c / 3;
            st3 = v_cycs > 2 * eol_c / 3;
            
            st1_m = NaN; if sum(st1) > 0, st1_m = mean(abs(v_y(st1) - v_p(st1))); end
            st2_m = NaN; if sum(st2) > 0, st2_m = mean(abs(v_y(st2) - v_p(st2))); end
            st3_m = NaN; if sum(st3) > 0, st3_m = mean(abs(v_y(st3) - v_p(st3))); end
        else
            mae_r = NaN; rel_r = NaN; st1_m = NaN; st2_m = NaN; st3_m = NaN;
        end
        
        v2_master_res(s, c, :) = [mae_s, rmse_s, mae_r, rel_r, st1_m, st2_m, st3_m, cov_80];
    end
end

fprintf('[%s] Retraining complete. Assembling unified master table...\n', datetime('now','Format','HH:mm:ss'));

sum_rows = cell(n_cells, 1);
for c = 1:n_cells
    cid   = u_cells{c};
    idx_m = find(strcmp(T_master_all.cell_id, cid));
    src   = T_master_all.source{idx_m};
    temp  = T_master_all.temperature_C(idx_m);
    eol_c = T_master_all.eol_cycle_80pct(idx_m);
    grp   = T_master_all.group_id{idx_m};
    
    mu_mae_s  = mean(v2_master_res(:, c, 1), 'omitnan');
    sd_mae_s  = std(v2_master_res(:, c, 1), 'omitnan');
    mu_rmse_s = mean(v2_master_res(:, c, 2), 'omitnan');
    
    mu_mae_r  = mean(v2_master_res(:, c, 3), 'omitnan');
    sd_mae_r  = std(v2_master_res(:, c, 3), 'omitnan');
    mu_rel_r  = mean(v2_master_res(:, c, 4), 'omitnan');
    
    mu_st1 = mean(v2_master_res(:, c, 5), 'omitnan');
    mu_st2 = mean(v2_master_res(:, c, 6), 'omitnan');
    mu_st3 = mean(v2_master_res(:, c, 7), 'omitnan');
    mu_cov = mean(v2_master_res(:, c, 8), 'omitnan');
    
    sum_rows{c} = {string(cid), string(src), temp, eol_c, string(grp), ...
        mu_mae_s, sd_mae_s, mu_rmse_s, mu_mae_r, sd_mae_r, mu_rel_r, mu_st1, mu_st2, mu_st3, mu_cov};
end

colnames = {'cell_id','source','temperature_C','eol_cycle','group_id', ...
    'SOH_MAE','SOH_MAE_sd','SOH_RMSE','Traj_RUL_MAE','Traj_RUL_MAE_sd','Traj_RUL_RelErr_pct', ...
    'Stage1_MAE','Stage2_MAE','Stage3_MAE','Conformal_80_Coverage_pct'};

T_master_summary = cell2table(vertcat(sum_rows{:}), 'VariableNames', colnames);

% Display performance by temperature band
fprintf('\n========================================================================================\n');
fprintf('PERFORMANCE BY TEMPERATURE BAND ACROSS ALL 69 PURE NMC CELLS (10 Seeds, Grouped LOCO)\n');
fprintf('========================================================================================\n');
temps = [0, 10, 15, 25, 35, 40];
for t = temps
    sub = T_master_summary(T_master_summary.temperature_C == t, :);
    if height(sub) > 0
        fprintf('Temp %2d°C (%2d cells): Median SOH MAE = %5.2f%% | Median RUL MAE = %5.1f cyc | Median RelErr = %4.1f%%\n', ...
            t, height(sub), median(sub.SOH_MAE), median(sub.Traj_RUL_MAE), median(sub.Traj_RUL_RelErr_pct));
    end
end

% Display Target Cell performance (Cell 1, Cell 2, Cell 3, Cell 4 equivalents in KIT)
fprintf('\n========================================================================================\n');
fprintf('TARGET CONDITIONS BENCHMARK (Cell 1: 40°C, Cell 2: 25°C, Cell 3: 0°C, Cell 4: 25°C Fast)\n');
fprintf('========================================================================================\n');
target_params = {'KIT_P054', 'KIT_P042', 'KIT_P020', 'KIT_P044'};
for tp = target_params
    sub = T_master_summary(contains(T_master_summary.cell_id, tp{1}), :);
    disp(sub(:, {'cell_id', 'temperature_C', 'eol_cycle', 'SOH_MAE', 'Traj_RUL_MAE', 'Traj_RUL_RelErr_pct', 'Stage3_MAE'}));
end

% Overall 69 cells summary
fprintf('\n========================================================================================\n');
fprintf('OVERALL 69 PURE NMC CELLS SUMMARY\n');
fprintf('========================================================================================\n');
fprintf('SOH MAE:         Median = %.2f%%, IQR = %.2f%% [Min: %.2f%%, Max: %.2f%%]\n', ...
    median(T_master_summary.SOH_MAE), iqr(T_master_summary.SOH_MAE), min(T_master_summary.SOH_MAE), max(T_master_summary.SOH_MAE));
fprintf('Traj RUL MAE:    Median = %.1f cycles, IQR = %.1f cycles\n', ...
    median(T_master_summary.Traj_RUL_MAE), iqr(T_master_summary.Traj_RUL_MAE));
fprintf('Traj RUL RelErr: Median = %.1f%%\n', median(T_master_summary.Traj_RUL_RelErr_pct));
fprintf('Conformal Cov:   Mean = %.1f%% (Target: 80.0%%)\n', mean(T_master_summary.Conformal_80_Coverage_pct));

% Save final outputs
writetable(T_master_summary, fullfile(res_dir, 'v2_unified_pure_nmc_summary.csv'));
save(fullfile(res_dir, 'v2_unified_pure_nmc_results.mat'), 'T_master_summary', 'v2_master_res', 'SEEDS', 'u_cells', 'u_groups');
fprintf('Saved final summary: %s\n', fullfile(res_dir, 'v2_unified_pure_nmc_summary.csv'));
