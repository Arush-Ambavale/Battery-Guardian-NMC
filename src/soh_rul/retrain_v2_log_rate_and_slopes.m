%% retrain_v2_log_rate_and_slopes.m
% =========================================================================
% HIGH-IMPACT FIX FOR RUL SPREAD (40 vs 796 CYCLES)
% 1. Target: y = log(RUL + 1) to eliminate MSE bias toward long-lived cells.
% 2. Dynamic Features: 15-cycle local SOH fade slope + delta_IR percentage jump.
% 3. Evaluated under strict Grouped LOCO across all 69 Pure NMC cells.
% =========================================================================

clearvars; clc;
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
data_dir  = fullfile(repo_root, 'data');
res_dir   = fullfile(repo_root, 'results', 'soh_rul');
if ~exist(res_dir, 'dir'), mkdir(res_dir); end

fprintf('[%s] Loading extracted KIT + Sandia NMC master data...\n', datetime('now','Format','HH:mm:ss'));
load(fullfile(data_dir, 'kit_extracted_pure_nmc.mat'), 'T_kit', 'T_kit_meta');
load(fullfile(data_dir, 'clean_unified_preprocessed.mat'), 'T_ext', 'T_master');

snl_mask = ismember(T_ext.source, {'SNL', 'Sandia National Labs'});
T_snl = T_ext(snl_mask, :);
T_snl.source = repmat("Sandia National Labs", height(T_snl), 1);

snl_m_mask = ismember(T_master.source, {'SNL', 'Sandia National Labs'});
T_snl_meta = T_master(snl_m_mask, :);

common_cols = {'cell_name','group_id','source','nominal_Ah','cycle','SOH_norm', ...
    'QCharge','IR','Tavg','Tmax','Tmin','chargetime','RUL_true'};

T_all = [T_snl(:, common_cols); T_kit(:, common_cols)];

meta_cols = {'cell_id','group_id','source','nominal_Ah','start_capacity_Ah', ...
    'temperature_C','total_cycles','eol_cycle_80pct'};
T_kit_meta_sub = table(T_kit_meta.cell_id, T_kit_meta.group_id, T_kit_meta.source, ...
    T_kit_meta.nominal_Ah, T_kit_meta.start_capacity_Ah, T_kit_meta.temperature_C, ...
    T_kit_meta.total_cycles, T_kit_meta.eol_cycle_80pct, 'VariableNames', meta_cols);
T_master_all = [T_snl_meta(:, meta_cols); T_kit_meta_sub];

% -------------------------------------------------------------------------
% Compute Dynamic Features: Local SOH Slope (last 15 cycles) & Delta IR (%)
% -------------------------------------------------------------------------
fprintf('[%s] Computing dynamic 15-cycle slope and delta-IR features...\n', datetime('now','Format','HH:mm:ss'));

u_cells = unique(T_all.cell_name);
n_cells = numel(u_cells);

slope_15 = zeros(height(T_all), 1);
delta_ir_pct = zeros(height(T_all), 1);

for c = 1:n_cells
    cid = u_cells{c};
    c_idx = find(strcmp(T_all.cell_name, cid));
    
    cell_cycs = T_all.cycle(c_idx);
    cell_soh  = T_all.SOH_norm(c_idx);
    cell_ir   = T_all.IR(c_idx);
    
    ir_0 = max(0.005, cell_ir(1));
    
    for i = 1:numel(c_idx)
        % Delta IR jump percentage relative to cycle 1
        delta_ir_pct(c_idx(i)) = ((cell_ir(i) - ir_0) / ir_0) * 100;
        
        % Local slope over last 15 cycles
        if i <= 3
            slope_15(c_idx(i)) = 0;
        else
            win_start = max(1, i - 14);
            x_w = cell_cycs(win_start:i);
            y_w = cell_soh(win_start:i);
            p = polyfit(x_w, y_w, 1);
            slope_15(c_idx(i)) = p(1); % negative value (% fade per cycle)
        end
    end
end

% Target variable: Log-RUL
log_rul = log(max(0, T_all.RUL_true) + 1);

% Strict Feature Matrix (incorporating dynamic slopes)
qchg_norm = T_all.QCharge ./ T_all.nominal_Ah;
X_rul_dynamic = [T_all.SOH_norm, qchg_norm, T_all.IR, delta_ir_pct, slope_15, ...
    T_all.Tavg, T_all.Tmax, T_all.Tmin, T_all.chargetime];

% Filter training pairs to operational cycles (SOH >= 80%)
cell_eol_map = containers.Map(T_master_all.cell_id, T_master_all.eol_cycle_80pct);
is_pre_eol = false(height(T_all), 1);
for i = 1:height(T_all)
    cid = T_all.cell_name{i};
    is_pre_eol(i) = (T_all.cycle(i) <= cell_eol_map(cid));
end

X_tr_pool = X_rul_dynamic(is_pre_eol, :);
Y_tr_pool = log_rul(is_pre_eol);
grp_tr_pool = T_all.group_id(is_pre_eol);

u_groups = unique(T_all.group_id);
n_groups = numel(u_groups);

SEEDS   = [42, 7, 13, 99, 123, 256, 512, 1024, 2048, 31415];
N_SEEDS = numel(SEEDS);

log_rul_res = NaN(N_SEEDS, n_cells, 6);

fprintf('[%s] Starting 10-seed Grouped LOCO on Log-RUL + Slope features...\n', datetime('now','Format','HH:mm:ss'));

for s = 1:N_SEEDS
    rng(SEEDS(s));
    fprintf('[%s] Seed %d/%d (seed=%d)...\n', datetime('now','Format','HH:mm:ss'), s, N_SEEDS, SEEDS(s));
    
    pred_log_rul = zeros(height(T_all), 1);
    
    for g = 1:n_groups
        grp = u_groups{g};
        te_mask = strcmp(T_all.group_id, grp);
        tr_mask = ~strcmp(grp_tr_pool, grp);
        
        rf = TreeBagger(80, X_tr_pool(tr_mask, :), Y_tr_pool(tr_mask), ...
            'Method', 'regression', 'MinLeafSize', 5, 'OOBPrediction', 'off');
        pred_log_rul(te_mask) = predict(rf, X_rul_dynamic(te_mask, :));
    end
    
    % Invert log transformation back to cycle domain: RUL = exp(log_RUL) - 1
    pred_cycles = max(0, exp(pred_log_rul) - 1);
    
    for c = 1:n_cells
        cid = u_cells{c};
        c_mask = strcmp(T_all.cell_name, cid);
        idx_m = find(strcmp(T_master_all.cell_id, cid));
        eol_c = T_master_all.eol_cycle_80pct(idx_m);
        
        op_mask = c_mask & (T_all.cycle <= eol_c);
        cycs = T_all.cycle(op_mask);
        y_r  = T_all.RUL_true(op_mask);
        p_r  = pred_cycles(op_mask);
        
        mae_r = mean(abs(y_r - p_r));
        rel_r = (mae_r / eol_c) * 100;
        
        st1 = cycs <= eol_c / 3;
        st2 = cycs > eol_c / 3 & cycs <= 2 * eol_c / 3;
        st3 = cycs > 2 * eol_c / 3;
        
        st1_m = NaN; if sum(st1) > 0, st1_m = mean(abs(y_r(st1) - p_r(st1))); end
        st2_m = NaN; if sum(st2) > 0, st2_m = mean(abs(y_r(st2) - p_r(st2))); end
        st3_m = NaN; if sum(st3) > 0, st3_m = mean(abs(y_r(st3) - p_r(st3))); end
        
        log_rul_res(s, c, :) = [mae_r, rel_r, st1_m, st2_m, st3_m, p_r(end)];
    end
end

fprintf('[%s] Evaluation complete. Assembling Log-RUL + Slope results...\n', datetime('now','Format','HH:mm:ss'));

sum_rows = cell(n_cells, 1);
for c = 1:n_cells
    cid   = u_cells{c};
    idx_m = find(strcmp(T_master_all.cell_id, cid));
    src   = T_master_all.source{idx_m};
    temp  = T_master_all.temperature_C(idx_m);
    eol_c = T_master_all.eol_cycle_80pct(idx_m);
    grp   = T_master_all.group_id{idx_m};
    
    mu_mae = mean(log_rul_res(:, c, 1), 'omitnan');
    sd_mae = std(log_rul_res(:, c, 1), 'omitnan');
    mu_rel = mean(log_rul_res(:, c, 2), 'omitnan');
    mu_st1 = mean(log_rul_res(:, c, 3), 'omitnan');
    mu_st2 = mean(log_rul_res(:, c, 4), 'omitnan');
    mu_st3 = mean(log_rul_res(:, c, 5), 'omitnan');
    
    sum_rows{c} = {string(cid), string(src), temp, eol_c, string(grp), ...
        mu_mae, sd_mae, mu_rel, mu_st1, mu_st2, mu_st3};
end

colnames = {'cell_id','source','temperature_C','eol_cycle','group_id', ...
    'LogRUL_MAE','LogRUL_MAE_sd','LogRUL_RelErr_pct','Stage1_MAE','Stage2_MAE','Stage3_MAE'};
T_log_summary = cell2table(vertcat(sum_rows{:}), 'VariableNames', colnames);

fprintf('\n========================================================================================\n');
fprintf('LOG-RUL + DYNAMIC SLOPE BENCHMARK ON TARGET CONDITIONS (10 Seeds, Grouped LOCO)\n');
fprintf('========================================================================================\n');
target_params = {'KIT_P054', 'KIT_P042', 'KIT_P020', 'KIT_P044'};
for tp = target_params
    sub = T_log_summary(contains(T_log_summary.cell_id, tp{1}), :);
    disp(sub(:, {'cell_id', 'temperature_C', 'eol_cycle', 'LogRUL_MAE', 'LogRUL_RelErr_pct', 'Stage3_MAE'}));
end

fprintf('\n========================================================================================\n');
fprintf('OVERALL 69 PURE NMC CELLS SUMMARY (Log-RUL + 15-Cycle Slope Model)\n');
fprintf('========================================================================================\n');
fprintf('Median RUL MAE:           %.1f cycles (IQR = %.1f cycles)\n', ...
    median(T_log_summary.LogRUL_MAE), iqr(T_log_summary.LogRUL_MAE));
fprintf('Median RUL Relative Err:  %.1f%%\n', median(T_log_summary.LogRUL_RelErr_pct));

writetable(T_log_summary, fullfile(res_dir, 'v2_log_rul_slope_summary.csv'));
save(fullfile(res_dir, 'v2_log_rul_slope_results.mat'), 'T_log_summary', 'log_rul_res', 'SEEDS', 'u_cells', 'u_groups');
fprintf('Saved summary to: %s\n', fullfile(res_dir, 'v2_log_rul_slope_summary.csv'));
