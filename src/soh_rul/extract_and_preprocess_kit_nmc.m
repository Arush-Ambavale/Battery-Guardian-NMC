%% extract_and_preprocess_kit_nmc.m
% =========================================================================
% Processes the 48 extracted full-cycling (0-100% SoC) KIT NMC cells
% covering 0°C, 10°C, 25°C, and 40°C across 1/3C, 1C, and 1.67C rates.
% Combines them with the 21 Sandia NMC cells into a unified pure NMC corpus.
% =========================================================================

clearvars; clc;
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
data_dir  = fullfile(repo_root, 'data');

eoc_out_dir = fullfile(data_dir, 'kit_extracted_eoc');
pls_out_dir = fullfile(data_dir, 'kit_extracted_pls');

eoc_files = dir(fullfile(eoc_out_dir, '*.csv'));
fprintf('Found %d extracted EOC files in %s\n', numel(eoc_files), eoc_out_dir);

temp_map = containers.Map({17,18,19,20, 29,30,31,32, 41,42,43,44, 53,54,55,56}, ...
    {0,0,0,0, 10,10,10,10, 25,25,25,25, 40,40,40,40});

rate_map = containers.Map({17,18,19,20, 29,30,31,32, 41,42,43,44, 53,54,55,56}, ...
    {'1/3C_1/3C','1/3C_1C','1C_1C','1.67C_1C', ...
     '1/3C_1/3C','1/3C_1C','1C_1C','1.67C_1C', ...
     '1/3C_1/3C','1/3C_1C','1C_1C','1.67C_1C', ...
     '1/3C_1/3C','1/3C_1C','1C_1C','1.67C_1C'});

all_cell_rows  = {};
cell_meta_rows = {};

fprintf('[%s] Parsing cycle and pulse resistance data...\n', datetime('now','Format','HH:mm:ss'));

for f = 1:numel(eoc_files)
    eoc_name = eoc_files(f).name;
    pls_name = strrep(eoc_name, 'cell_eocv2', 'cell_plsv2');
    
    eoc_path = fullfile(eoc_out_dir, eoc_name);
    pls_path = fullfile(pls_out_dir, pls_name);
    
    if ~exist(pls_path, 'file'), continue; end
    
    tokens = regexp(eoc_name, 'P(\d{3})_(\d+)_S(\d+)_C(\d+)', 'tokens');
    if isempty(tokens), continue; end
    
    pid      = str2double(tokens{1}{1});
    cell_idx = str2double(tokens{1}{2});
    slave_id = str2double(tokens{1}{3});
    cell_id  = str2double(tokens{1}{4});
    
    if ~isKey(temp_map, pid), continue; end
    temp_val = temp_map(pid);
    rate_val = rate_map(pid);
    
    cell_tag = sprintf('KIT_P%03d_Cell%d_S%02d_C%02d', pid, cell_idx, slave_id, cell_id);
    grp_tag  = sprintf('KIT_P%03d_%dC_%s', pid, temp_val, rate_val);
    
    opts_eoc = detectImportOptions(eoc_path, 'Delimiter', ';');
    opts_pls = detectImportOptions(pls_path, 'Delimiter', ';');
    opts_eoc.VariableNamingRule = 'preserve';
    opts_pls.VariableNamingRule = 'preserve';
    
    teoc = readtable(eoc_path, opts_eoc);
    tpls = readtable(pls_path, opts_pls);
    
    if isempty(teoc) || isempty(tpls), continue; end
    if ~ismember('soh_cap', teoc.Properties.VariableNames) || ~ismember('cap_aged_est_Ah', teoc.Properties.VariableNames)
        continue;
    end
    
    % Interpolate PLS resistance
    [u_pls_time, idx_u] = unique(tpls.timestamp_s);
    r_10ms_u = tpls.r_ref_10ms_mOhm(idx_u) / 1000;
    
    valid_eoc = teoc(~isnan(teoc.soh_cap) & ~isnan(teoc.cap_aged_est_Ah), :);
    u_cycles  = unique(valid_eoc.num_cycles_op);
    if isempty(u_cycles), continue; end
    
    c0 = valid_eoc.cap_aged_est_Ah(1);
    if c0 < 1.0, continue; end
    
    cell_cycs = [];
    soh_norm_arr = [];
    cap_arr = [];
    qchg_arr = [];
    chg_time_arr = [];
    ir_arr = [];
    tavg_arr = [];
    tmax_arr = [];
    tmin_arr = [];
    
    for k = 1:numel(u_cycles)
        c_num = u_cycles(k);
        c_rows = valid_eoc(valid_eoc.num_cycles_op == c_num, :);
        
        t_sample = c_rows.timestamp_s(end);
        re = interp1(u_pls_time, r_10ms_u, t_sample, 'linear', 'extrap');
        re = max(0.005, min(0.5, re));
        
        cap_val = c_rows.cap_aged_est_Ah(end);
        soh_phys = (cap_val / c0) * 100;
        
        chg_row = c_rows(c_rows.cyc_charged == 1, :);
        if ~isempty(chg_row)
            q_chg = max(chg_row.delta_q_chg_Ah);
            t_chg = max(chg_row.cyc_duration_s);
        else
            q_chg = cap_val;
            t_chg = 3600;
        end
        
        all_t = [c_rows.t_start_degC; c_rows.t_end_degC];
        all_t = all_t(~isnan(all_t));
        if isempty(all_t)
            all_t = temp_val;
        end
        
        cell_cycs(end+1, 1)    = c_num;
        soh_norm_arr(end+1, 1) = soh_phys;
        cap_arr(end+1, 1)      = cap_val;
        qchg_arr(end+1, 1)     = q_chg;
        chg_time_arr(end+1, 1) = t_chg;
        ir_arr(end+1, 1)       = re;
        tavg_arr(end+1, 1)     = mean(all_t);
        tmax_arr(end+1, 1)     = max(all_t);
        tmin_arr(end+1, 1)     = min(all_t);
    end
    
    idx_80 = find(soh_norm_arr <= 80, 1, 'first');
    if isempty(idx_80)
        eol_c = cell_cycs(end);
    else
        eol_c = cell_cycs(idx_80);
    end
    
    rul_arr = max(0, eol_c - cell_cycs);
    nom_ah = 3.0;
    
    for k = 1:numel(cell_cycs)
        all_cell_rows{end+1, 1} = {string(cell_tag), string(grp_tag), "KIT Lab (LG HG2)", ...
            nom_ah, cell_cycs(k), soh_norm_arr(k), cap_arr(k), qchg_arr(k), ...
            ir_arr(k), tavg_arr(k), tmax_arr(k), tmin_arr(k), chg_time_arr(k), rul_arr(k)};
    end
    
    cell_meta_rows{end+1, 1} = {string(cell_tag), string(grp_tag), "KIT Lab (LG HG2)", ...
        nom_ah, c0, temp_val, string(rate_val), cell_cycs(end), eol_c};
    
    fprintf('  Processed %-30s | Cycles: %4d | EOL: %4d | Temp: %2d°C\n', ...
        cell_tag, cell_cycs(end), eol_c, temp_val);
end

fprintf('[%s] Finished processing %d KIT cells.\n', datetime('now','Format','HH:mm:ss'), numel(cell_meta_rows));

colnames_data = {'cell_name','group_id','source','nominal_Ah','cycle','SOH_norm', ...
    'Capacity','QCharge','IR','Tavg','Tmax','Tmin','chargetime','RUL_true'};
T_kit = cell2table(vertcat(all_cell_rows{:}), 'VariableNames', colnames_data);

colnames_meta = {'cell_id','group_id','source','nominal_Ah','start_capacity_Ah', ...
    'temperature_C','crate_desc','total_cycles','eol_cycle_80pct'};
T_kit_meta = cell2table(vertcat(cell_meta_rows{:}), 'VariableNames', colnames_meta);

% Save extracted KIT dataset
save(fullfile(data_dir, 'kit_extracted_pure_nmc.mat'), 'T_kit', 'T_kit_meta');
fprintf('Saved KIT extracted data: %s (%d rows)\n', fullfile(data_dir, 'kit_extracted_pure_nmc.mat'), height(T_kit));
