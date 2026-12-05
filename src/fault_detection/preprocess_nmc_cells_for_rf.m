%% preprocess_nmc_cells_for_rf.m
% Converts the 4-cell NMC dataset folder (cleanedFinal4/4_NMC_Cells) into the
% 22-feature "4-module pack" format that fault_rf_model.mat was trained on.
%
% Mapping used:
%   Cell1 -> M1, Cell2 -> M2, Cell3 -> M3, Cell4 -> M4
%   Source file per cell: *eocv*.csv  (one row per charge/discharge half-cycle)
%   Voltage     : ocv_est_end_V * N_SERIES          (cell V -> module V, volts)
%   SOC         : soc_est_end / 100, clipped 0..1   (percent -> fraction)
%   Temperature : t_end_degC + 273.15               (degC -> Kelvin)
%   Cells are aligned by cycle number (k-th end-of-charge of every cell).
%
% Output: rf_input_features.mat / .csv  (consumed by run_fault_rf_on_nmc.m)

clear; clc;

%% ------------------------- CONFIG --------------------------------------
repo_root   = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataRoot    = fullfile(repo_root, 'data', 'cleanedFinal4', '4_NMC_Cells');  % folder containing Cell1_*, Cell2_* ...
modelFile   = fullfile(repo_root, 'models', 'fault_rf_model.mat');
outMat      = fullfile(repo_root, 'data', 'fault_check', 'rf_input_features.mat');
outCsv      = fullfile(repo_root, 'data', 'fault_check', 'rf_input_features.csv');

N_SERIES    = 10;           % ASSUMPTION: training modules ~ 10 cells in series (41.2 V max ~ 10 x 4.12 V)
SNAPSHOT    = 'charge_end'; % 'charge_end' | 'discharge_end' | 'both'
MIN_CHG_SOC = 90;           % % - a valid end-of-charge row must finish above this SOC
MAX_DIS_SOC = 10;           % % - a valid end-of-discharge row must finish below this SOC
%% -----------------------------------------------------------------------

if ~isfolder(dataRoot)
    dataRoot = uigetdir(pwd, 'Select the 4_NMC_Cells folder');
    if isequal(dataRoot,0), error('No data folder selected.'); end
end

% Feature order comes from the model itself, so it can never drift
S0 = load(modelFile, 'fault_metadata');
featureCols = cellstr(string(S0.fault_metadata.feature_cols));
assert(numel(featureCols) == 22, 'Model expects %d features, script builds 22.', numel(featureCols));

% Find the 4 cell folders (sorted: Cell1..Cell4 -> M1..M4)
d = dir(fullfile(dataRoot, 'Cell*'));
d = d([d.isdir]);
[~, ord] = sort({d.name});
d = d(ord);
assert(numel(d) == 4, 'Expected 4 Cell* folders in %s, found %d.', dataRoot, numel(d));

switch SNAPSHOT
    case 'charge_end',    modes = {'charge_end'};
    case 'discharge_end', modes = {'discharge_end'};
    case 'both',          modes = {'charge_end','discharge_end'};
    otherwise, error('SNAPSHOT must be charge_end, discharge_end or both.');
end

Fall = [];  metaAll = table();

for m = 1:numel(modes)
    mode = modes{m};
    snaps = cell(1,4);
    for c = 1:4
        snaps{c} = loadCellSnapshots(fullfile(dataRoot, d(c).name), mode, MIN_CHG_SOC, MAX_DIS_SOC);
        fprintf('[%s] %-26s -> M%d : %4d valid snapshots\n', mode, d(c).name, c, height(snaps{c}));
    end

    % Align by cycle number: use the first nCommon snapshots of every cell
    nCommon = min(cellfun(@height, snaps));
    fprintf('[%s] aligned length = %d pack snapshots (shortest cell)\n', mode, nCommon);

    V = zeros(nCommon,4);  S = zeros(nCommon,4);  Tk = zeros(nCommon,4);
    for c = 1:4
        s = snaps{c}(1:nCommon, :);
        V(:,c)  = s.ocv_est_end_V * N_SERIES;               % V
        S(:,c)  = min(max(s.soc_est_end / 100, 0), 1);       % fraction
        Tk(:,c) = s.t_end_degC + 273.15;                     % K
    end

    % 22 features in exactly the training order
    F = [ V, S, Tk, ...                                      % M1..M4 Voltage / SOC / Temperature (12)
          sum(V,2), mean(Tk,2), ...                          % Pack_Voltage, Pack_Temperature
          std(V,0,2), min(V,[],2), max(abs(V - mean(V,2)),[],2), ...   % V_std, V_min, V_max_dev
          std(S,0,2), min(S,[],2), max(abs(S - mean(S,2)),[],2), ...   % SOC_std, SOC_min, SOC_max_dev
          mean(Tk,2), std(Tk,0,2) ];                         % T_mean, T_std
    assert(size(F,2) == 22);

    Fall = [Fall; F]; %#ok<AGROW>
    metaAll = [metaAll; table((1:nCommon)', repmat(string(mode),nCommon,1), ...
                       'VariableNames', {'CycleIdx','SnapshotType'})]; %#ok<AGROW>
end

% Drop any row with NaN/Inf
good = all(isfinite(Fall), 2);
if any(~good)
    fprintf('Dropping %d rows containing NaN/Inf.\n', sum(~good));
end
Xinput      = Fall(good,:);
meta        = metaAll(good,:);
featureTbl  = array2table(Xinput, 'VariableNames', featureCols);

save(outMat, 'Xinput', 'featureTbl', 'meta', 'featureCols', 'N_SERIES', 'SNAPSHOT');
writetable([meta featureTbl], outCsv);

fprintf('\nSaved %d x %d feature matrix -> %s and %s\n', size(Xinput,1), size(Xinput,2), outMat, outCsv);
disp(head([meta featureTbl], 5));

%% ------------------------- LOCAL FUNCTION -------------------------------
function sn = loadCellSnapshots(folder, mode, minChgSoc, maxDisSoc)
    f = dir(fullfile(folder, '*eocv*.csv'));
    assert(~isempty(f), 'No *eocv*.csv found in %s', folder);
    fp = fullfile(folder, f(1).name);

    % NOTE: files are SEMICOLON separated - reading with the default comma
    % delimiter gives a single giant column.
    opts = detectImportOptions(fp, 'Delimiter', ';');
    need = {'cyc_condition','cyc_charged','ocv_est_end_V','soc_est_end','t_end_degC'};
    opts.SelectedVariableNames = need;
    opts = setvartype(opts, need, 'double');
    T = readtable(fp, opts);

    isCyc = T.cyc_condition == 1;          % 1 = cyclic-aging half-cycles (0/2 = other/check-up steps)
    switch mode
        case 'charge_end'
            keep = isCyc & T.cyc_charged == 1 & T.soc_est_end >= minChgSoc;
        case 'discharge_end'
            keep = isCyc & T.cyc_charged == 0 & T.soc_est_end <= maxDisSoc;
    end
    sn = T(keep, :);
    sn = sn(all(isfinite(sn{:,{'ocv_est_end_V','soc_est_end','t_end_degC'}}), 2), :);
end
