%% run_fault_rf_on_nmc.m
% Runs fault_rf_model.mat (fault type / fault module / severity random forests)
% on the features produced by preprocess_nmc_cells_for_rf.m.
%
% Run preprocess_nmc_cells_for_rf.m FIRST.
% Output: rf_predictions.csv  (+ console summary and a figure)
%
% NOTE: the NMC dataset has no fault labels, so this reports predicted classes and
% confidences only - there is no accuracy to compute.

clear; clc; close all;

%% ------------------------- CONFIG --------------------------------------
repo_root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
modelFile = fullfile(repo_root, 'models', 'fault_rf_model.mat');
inFile    = fullfile(repo_root, 'data', 'fault_check', 'rf_input_features.mat');
outCsv    = fullfile(repo_root, 'data', 'fault_check', 'rf_predictions.csv');
%% -----------------------------------------------------------------------

M = load(modelFile);   % fault_metadata, fault_type_model, fault_module_model, fault_severity_model
I = load(inFile);      % Xinput, featureTbl, meta, featureCols

featureCols = cellstr(string(M.fault_metadata.feature_cols));

%% 1) Input verification
assert(isequal(I.featureCols(:), featureCols(:)), ...
    'Feature names/order in %s do not match the model''s feature_cols.', inFile);
X = I.Xinput;
assert(size(X,2) == numel(featureCols), 'Expected %d columns, got %d.', numel(featureCols), size(X,2));
assert(~any(isnan(X(:))) && ~any(isinf(X(:))), 'Input contains NaN/Inf.');
fprintf('Input OK: %d snapshots x %d features (order matches model).\n', size(X,1), size(X,2));

%% 2) Compare input ranges with the ranges the model was trained on
try
    Xtr = M.fault_type_model.X;                 % training predictors stored in the ensemble
    lo = min(Xtr,[],1);  hi = max(Xtr,[],1);
    pctOut = mean(X < lo | X > hi, 1) * 100;
    fprintf('\nFeatures outside the training range (%% of rows):\n');
    for j = 1:numel(featureCols)
        if pctOut(j) > 0
            fprintf('  %-18s %6.1f %%   input [%8.3f, %8.3f]   trained [%8.3f, %8.3f]\n', ...
                featureCols{j}, pctOut(j), min(X(:,j)), max(X(:,j)), lo(j), hi(j));
        end
    end
    if all(pctOut == 0), fprintf('  none - all features inside the training range.\n'); end
catch
    fprintf('\n(Could not read training data from the model; skipping range check.)\n');
end

%% 3) Predict with the three models
[typeLbl, typeSc] = rfPredict(M.fault_type_model,     X);
[modLbl,  modSc ] = rfPredict(M.fault_module_model,   X);
[sevLbl,  sevSc ] = rfPredict(M.fault_severity_model, X);

preds = table(typeLbl, max(typeSc,[],2), modLbl, max(modSc,[],2), sevLbl, max(sevSc,[],2), ...
    'VariableNames', {'FaultType','TypeConf','FaultModule','ModuleConf','Severity','SeverityConf'});

results = [I.meta, preds, I.featureTbl];
writetable(results, outCsv);
fprintf('\nSaved predictions for %d snapshots -> %s\n', height(results), outCsv);

%% 4) Summary
printDist('Fault type',   typeLbl);
printDist('Fault module', modLbl);
printDist('Severity',     sevLbl);
fprintf('\nMean confidence  type %.2f | module %.2f | severity %.2f\n', ...
    mean(preds.TypeConf), mean(preds.ModuleConf), mean(preds.SeverityConf));

%% 5) Plot predictions against cycle index
figure('Name','RF predictions on NMC cells','Color','w');
labels = {typeLbl, modLbl, sevLbl};
titles = {'Fault type','Fault module','Severity'};
for k = 1:3
    subplot(3,1,k);
    [u,~,g] = unique(labels{k});
    plot(I.meta.CycleIdx, g, '.', 'MarkerSize', 12);
    yticks(1:numel(u));  yticklabels(u);  ylim([0.5 numel(u)+0.5]);
    ylabel(titles{k});  grid on;
    if k == 3, xlabel('Aligned cycle index (k-th end-of-charge)'); end
end

%% ------------------------- LOCAL FUNCTIONS ------------------------------
function [lbl, sc] = rfPredict(mdl, X)
    try
        [lbl, sc] = predict(mdl, X);
    catch
        % fallback if the model was trained on a table
        [lbl, sc] = predict(mdl, array2table(X, 'VariableNames', mdl.PredictorNames));
    end
    lbl = string(lbl);
end

function printDist(name, lbl)
    [u,~,j] = unique(lbl);
    c = accumarray(j,1);
    fprintf('\n%s distribution:\n', name);
    for i = 1:numel(u)
        fprintf('  %-22s %5d  (%5.1f %%)\n', u(i), c(i), 100*c(i)/numel(lbl));
    end
end
