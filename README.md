# Battery Guardian — Pure-NMC State Estimation & Diagnostics (SOC, SOH, RUL, Faults)

End-to-end **NMC/Graphite** lithium-ion battery intelligence pipeline spanning hardware telemetry acquisition (**Arduino Uno + INA219 + NTC thermistor**), zero-shot **1D-CNN-LSTM** State of Charge (SOC) estimation, anti-leakage **Pure-NMC** State of Health (SOH) & Remaining Useful Life (RUL) prognostics across **69 commercial 18650 cells (57,899 cycles)**, and module-level Random Forest fault inference.

---

## Repository Structure

```text
Battery-Guardian-NMC/
├── docs/
│   ├── Pure_NMC_SOH_RUL_Comprehensive_Technical_Report_Formatted.pdf
│   ├── SOC_LSTM_Dataset4_Exam_Report.pdf
│   └── comprehensive_methodology_and_results_guide.md
├── hardware/
│   └── arduino_ina219_ntc_logger/
│       └── FirstVersionCheck.ino               # Arduino Uno + INA219 + NTC logger firmware
├── models/
│   ├── soc_lstm_model.keras                    # Pretrained 1D-CNN-LSTM SOC estimator
│   ├── soc_model.mat                           # Legacy MATLAB LSBoost SOC model
│   ├── soh_rf_model.mat / soh_liion_model.mat  # Zero-shot baseline models (Severson LFP / NASA LCO)
│   ├── rul_rf_model.mat / rul_liion_model.mat  # Zero-shot baseline RUL models
│   └── fault_rf_model.mat                      # 3-tier Pack Fault RF classifiers
├── data/
│   ├── Final_Dataset_4.xlsx                    # Hardware 18650 NMC discharge dataset
│   ├── kit_extracted_pure_nmc.mat              # 48 KIT LG INR18650-HG2 cells (0°C–40°C)
│   ├── clean_unified_preprocessed.mat          # Harmonized Sandia National Labs NMC cells
│   └── fault_check/                            # Preprocessed 4-cell NMC fault inference inputs & outputs
├── src/
│   ├── soc/
│   │   ├── run_soc_lstm_on_Dataset4.py         # Segment B 10 Hz resampling & CNN-LSTM inference
│   │   └── process_dataset4_v2.py              # Raw CoolTerm serial log parser & Z-score cleaner
│   ├── soh_rul/
│   │   ├── extract_kit.ps1                     # KIT raw archive extractor
│   │   ├── extract_and_preprocess_kit_nmc.m    # Extracts 48 pure-NMC KIT cells
│   │   ├── merge_and_retrain_v2_pure_nmc.m     # 69-cell SOH Bagged Ensemble (10-seed Grouped LOCO)
│   │   ├── retrain_v2_log_rate_and_slopes.m    # Log-RUL + 15-cycle slope + ΔIR% (10-seed Grouped LOCO)
│   │   └── generate_v2_publication_graphs.m    # Generates SOH, RUL, parity & thermal envelope plots
│   └── fault_detection/
│       ├── preprocess_nmc_cells_for_rf.m       # Aligns 4 NMC cells into 22-feature pack format
│       └── run_fault_rf_on_nmc.m               # Runs fault_rf_model.mat on NMC snapshots
├── results/
│   ├── soc/
│   │   ├── dataset4_segmentB_reference_vs_lstm_raw.png
│   │   └── dataset4_segmentB_soc_comparison.png
│   └── soh_rul/
│       ├── v2_unified_pure_nmc_summary.csv
│       ├── v2_unified_pure_nmc_results.mat
│       ├── v2_log_rul_slope_summary.csv
│       ├── v2_log_rul_slope_results.mat
│       └── graphs/                             # Figures 1–5 (SOH, RUL, parity, thermal, evolution)
├── requirements.txt
└── .gitignore
```

---

## Core Modules & Results Summary

### 1. Instantaneous SOC Estimation (`src/soc/`)
* **Hardware Setup (`hardware/arduino_ina219_ntc_logger/FirstVersionCheck.ino`)**: Arduino Uno, INA219 ($I^2\text{C}$ at `0x40`), 5V relay (`D9`), $10\ \Omega / 10\text{ W}$ load resistor, cell NTC (`A1`), and ambient NTC (`A2`) logging a single 18650 NMC cell at ~1 Hz.
* **Preprocessing & Inference (`src/soc/run_soc_lstm_on_Dataset4.py`)**:
  * Selects post-contact-change **Segment B** (8,263 valid measured rows), splits around a ~2.11 s gap into two continuous blocks, converts discharge current to the negative convention, and linearly interpolates onto a $10\text{ Hz}$ grid ($83,350$ rows $\rightarrow 83,290$ rolling $30 \times 3$ windows).
  * Runs zero-shot inference with `models/soc_lstm_model.keras` (pretrained on TU Berlin LG INR 21700 M50LT drive cycles).
* **Dataset 4 Segment B Performance (vs. 2.0 Ah Coulomb-count reference)**:
  * **Raw-Voltage CNN-LSTM**: **MAE = 2.56 pp**, **RMSE = 2.95 pp**, **$R^2 = 0.894$**, Bias = $+0.14\text{ pp}$.

### 2. Pure-NMC SOH & RUL Prognostics (`src/soh_rul/`)
* **Curated Pure-NMC Corpus**: **69 cells, 57,899 cycles** combining 48 KIT LG INR18650-HG2 cells ($0^\circ\text{C}, 10^\circ\text{C}, 25^\circ\text{C}, 40^\circ\text{C}$) and 21 Sandia National Laboratories NMC cells ($15^\circ\text{C}, 25^\circ\text{C}, 35^\circ\text{C}$). Blended NMC-LCO HNEI cells ($+15.7\%$ offset) were excluded.
* **Anti-Leakage Feature Protocol (Set B)**: Purges capacity-derived leakage proxies (`capacity_fade`, `delta_Capacity`, `delta_QD`, `nominal_Ah`, and `raw_cycle_number` for RUL) in favor of deployable BMS observables (`qchg_norm`, `IR`, `delta_ir_pct`, trailing 15-cycle SOH `slope_15`, thermal stats, and `chargetime`).
* **Validation**: Strict **10-seed Grouped Leave-One-Condition-Out (LOCO)** holding out entire temperature/C-rate condition groups.
* **Target-Cell Benchmarks**:
  * **SOH (80-Tree Bagged Ensemble)**: **1.86%–10.29% MAE** across target cells (`KIT_P044` 25°C fast charge: **1.86% MAE**; `KIT_P054` 40°C deep aging: **5.55% MAE**).
  * **RUL (`log(RUL + 1)` + 15-cycle slope + $\Delta\text{IR}\%$)**: Compressed $0^\circ\text{C}$ fast-charge plating error (`KIT_P020`, 40-cycle EOL) from **307.8% down to 39.6%**, with Stage 3 retirement-window errors of **5.3–7.9 cycles** (`KIT_P044`: 5.3 cyc, `KIT_P020`: 7.9 cyc, `KIT_P042`: 8.0 cyc).

---

## How to Run

### Python (SOC Pipeline)
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run Segment B preprocessing + zero-shot CNN-LSTM inference:
python src/soc/run_soc_lstm_on_Dataset4.py
```

### MATLAB (SOH, RUL & Figures)
Requires MATLAB with the **Statistics and Machine Learning Toolbox**. From the repository root or inside MATLAB:
```matlab
% 1. SOH Grouped LOCO Benchmark (69 Pure-NMC cells, 10 seeds)
run('src/soh_rul/merge_and_retrain_v2_pure_nmc.m')

% 2. Log-RUL + Dynamic Slope Benchmark (10-seed Grouped LOCO)
run('src/soh_rul/retrain_v2_log_rate_and_slopes.m')

% 3. Regenerate Publication Graphs (Figures 1–5)
run('src/soh_rul/generate_v2_publication_graphs.m')

% 4. Run Pack Fault Classifier Inference on NMC Snapshots
run('src/fault_detection/run_fault_rf_on_nmc.m')
```

---

## Documentation
* [Pure NMC SOH & RUL Technical Report](docs/Pure_NMC_SOH_RUL_Comprehensive_Technical_Report_Formatted.pdf)
* [SOC LSTM Dataset 4 Evaluation Report](docs/SOC_LSTM_Dataset4_Exam_Report.pdf)
* [Methodology & Results Guide](docs/comprehensive_methodology_and_results_guide.md)
