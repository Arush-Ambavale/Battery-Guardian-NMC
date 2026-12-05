"""Preprocess Dataset 4 Segment B and optionally run the SOC CNN-LSTM.

Dataset 4 is sampled at about 1 Hz. Segment B is selected because it is the
clean, post-contact-change section. The script interpolates that segment to
10 Hz to match the model's expected input rate; interpolation does not create
new measurements. It also applies the previously discussed frozen blend
weights (raw=0.624, IR branch=0.376) when inference is enabled.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "data" / "Final_Dataset_4.xlsx"
DEFAULT_MODEL = REPO_ROOT / "models" / "soc_lstm_model.keras"
OUT_DIR = REPO_ROOT / "results" / "soc"
DEFAULT_PREPARED = OUT_DIR / "dataset4_segmentB_preprocessed_10Hz.csv"
DEFAULT_PREDICTIONS = OUT_DIR / "dataset4_segmentB_soc_predictions_10Hz.csv"
SEQ_LEN = 30
DT_S = 0.1
RAW_WEIGHT = 0.624
IR_WEIGHT = 1.0 - RAW_WEIGHT
CAPACITY_AH = 2.0
INITIAL_SOC_PCT = 87.44
NORM = {"V_min": 2.4, "V_max": 4.25, "I_min": -11.0, "I_max": 2.0,
        "T_min": 0.0, "T_max": 55.0}


def prepare(input_path: Path) -> pd.DataFrame:
    # Row 1 of this sheet is a title; row 2 has the actual column labels.
    d = pd.read_excel(input_path, sheet_name="SOC_Validation", header=1)
    needed = ["Time\n(s)", "Voltage adj\n(V)", "Current adj\n(A)",
              "Cell Temp\nest. (°C)", "SOC ref\n(%)", "Discharged\n(Ah)",
              "Segment", "Valid"]
    missing = [c for c in needed if c not in d.columns]
    if missing:
        raise ValueError(f"SOC_Validation is missing columns: {missing}")

    all_valid = d.loc[d["Valid"] == 1].copy()
    all_valid["Discharged\n(Ah)"] = pd.to_numeric(all_valid["Discharged\n(Ah)"], errors="coerce")
    all_valid = all_valid.dropna(subset=["Discharged\n(Ah)"]).sort_values("Time\n(s)", kind="stable")
    if all_valid.empty:
        raise ValueError("No valid source Ah reference was found.")
    run_start_ah = float(all_valid["Discharged\n(Ah)"].iloc[0])
    d = d.loc[(d["Valid"] == 1) & (d["Segment"].astype(str) == "B"), needed].copy()
    for c in needed[:6]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=needed[:6])
    d = d.sort_values("Time\n(s)", kind="stable").drop_duplicates("Time\n(s)", keep="last")
    if len(d) < SEQ_LEN + 1:
        raise ValueError(f"Only {len(d)} valid Segment B rows; need at least {SEQ_LEN + 1}.")

    t = d["Time\n(s)"].to_numpy(float)
    v = d["Voltage adj\n(V)"].to_numpy(float)
    # Dataset 4 records discharge current as positive A; the LSTM convention
    # uses negative A for discharge.
    i_model = -d["Current adj\n(A)"].to_numpy(float)
    temp = d["Cell Temp\nest. (°C)"].to_numpy(float)
    workbook_soc = d["SOC ref\n(%)"].to_numpy(float)
    discharged_ah = d["Discharged\n(Ah)"].to_numpy(float)

    if np.any(np.diff(t) <= 0):
        raise ValueError("Segment B timestamps must increase strictly.")
    # Keep model windows from crossing gaps caused by an omitted checkpoint row.
    # Dataset 4 has one ~2.1 s gap in Segment B; resample each side independently.
    cuts = np.r_[0, np.flatnonzero(np.diff(t) > 1.5) + 1, len(t)]
    blocks = []
    for block_id, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        if hi - lo < 2:
            continue
        tb = t[lo:hi]
        n = int(np.floor((tb[-1] - tb[0]) / DT_S)) + 1
        tg = tb[0] + np.arange(n, dtype=np.float64) * DT_S
        blocks.append(pd.DataFrame({
            "time_s": tg,
            "Voltage_V_model_input": np.interp(tg, tb, v[lo:hi]),
            "Current_A_model_sign": np.interp(tg, tb, i_model[lo:hi]),
            "Cell_Temperature_degC": np.interp(tg, tb, temp[lo:hi]),
            "SOC_reference_workbook_2p2Ah_pct": np.interp(tg, tb, workbook_soc[lo:hi]),
            "Discharged_Ah_from_source": np.interp(tg, tb, discharged_ah[lo:hi]),
            "sequence_block": block_id + 1,
        }))
    if not blocks:
        raise ValueError("No resampleable continuous blocks were found in Segment B.")
    data = pd.concat(blocks, ignore_index=True)
    tg = data["time_s"].to_numpy(float)
    vg = data["Voltage_V_model_input"].to_numpy(float)
    ig = data["Current_A_model_sign"].to_numpy(float)
    tempg = data["Cell_Temperature_degC"].to_numpy(float)
    ref_workbook = data["SOC_reference_workbook_2p2Ah_pct"].to_numpy(float)
    ahg = data["Discharged_Ah_from_source"].to_numpy(float)

    # Rebase the workbook's cumulative discharged Ah to the stated 2 Ah cell
    # and the workbook's initial OCV-derived 87.44% estimate.
    # Anchor to the first valid Ah value of the entire run, not Segment B's start.
    # The initial SOC itself remains an OCV estimate (about +/-5 percentage points).
    ref_2ah = INITIAL_SOC_PCT - (ahg - run_start_ah) / CAPACITY_AH * 100.0

    cp = pd.read_excel(input_path, sheet_name="Checkpoints", header=None)
    # This workbook stores checkpoint time and resistance in columns C and H.
    cp_time_ms = pd.to_numeric(cp.iloc[2:, 2], errors="coerce").to_numpy(float)
    cp_r = pd.to_numeric(cp.iloc[2:, 7], errors="coerce").to_numpy(float)
    good = np.isfinite(cp_time_ms) & np.isfinite(cp_r) & (cp_r >= 0)
    cp_t = cp_time_ms[good] / 1000.0
    cp_r = cp_r[good]
    # There is only one checkpoint in Segment B, so use that measured value
    # as a constant across B rather than interpolating A's different contact regime.
    in_b = (cp_t >= t[0]) & (cp_t <= t[-1])
    if np.count_nonzero(in_b) != 1:
        raise ValueError("Expected exactly one resistance checkpoint inside Segment B.")
    r_b = float(cp_r[in_b][0])
    rg = np.full(len(tg), r_b, dtype=float)
    vir = vg - ig * rg

    prepared = pd.DataFrame({
        "time_s": tg,
        "sequence_block": data["sequence_block"],
        "Voltage_V_model_input": vg,
        "Current_A_model_sign": ig,
        "Cell_Temperature_degC": tempg,
        "Rdyn_checkpoint_ohm_constant_in_B": rg,
        "Voltage_IR_compensated_experimental_V": vir,
        "SOC_reference_workbook_2p2Ah_pct": ref_workbook,
        "SOC_reference_rebased_2Ah_pct": ref_2ah,
        "Discharged_Ah_from_source": ahg,
        "Input_Voltage_Normalized": np.clip((vg - NORM["V_min"]) / (NORM["V_max"] - NORM["V_min"]), 0, 1),
        "Input_Current_Normalized": np.clip((ig - NORM["I_min"]) / (NORM["I_max"] - NORM["I_min"]), 0, 1),
        "Input_Temperature_Normalized": np.clip((tempg - NORM["T_min"]) / (NORM["T_max"] - NORM["T_min"]), 0, 1),
        "Input_IR_Voltage_Normalized_experimental": np.clip((vir - NORM["V_min"]) / (NORM["V_max"] - NORM["V_min"]), 0, 1),
    })
    return prepared


def run_model(prepared: pd.DataFrame, model_path: Path, prediction_path: Path,
              batch_size: int) -> None:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for model inference. The prepared CSV has already been written.") from exc
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    if tuple(model.input_shape[1:]) != (SEQ_LEN, 3):
        raise ValueError(f"Model expects {model.input_shape[1:]}, expected {(SEQ_LEN, 3)}.")

    raw = prepared[["Input_Voltage_Normalized", "Input_Current_Normalized",
                    "Input_Temperature_Normalized"]].to_numpy(np.float32)
    ir = prepared[["Input_IR_Voltage_Normalized_experimental", "Input_Current_Normalized",
                   "Input_Temperature_Normalized"]].to_numpy(np.float32)
    offsets = np.arange(SEQ_LEN, dtype=np.int64)
    target_indices = []
    raw_batches = []
    ir_batches = []
    for block in prepared["sequence_block"].unique():
        block_ix = np.flatnonzero(prepared["sequence_block"].to_numpy() == block)
        n_block_seq = len(block_ix) - SEQ_LEN
        if n_block_seq <= 0:
            continue
        starts = np.arange(n_block_seq, dtype=np.int64)
        for lo in range(0, n_block_seq, batch_size):
            hi = min(lo + batch_size, n_block_seq)
            ix = block_ix[starts[lo:hi, None] + offsets[None, :]]
            raw_batches.append(np.asarray(model.predict(raw[ix], verbose=0)).reshape(-1))
            ir_batches.append(np.asarray(model.predict(ir[ix], verbose=0)).reshape(-1))
        target_indices.extend(block_ix[SEQ_LEN:].tolist())
    if not target_indices:
        raise ValueError("No continuous block is long enough to form a 30-sample LSTM window.")
    raw_pred = np.concatenate(raw_batches)
    ir_pred = np.concatenate(ir_batches)
    raw_pct = np.clip(raw_pred, 0, 1) * 100
    ir_pct = np.clip(ir_pred, 0, 1) * 100
    blend = RAW_WEIGHT * raw_pct + IR_WEIGHT * ir_pct
    out = prepared.iloc[target_indices].copy().reset_index(drop=True)
    out.insert(0, "window_target_time_s", out["time_s"].to_numpy())
    out["LSTM_raw_SOC_pct"] = raw_pct
    out["LSTM_IR_compensated_experimental_SOC_pct"] = ir_pct
    out["Blend_raw_weight_0p624_SOC_pct"] = blend
    out["Blend_raw_weight"] = RAW_WEIGHT
    out["Blend_IR_weight"] = IR_WEIGHT
    for ref in ["SOC_reference_workbook_2p2Ah_pct", "SOC_reference_rebased_2Ah_pct"]:
        errname = "absolute_error_blend_vs_" + ref
        out[errname] = np.abs(blend - out[ref])
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(prediction_path, index=False)
    print(f"Predictions saved: {prediction_path}")
    for ref in ["SOC_reference_workbook_2p2Ah_pct", "SOC_reference_rebased_2Ah_pct"]:
        err = np.abs(blend - out[ref].to_numpy())
        print(f"Frozen blend MAE vs {ref}: {np.mean(err):.3f} percentage points")
    print(f"Frozen weights: raw={RAW_WEIGHT:.3f}, IR experimental={IR_WEIGHT:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--prepared-output", type=Path, default=DEFAULT_PREPARED)
    p.add_argument("--predictions-output", type=Path, default=DEFAULT_PREDICTIONS)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    prepared = prepare(a.input)
    a.prepared_output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(a.prepared_output, index=False)
    print(f"Prepared {len(prepared):,} Segment B samples at 10 Hz: {a.prepared_output}")
    print(f"Source duration: {prepared.time_s.iloc[-1] - prepared.time_s.iloc[0]:.1f} s; "
          f"checkpoint Rdyn used for experimental branch: {prepared.Rdyn_checkpoint_ohm_constant_in_B.iloc[0]:.4f} ohm")
    print("SOC references: workbook (2.2 Ah, initial OCV estimate) and rebased 2 Ah are both retained.")
    print("Temperature is the workbook's estimated/corrected value; its stated uncertainty is about +/-1.5 C.")
    if not a.prepare_only:
        run_model(prepared, a.model, a.predictions_output, a.batch_size)


if __name__ == "__main__":
    main()
