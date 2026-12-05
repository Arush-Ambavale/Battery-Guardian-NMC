#include <Wire.h>
#include <Adafruit_INA219.h>
#include <math.h>

/*
  ============================================================
  BATTERY PREDICTIVE-MAINTENANCE EXPERIMENT
  SINGLE 18650 CELL - DATASET 4 - VERSION 6 (FINAL)

  Hardware:
    Arduino Uno
    INA219 @ 0x40 (between cell + and load)
    5V relay module on D9 (ACTIVE LOW: LOW = load ON)
    Cell NTC on A1, ambient NTC on A2
    10 ohm / 10 W load resistor

  CHANGES vs VERSION 5:
    1. All text uses F() -> keeps SRAM free (Uno has only 2 KB).
    2. Relay pin set HIGH before pinMode (no relay click at boot).
    3. I2C timeout restored (prevents I2C lock-up from relay noise).
    4. Safety / sensor / checkpoint debouncing is TIME based
       (version 5 loop had no delay, so "3 readings" = ~10 ms).
    5. NTC maths is ratiometric (raw/1023); wiring selected by
       NTC_ON_VCC_SIDE. Verify with the finger test before a run.
    6. Initial SOC estimated from rested open-circuit voltage
       (cell is NOT charged to 4.2 V). Manual override available.
    7. Coulomb counter uses integer microamp-hours (no float
       rounding drift).
    8. Checkpoint target catch-up restored (no repeated or
       back-to-back checkpoints).
    9. START VOLTAGE / START CELL TEMP / INITIAL SOC lines restored
       and "Discharged capacity" label restored (Excel parser).
   10. No-load-current fault, hot-cell debounce, relaxation
       logging limited to 10 minutes after cutoff.
  ============================================================
*/

// ============================================================
// OBJECTS AND PINS
// ============================================================

Adafruit_INA219 ina219(0x40);

#define RELAY_PIN       9
#define CELL_NTC_PIN    A1
#define AMBIENT_NTC_PIN A2

// ============================================================
// EXPERIMENT SETTINGS  (edit here only)
// ============================================================

const int   DATASET_NUMBER = 4;

const float CUTOFF_VOLTAGE      = 3.51;   // loaded voltage cutoff
const float CHECKPOINT_STEP_V   = 0.05;   // checkpoint every 0.05 V
const float TARGET_MARGIN_V     = 0.01;   // target must be >= 10 mV below loaded V

const float NOMINAL_CAPACITY_AH = 2.200;
const float MAX_CELL_TEMP_C     = 45.0;
const float MIN_LOAD_CURRENT_MA = 100.0;  // load considered active above this
const float NO_LOAD_FAULT_MA    = 50.0;   // below this while RUNNING = fault

// Initial SOC.
// -1  -> estimate from rested open-circuit voltage (table below)
// 0..100 -> force this value instead
const float INITIAL_SOC_OVERRIDE = -1.0;

// ============================================================
// TIMING
// ============================================================

const unsigned long DIAGNOSTIC_OFF_TIME_MS   = 1000;
const unsigned long LOAD_SETTLE_TIME_MS      = 300;
const unsigned long RESTART_TIMEOUT_MS       = 3000;
const unsigned long LOG_INTERVAL_MS          = 1000;
const unsigned long TEMP_INTERVAL_MS         = 500;
const unsigned long VCC_INTERVAL_MS          = 5000;
const unsigned long FIRST_CHECKPOINT_WAIT_MS = 2000;
const unsigned long LOOP_DELAY_MS            = 10;

const unsigned long LOW_VOLTAGE_CONFIRM_MS   = 500;   // continuous <= cutoff
const unsigned long CHECKPOINT_CONFIRM_MS    = 300;   // continuous <= target
const unsigned long INVALID_SENSOR_LIMIT_MS  = 1500;  // continuous invalid INA219
const unsigned long NO_LOAD_FAULT_MS         = 5000;  // continuous no current
const unsigned long RELAXATION_LOG_MS        = 600000UL;  // log 10 min after cutoff

const byte MAX_INVALID_CELL_TEMP_COUNT = 5;
const byte HOT_CONFIRM_COUNT           = 3;

// ============================================================
// NTC SETTINGS
// ============================================================

// true : 5V -> NTC -> ADC -> 10k -> GND   (warmer => raw counts go UP)
// false: 5V -> 10k -> ADC -> NTC -> GND   (warmer => raw counts go DOWN)
const bool  NTC_ON_VCC_SIDE = true;

const float NTC_NOMINAL_RESISTANCE = 10000.0;
const float NTC_NOMINAL_TEMP_C     = 25.0;
const float NTC_BETA               = 3950.0;
const float NTC_SERIES_RESISTOR    = 10000.0;

// ============================================================
// OCV -> SOC TABLE (generic NMC/NCA 18650, rested cell, +/- 5 %)
// ============================================================

const byte  OCV_POINTS = 14;
const float OCV_V[OCV_POINTS]   = {3.30, 3.50, 3.60, 3.70, 3.75, 3.80, 3.85,
                                   3.90, 3.95, 4.00, 4.05, 4.10, 4.15, 4.20};
const float OCV_SOC[OCV_POINTS] = { 0.0,  4.0, 12.0, 27.0, 37.0, 47.0, 56.0,
                                   64.0, 71.0, 78.0, 84.0, 89.0, 94.0, 100.0};

// ============================================================
// STATE
// ============================================================

enum SystemState { RUNNING, DIAGNOSTIC_OFF, DIAGNOSTIC_RESTART, CUTOFF };

SystemState state = RUNNING;

int   checkpointNumber = 0;
float nextCheckpointVoltage = NAN;
bool  checkpointSequenceInitialized = false;

float diagnosticVon = NAN, diagnosticIon = NAN;
float diagnosticVoff = NAN, diagnosticIoff = NAN;
float diagnosticRdyn = NAN;
float diagnosticTarget = NAN;

unsigned long diagnosticStartTime = 0;
unsigned long loadOnTime = 0;
unsigned long runningSince = 0;

// measurements
float voltage = NAN, current_mA = NAN, power_mW = NAN;
float cellTemp = NAN, ambientTemp = NAN;
int   cellRaw = -1, ambientRaw = -1;
float vcc_mV = 5000.0;

float lastValidCellTemp = NAN, lastValidAmbientTemp = NAN;
bool  temperatureHold = false;
bool  ina219OK = false;

// SOC / capacity
float initialSoc = 100.0;
float soc = 100.0;
float discharged_Ah = 0.0;
unsigned long charge_uAh = 0;
unsigned long chargeResidue_mAms = 0;
unsigned long lastSocUpdate = 0;

// timers
unsigned long lastLogTime = 0, lastTempTime = 0, lastVccTime = 0;

// debounce trackers (0 = inactive)
unsigned long lowVoltageSince = 0;
unsigned long belowTargetSince = 0;
unsigned long invalidSince = 0;
unsigned long noLoadSince = 0;

byte consecutiveInvalidCellTemp = 0;
byte consecutiveHot = 0;
unsigned long invalidTempCount = 0;
unsigned long invalidAmbientTempCount = 0;
unsigned long invalidVoltageCount = 0;

// cutoff
bool cutoffLatched = false;
bool relaxationEnabled = true;
bool relaxationDone = false;
unsigned long cutoffTime = 0;
const char *shutdownReason = "LOW_VOLTAGE_CONFIRMED";

// ============================================================
// RELAY
// ============================================================

void loadON()  { digitalWrite(RELAY_PIN, LOW);  }
void loadOFF() { digitalWrite(RELAY_PIN, HIGH); }

// ============================================================
// PRINT HELPERS
// ============================================================

void printFloatOrN(float value, uint8_t decimals)
{
  if (isnan(value) || isinf(value))
    Serial.print(F("N"));
  else
    Serial.print(value, decimals);
}

void fatalHalt(const __FlashStringHelper *msg)
{
  loadOFF();
  Serial.println(msg);
  while (1)
  {
    loadOFF();
    delay(1000);
  }
}

// ============================================================
// INA219
// ============================================================

bool initINA219()
{
  if (!ina219.begin())
  {
    ina219OK = false;
    return false;
  }

  ina219.setCalibration_32V_1A();
  ina219OK = true;
  return true;
}

bool readINA219()
{
  if (!ina219OK)
    return false;

  float busVoltage       = ina219.getBusVoltage_V();
  float shuntVoltage_mV  = ina219.getShuntVoltage_mV();
  float measuredCurrent  = ina219.getCurrent_mA();
  float measuredPower    = ina219.getPower_mW();

  float measuredVoltage = busVoltage + (shuntVoltage_mV / 1000.0);

  if (isnan(measuredVoltage) || isnan(measuredCurrent) || isnan(measuredPower))
    return false;

  if (isinf(measuredVoltage) || isinf(measuredCurrent) || isinf(measuredPower))
    return false;

  if (measuredVoltage < 2.5 || measuredVoltage > 4.5)
    return false;

  if (fabs(measuredCurrent) > 1500.0)
    return false;

  voltage    = measuredVoltage;
  current_mA = measuredCurrent;
  power_mW   = measuredPower;
  return true;
}

// read with up to 3 attempts
bool readINA219Retry()
{
  for (byte i = 0; i < 3; i++)
  {
    if (readINA219())
      return true;
    delay(20);
  }
  return false;
}

// ============================================================
// NTC
// ============================================================

int readADCStable(int pin)
{
  analogRead(pin);
  delayMicroseconds(200);

  long total = 0;
  const int samples = 8;

  for (int i = 0; i < samples; i++)
  {
    total += analogRead(pin);
    delayMicroseconds(200);
  }
  return total / samples;
}

float calculateNTCTemperature(int raw, bool &valid)
{
  valid = false;

  if (raw <= 5 || raw >= 1018)
    return NAN;

  // Ratiometric: Vadc / Vcc = raw / 1023 (supply voltage cancels out)
  float ratio = raw / 1023.0;

  float resistance;

  if (NTC_ON_VCC_SIDE)
    resistance = NTC_SERIES_RESISTOR * (1.0 - ratio) / ratio;
  else
    resistance = NTC_SERIES_RESISTOR * ratio / (1.0 - ratio);

  if (resistance <= 0)
    return NAN;

  float tempKelvin =
      1.0 / ((1.0 / (NTC_NOMINAL_TEMP_C + 273.15)) +
             (1.0 / NTC_BETA) * log(resistance / NTC_NOMINAL_RESISTANCE));

  float tempC = tempKelvin - 273.15;

  if (tempC < -10.0 || tempC > 80.0)
    return NAN;

  valid = true;
  return tempC;
}

// returns true if the CELL reading was valid. No shutdown here.
bool updateTemperature()
{
  if (temperatureHold)
    return true;

  cellRaw    = readADCStable(CELL_NTC_PIN);
  ambientRaw = readADCStable(AMBIENT_NTC_PIN);

  bool cellValid = false, ambientValid = false;

  float newCell    = calculateNTCTemperature(cellRaw, cellValid);
  float newAmbient = calculateNTCTemperature(ambientRaw, ambientValid);

  if (cellValid)
  {
    cellTemp = newCell;
    lastValidCellTemp = newCell;
    consecutiveInvalidCellTemp = 0;
  }
  else
  {
    invalidTempCount++;
    if (consecutiveInvalidCellTemp < 255)
      consecutiveInvalidCellTemp++;
    cellTemp = lastValidCellTemp;     // NAN if none yet
  }

  if (ambientValid)
  {
    ambientTemp = newAmbient;
    lastValidAmbientTemp = newAmbient;
  }
  else
  {
    invalidAmbientTempCount++;
    ambientTemp = lastValidAmbientTemp;
  }

  return cellValid;
}

// ============================================================
// VCC (logged only; temperature maths does not depend on it)
// ============================================================

long readVccmV()
{
#if defined(__AVR_ATmega328P__)

  ADMUX = _BV(REFS0) | _BV(MUX3) | _BV(MUX2) | _BV(MUX1);
  delay(2);

  // first conversion after a mux change is discarded
  ADCSRA |= _BV(ADSC);
  while (bit_is_set(ADCSRA, ADSC));

  ADCSRA |= _BV(ADSC);
  while (bit_is_set(ADCSRA, ADSC));

  uint8_t low  = ADCL;
  uint8_t high = ADCH;

  long result = ((long)high << 8) | low;

  analogRead(CELL_NTC_PIN);     // put mux/reference back to normal

  if (result == 0)
    return 0;

  return 1125300L / result;

#else
  return 0;
#endif
}

void updateVcc(bool force)
{
  if (!force)
  {
    if (temperatureHold)
      return;
    if (millis() - lastVccTime < VCC_INTERVAL_MS)
      return;
  }

  lastVccTime = millis();

  long v = readVccmV();

  if (v > 4000 && v < 5500)
    vcc_mV = v;
}

// ============================================================
// SOC - COULOMB COUNTING (integer microamp-hours)
// ============================================================

float estimateSocFromOcv(float v)
{
  if (v <= OCV_V[0])
    return OCV_SOC[0];

  if (v >= OCV_V[OCV_POINTS - 1])
    return OCV_SOC[OCV_POINTS - 1];

  for (byte i = 1; i < OCV_POINTS; i++)
  {
    if (v <= OCV_V[i])
    {
      float f = (v - OCV_V[i - 1]) / (OCV_V[i] - OCV_V[i - 1]);
      return OCV_SOC[i - 1] + f * (OCV_SOC[i] - OCV_SOC[i - 1]);
    }
  }
  return OCV_SOC[OCV_POINTS - 1];
}

void updateSOC(unsigned long now)
{
  if (lastSocUpdate == 0)
  {
    lastSocUpdate = now;
    return;
  }

  unsigned long dt_ms = now - lastSocUpdate;
  lastSocUpdate = now;

  if (dt_ms == 0 || isnan(current_mA))
    return;

  // 3600 mA*ms = 1 uAh
  float inc = fabs(current_mA) * (float)dt_ms;

  chargeResidue_mAms += (unsigned long)inc;
  charge_uAh += chargeResidue_mAms / 3600UL;
  chargeResidue_mAms %= 3600UL;

  discharged_Ah = ((float)charge_uAh + (float)chargeResidue_mAms / 3600.0) / 1.0e6;

  soc = initialSoc - (discharged_Ah / NOMINAL_CAPACITY_AH) * 100.0;

  if (soc < 0.0)   soc = 0.0;
  if (soc > 100.0) soc = 100.0;
}

// ============================================================
// SAFETY (voltage). Temperature is handled with the NTC update.
// ============================================================

bool safetyCheck(unsigned long now)
{
  if (voltage <= CUTOFF_VOLTAGE)
  {
    if (lowVoltageSince == 0)
      lowVoltageSince = now;

    if (now - lowVoltageSince >= LOW_VOLTAGE_CONFIRM_MS)
    {
      shutdownReason = ("LOW_VOLTAGE_CONFIRMED");
      return false;
    }
  }
  else
  {
    lowVoltageSince = 0;
  }
  return true;
}

// ============================================================
// PRINTING
// ============================================================

void printHeader()
{
  Serial.println();
  Serial.println(F("# ================================================"));
  Serial.print(F("# SINGLE CELL DISCHARGE - DATASET "));
  Serial.print(DATASET_NUMBER);
  Serial.println(F(" - VERSION 6"));
  Serial.println(F("# ================================================"));
  Serial.println(F("# Load: CONTINUOUS"));
  Serial.println(F("# Checkpoints: dynamic, every 0.05V of LOADED voltage"));
  Serial.println(F("# First checkpoint: after 2s load and current >= 100mA"));
  Serial.println(F("# Diagnostic sequence: ON -> OFF(1s) -> ON"));
  Serial.println(F("# Cutoff: loaded voltage <= 3.51V for 500ms"));
  Serial.println(F("# INA219 calibration: 32V_1A"));
  Serial.println(F("# Sensor fault: INA219 invalid for 1500ms"));
  Serial.println(F("# Cell NTC fault: 5 consecutive invalid readings"));
  Serial.print(F("# NTC wiring assumed: "));
  if (NTC_ON_VCC_SIDE)
    Serial.println(F("5V -> NTC -> ADC -> 10k -> GND"));
  else
    Serial.println(F("5V -> 10k -> ADC -> NTC -> GND"));
  Serial.println(F("# Temperature: HOLD during relay transition"));
  Serial.println(F("# SOC: coulomb counting from OCV-estimated initial SOC"));
  Serial.println(F("# Rdyn: |V_on - V_off| / |I_on - I_off|"));
  Serial.println(F("# ================================================"));

  Serial.println(F(
    "time_ms,cycle,state,load_state,voltage_V,current_mA,power_mW,"
    "cell_temp_C,ambient_temp_C,cell_raw,ambient_raw,vcc_mV,"
    "SOC_percent,discharged_Ah"));
}

void printData()
{
  Serial.print(millis());
  Serial.print(',');
  Serial.print(1);
  Serial.print(',');

  switch (state)
  {
    case RUNNING:            Serial.print(F("RUNNING"));            break;
    case DIAGNOSTIC_OFF:     Serial.print(F("DIAGNOSTIC_OFF"));     break;
    case DIAGNOSTIC_RESTART: Serial.print(F("DIAGNOSTIC_RESTART")); break;
    case CUTOFF:             Serial.print(F("CUTOFF"));             break;
  }

  Serial.print(',');
  Serial.print((state == RUNNING || state == DIAGNOSTIC_RESTART) ? F("ON") : F("OFF"));
  Serial.print(',');
  printFloatOrN(voltage, 4);      Serial.print(',');
  printFloatOrN(current_mA, 3);   Serial.print(',');
  printFloatOrN(power_mW, 3);     Serial.print(',');
  printFloatOrN(cellTemp, 2);     Serial.print(',');
  printFloatOrN(ambientTemp, 2);  Serial.print(',');
  Serial.print(cellRaw);          Serial.print(',');
  Serial.print(ambientRaw);       Serial.print(',');
  printFloatOrN(vcc_mV, 0);       Serial.print(',');
  printFloatOrN(soc, 3);          Serial.print(',');
  printFloatOrN(discharged_Ah, 6);
  Serial.println();
}

// ============================================================
// CUTOFF
// ============================================================

void performCutoff()
{
  if (cutoffLatched)
    return;

  cutoffLatched = true;
  loadOFF();
  state = CUTOFF;
  cutoffTime = millis();
  lastLogTime = cutoffTime;
  lastTempTime = cutoffTime;
  temperatureHold = false;

  Serial.println();
  Serial.println(F("# ================================================"));
  Serial.println(F("# BATTERY CUTOFF REACHED"));
  Serial.println(F("# ================================================"));

  Serial.print(F("# SHUTDOWN REASON = "));
  Serial.println(shutdownReason);

  Serial.print(F("# Final voltage = "));
  printFloatOrN(voltage, 4);
  Serial.println(F(" V"));

  Serial.print(F("# Final SOC = "));
  printFloatOrN(soc, 3);
  Serial.println(F(" %"));

  Serial.print(F("# Discharged capacity = "));
  printFloatOrN(discharged_Ah, 6);
  Serial.println(F(" Ah"));

  Serial.print(F("# Checkpoints done = "));
  Serial.println(checkpointNumber);

  Serial.println(F("# LOAD DISCONNECTED"));
  Serial.println(F("# CYCLE 1 COMPLETE"));
  Serial.println(F("# ================================================"));
}

void performSensorFaultShutdown(const char *reason)
{
  shutdownReason = reason;
  relaxationEnabled = false;
  Serial.println();
  Serial.println(F("# SENSOR/LOAD FAULT SHUTDOWN"));
  performCutoff();
}

void handleCutoffState(unsigned long now)
{
  if (relaxationDone)
    return;

  if (!relaxationEnabled || now - cutoffTime >= RELAXATION_LOG_MS)
  {
    relaxationDone = true;
    Serial.println(F("# RELAXATION LOGGING COMPLETE"));
    return;
  }

  if (now - lastTempTime >= TEMP_INTERVAL_MS)
  {
    lastTempTime = now;
    updateTemperature();
  }

  if (now - lastLogTime >= LOG_INTERVAL_MS)
  {
    lastLogTime = now;
    readINA219();
    printData();
  }
}

// ============================================================
// CHECKPOINT LOGIC
// ============================================================

float roundTo2(float x)
{
  return round(x * 100.0) / 100.0;
}

bool checkpointReached(unsigned long now)
{
  if (voltage <= CUTOFF_VOLTAGE)
  {
    belowTargetSince = 0;
    return false;
  }

  if (!checkpointSequenceInitialized)
  {
    if (now - loadOnTime < FIRST_CHECKPOINT_WAIT_MS)
      return false;

    if (fabs(current_mA) < MIN_LOAD_CURRENT_MA)
      return false;

    // largest 0.05 V grid value that is at least TARGET_MARGIN_V
    // below the first loaded voltage
    nextCheckpointVoltage = roundTo2(
        floor((voltage - TARGET_MARGIN_V + 0.000001) / CHECKPOINT_STEP_V)
        * CHECKPOINT_STEP_V);

    checkpointSequenceInitialized = true;

    Serial.print(F("# FIRST LOADED VOLTAGE = "));
    Serial.print(voltage, 4);
    Serial.println(F(" V"));

    Serial.print(F("# FIRST LOADED CHECKPOINT TARGET = "));
    Serial.print(nextCheckpointVoltage, 2);
    Serial.println(F(" V"));
  }

  if (nextCheckpointVoltage <= CUTOFF_VOLTAGE)
    return false;

  if (voltage <= nextCheckpointVoltage)
  {
    if (belowTargetSince == 0)
      belowTargetSince = now;

    if (now - belowTargetSince >= CHECKPOINT_CONFIRM_MS)
    {
      belowTargetSince = 0;
      return true;
    }
  }
  else
  {
    belowTargetSince = 0;
  }

  return false;
}

void startDiagnostic()
{
  checkpointNumber++;
  diagnosticTarget = nextCheckpointVoltage;

  Serial.println();
  Serial.println(F("# ================================================"));
  Serial.print(F("# DIAGNOSTIC CHECKPOINT "));
  Serial.println(checkpointNumber);
  Serial.println(F("# ================================================"));

  Serial.print(F("# Trigger voltage = "));
  Serial.print(voltage, 4);
  Serial.println(F(" V"));

  // fresh loaded (ON) measurement
  loadON();
  delay(100);

  if (!readINA219Retry())
  {
    Serial.println(F("# DIAGNOSTIC ABORTED - V_ON READ FAILED"));
    checkpointNumber--;
    return;                      // stays RUNNING; invalid-sensor timer decides
  }

  if (voltage <= CUTOFF_VOLTAGE)
  {
    Serial.println(F("# DIAGNOSTIC SKIPPED - V_ON AT/BELOW CUTOFF"));
    checkpointNumber--;
    nextCheckpointVoltage = roundTo2(nextCheckpointVoltage - CHECKPOINT_STEP_V);
    return;                      // normal debounced cutoff handles the rest
  }

  diagnosticVon = voltage;
  diagnosticIon = current_mA;

  Serial.print(F("# V_ON = "));
  printFloatOrN(diagnosticVon, 4);
  Serial.print(F(" V, I_ON = "));
  printFloatOrN(diagnosticIon, 3);
  Serial.println(F(" mA"));

  temperatureHold = true;
  loadOFF();
  state = DIAGNOSTIC_OFF;
  diagnosticStartTime = millis();

  Serial.println(F("# LOAD OFF - temperature held"));
}

void completeDiagnosticOff()
{
  if (readINA219Retry())
  {
    diagnosticVoff = voltage;
    diagnosticIoff = current_mA;
  }
  else
  {
    diagnosticVoff = NAN;
    diagnosticIoff = NAN;
  }

  Serial.print(F("# V_OFF = "));
  printFloatOrN(diagnosticVoff, 4);
  Serial.print(F(" V, I_OFF = "));
  printFloatOrN(diagnosticIoff, 3);
  Serial.println(F(" mA"));

  diagnosticRdyn = NAN;

  if (!isnan(diagnosticVon) && !isnan(diagnosticIon) &&
      !isnan(diagnosticVoff) && !isnan(diagnosticIoff))
  {
    float deltaV   = diagnosticVon - diagnosticVoff;
    float deltaI_A = (diagnosticIon - diagnosticIoff) / 1000.0;

    if (fabs(deltaI_A) >= 0.05)
      diagnosticRdyn = fabs(deltaV / deltaI_A);
  }

  Serial.print(F("# Rdyn = "));
  if (!isnan(diagnosticRdyn))
  {
    printFloatOrN(diagnosticRdyn, 4);
    Serial.println(F(" ohm"));
  }
  else
  {
    Serial.println(F("N"));
  }

  // #CHECKPOINT,number,target_V,time_ms,V_on,I_on,V_off,I_off,Rdyn,SOC,Ah
  Serial.print(F("#CHECKPOINT,"));
  Serial.print(checkpointNumber);               Serial.print(',');
  printFloatOrN(diagnosticTarget, 2);           Serial.print(',');
  Serial.print(millis());                       Serial.print(',');
  printFloatOrN(diagnosticVon, 4);              Serial.print(',');
  printFloatOrN(diagnosticIon, 3);              Serial.print(',');
  printFloatOrN(diagnosticVoff, 4);             Serial.print(',');
  printFloatOrN(diagnosticIoff, 3);             Serial.print(',');
  printFloatOrN(diagnosticRdyn, 4);             Serial.print(',');
  printFloatOrN(soc, 3);                        Serial.print(',');
  printFloatOrN(discharged_Ah, 6);
  Serial.println();

  loadON();
  state = DIAGNOSTIC_RESTART;
  diagnosticStartTime = millis();

  Serial.println(F("# LOAD ON - restarting discharge"));
}

// uses 'voltage'/'current_mA' read at the top of this loop pass
void restartLoad(unsigned long now)
{
  loadON();

  if (now - diagnosticStartTime < LOAD_SETTLE_TIME_MS)
    return;

  if (fabs(current_mA) < MIN_LOAD_CURRENT_MA)
  {
    if (now - diagnosticStartTime > RESTART_TIMEOUT_MS)
    {
      performSensorFaultShutdown(("LOAD_NOT_RESPONDING"));
    }
    return;
  }

  // next target: one step lower, then skip any level the fresh
  // loaded voltage is already at/below
  nextCheckpointVoltage = roundTo2(diagnosticTarget - CHECKPOINT_STEP_V);

  while (nextCheckpointVoltage > CUTOFF_VOLTAGE &&
         voltage <= nextCheckpointVoltage + TARGET_MARGIN_V)
  {
    nextCheckpointVoltage = roundTo2(nextCheckpointVoltage - CHECKPOINT_STEP_V);
  }

  temperatureHold = false;
  state = RUNNING;
  runningSince = now;
  belowTargetSince = 0;
  noLoadSince = 0;

  Serial.print(F("# FRESH LOADED VOLTAGE AFTER RESTART = "));
  Serial.print(voltage, 4);
  Serial.println(F(" V"));

  if (nextCheckpointVoltage > CUTOFF_VOLTAGE)
  {
    Serial.print(F("# NEXT CHECKPOINT TARGET = "));
    Serial.print(nextCheckpointVoltage, 2);
    Serial.println(F(" V"));
  }
  else
  {
    Serial.println(F("# NO FURTHER DIAGNOSTIC CHECKPOINT ABOVE CUTOFF"));
  }

  Serial.println(F("# NORMAL DISCHARGE RESUMED"));
  Serial.println(F("# TEMPERATURE SAMPLING RESUMED"));
  Serial.println();
}

// ============================================================
// SETUP
// ============================================================

void setup()
{
  // relay OFF before the pin becomes an output (no click at boot)
  digitalWrite(RELAY_PIN, HIGH);
  pinMode(RELAY_PIN, OUTPUT);
  loadOFF();

  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println(F("# SYSTEM STARTING..."));

  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);
#endif

  if (!initINA219())
    fatalHalt(F("# FATAL: INA219 NOT FOUND - LOAD OFF"));

  Serial.println(F("# INA219 OK"));

  updateVcc(true);

  // initial cell NTC validation (up to 5 attempts)
  bool tempOk = false;
  for (byte i = 0; i < 5 && !tempOk; i++)
  {
    tempOk = updateTemperature();
    if (!tempOk)
      delay(200);
  }

  if (!tempOk || isnan(cellTemp))
    fatalHalt(F("# FATAL: CELL NTC INVALID - LOAD WILL NOT START"));

  consecutiveInvalidCellTemp = 0;

  if (cellTemp >= MAX_CELL_TEMP_C)
    fatalHalt(F("# FATAL: CELL TEMPERATURE TOO HIGH - LOAD WILL NOT START"));

  // rested start voltage: mean of 10 readings with the load OFF
  float vSum = 0.0, iSum = 0.0;
  byte good = 0;

  for (byte i = 0; i < 10; i++)
  {
    if (readINA219())
    {
      vSum += voltage;
      iSum += current_mA;
      good++;
    }
    delay(50);
  }

  if (good < 5)
    fatalHalt(F("# FATAL: INVALID INITIAL INA219 READINGS"));

  voltage    = vSum / good;
  current_mA = iSum / good;

  if (fabs(current_mA) > 20.0)
    fatalHalt(F("# FATAL: CURRENT FLOWING WITH LOAD OFF - CHECK RELAY"));

  if (voltage <= CUTOFF_VOLTAGE)
    fatalHalt(F("# FATAL: BATTERY VOLTAGE AT OR BELOW CUTOFF"));

  if (voltage > 4.25)
    fatalHalt(F("# FATAL: BATTERY VOLTAGE ABOVE 4.25 V"));

  float startVoltage = voltage;

  if (INITIAL_SOC_OVERRIDE >= 0.0)
    initialSoc = INITIAL_SOC_OVERRIDE;
  else
    initialSoc = estimateSocFromOcv(startVoltage);

  soc = initialSoc;
  discharged_Ah = 0.0;

  printHeader();

  Serial.println();
  Serial.print(F("# START VOLTAGE = "));
  Serial.print(startVoltage, 4);
  Serial.println(F(" V"));

  Serial.print(F("# START CELL TEMP = "));
  Serial.print(cellTemp, 2);
  Serial.println(F(" C"));

  Serial.print(F("# INITIAL SOC = "));
  Serial.print(initialSoc, 3);
  if (INITIAL_SOC_OVERRIDE >= 0.0)
    Serial.println(F("% (MANUAL OVERRIDE)"));
  else
    Serial.println(F("% (OCV ESTIMATE)"));

  Serial.println(F("# LOAD ON"));
  Serial.println(F("# CONTINUOUS DISCHARGE STARTED"));
  Serial.println();

  unsigned long now = millis();
  lastSocUpdate = now;
  lastLogTime   = now;
  lastTempTime  = now;

  loadON();
  loadOnTime   = millis();
  runningSince = loadOnTime;
  state = RUNNING;
}

// ============================================================
// MAIN LOOP
// ============================================================

void loop()
{
  unsigned long now = millis();

  // ---------------- CUTOFF ----------------
  if (state == CUTOFF)
  {
    handleCutoffState(now);
    delay(50);
    return;
  }

  updateVcc(false);

  // ---------------- 1. INA219 ----------------
  if (!readINA219())
  {
    invalidVoltageCount++;

    if (invalidSince == 0)
      invalidSince = now;

    if (now - invalidSince >= INVALID_SENSOR_LIMIT_MS)
      performSensorFaultShutdown(("SENSOR_FAULT_INA219"));

    delay(LOOP_DELAY_MS);
    return;                       // never run the state machine on stale data
  }

  invalidSince = 0;

  // ---------------- 2. SOC ----------------
  updateSOC(now);

  // ---------------- 3. VOLTAGE SAFETY ----------------
  if (!safetyCheck(now))
  {
    performCutoff();
    return;
  }

  // ---------------- 4. STATE MACHINE ----------------
  if (state == RUNNING)
  {
    // load must actually draw current
    if (now - runningSince > 3000)
    {
      if (fabs(current_mA) < NO_LOAD_FAULT_MA)
      {
        if (noLoadSince == 0)
          noLoadSince = now;

        if (now - noLoadSince >= NO_LOAD_FAULT_MS)
          performSensorFaultShutdown(("NO_LOAD_CURRENT"));
      }
      else
      {
        noLoadSince = 0;
      }
    }

    if (!cutoffLatched && checkpointReached(now))
      startDiagnostic();
  }
  else if (state == DIAGNOSTIC_OFF)
  {
    if (now - diagnosticStartTime >= DIAGNOSTIC_OFF_TIME_MS)
      completeDiagnosticOff();
  }
  else if (state == DIAGNOSTIC_RESTART)
  {
    restartLoad(now);
  }

  if (cutoffLatched)
    return;

  // ---------------- 5. TEMPERATURE ----------------
  if (now - lastTempTime >= TEMP_INTERVAL_MS)
  {
    lastTempTime = now;

    updateTemperature();

    if (consecutiveInvalidCellTemp >= MAX_INVALID_CELL_TEMP_COUNT)
    {
      performSensorFaultShutdown(("CELL_NTC_SENSOR_FAULT"));
      return;
    }

    if (!isnan(cellTemp) && cellTemp >= MAX_CELL_TEMP_C)
    {
      if (consecutiveHot < 255)
        consecutiveHot++;

      if (consecutiveHot >= HOT_CONFIRM_COUNT)
      {
        shutdownReason = ("CELL_OVER_TEMPERATURE");
        performCutoff();
        return;
      }
    }
    else
    {
      consecutiveHot = 0;
    }
  }

  // ---------------- 6. LOGGING ----------------
  if (now - lastLogTime >= LOG_INTERVAL_MS)
  {
    lastLogTime = now;
    printData();
  }

  delay(LOOP_DELAY_MS);
}
