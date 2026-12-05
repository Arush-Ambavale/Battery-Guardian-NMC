
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <math.h>

/*
  ============================================================
  BATTERY PREDICTIVE-MAINTENANCE EXPERIMENT
  SINGLE 18650 CELL - DATASET 4
  ============================================================

  Hardware:
    Arduino Uno
    INA219 @ 0x40
    5V relay module on D9
    Cell NTC on A1
    Ambient NTC on A2
    10 ohm / 10 W load resistor

  Relay:
    Active LOW
      LOW  = LOAD ON
      HIGH = LOAD OFF

  Discharge protocol:
    - Continuous load discharge
    - Dynamic diagnostic checkpoints every 0.05 V
    - First checkpoint initialized after:
        2 seconds of load operation
        Current >= 100 mA
    - At each checkpoint:
        ON measurement (one retry if needed)
        -> OFF for 1 second
        -> OFF measurement
        -> Rdyn calculation
        -> ON again
        -> fresh loaded-voltage measurement
        -> next checkpoint calculation

  Safety:
    - Software cutoff at 3.51 V
    - 3 consecutive valid low-voltage readings required
    - 3 consecutive invalid INA219 readings cause shutdown
    - Cell temperature cutoff at 45 C

  SOC:
    Relative coulomb-counted SOC from 100% at experiment start.

  IMPORTANT:
    This is an experimental diagnostic platform,
    NOT a certified BMS.
  ============================================================
*/


// ============================================================
// HARDWARE
// ============================================================

Adafruit_INA219 ina219(0x40);

#define RELAY_PIN       9
#define CELL_NTC_PIN    A1
#define AMBIENT_NTC_PIN A2


// ============================================================
// EXPERIMENT SETTINGS
// ============================================================

const float CUTOFF_VOLTAGE = 3.51;

// Dataset 4: diagnostic interval is 0.05 V.
const float CHECKPOINT_STEP_V = 0.05;

const float INITIAL_SOC = 100.0;
const float NOMINAL_CAPACITY_AH = 2.200;

const float MAX_CELL_TEMP_C = 45.0;


// ============================================================
// RELAY TIMING
// ============================================================

const unsigned long DIAGNOSTIC_OFF_TIME_MS = 1000;
const unsigned long LOAD_SETTLE_TIME_MS = 300;

const unsigned long LOG_INTERVAL_MS = 1000;
const unsigned long TEMP_INTERVAL_MS = 500;

const unsigned long FIRST_CHECKPOINT_WAIT_MS = 2000;


// ============================================================
// CURRENT CONFIRMATION
// ============================================================

const float MIN_LOAD_CURRENT_MA = 100.0;


// ============================================================
// NTC SETTINGS
// ============================================================

// Assumed standard 103 NTC:
// 10 kOhm @ 25 C, Beta 3950.
//
// Wiring:
// 5V -> NTC -> ADC -> 10k resistor -> GND

const float NTC_NOMINAL_RESISTANCE = 10000.0;
const float NTC_NOMINAL_TEMP_C = 25.0;
const float NTC_BETA = 3950.0;
const float NTC_SERIES_RESISTOR = 10000.0;


// ============================================================
// STATE MACHINE
// ============================================================

enum SystemState
{
  RUNNING,
  DIAGNOSTIC_OFF,
  DIAGNOSTIC_RESTART,
  CUTOFF
};

SystemState state = RUNNING;


// ============================================================
// CHECKPOINT STATE
// ============================================================

int checkpointNumber = 0;

float nextCheckpointVoltage = NAN;

bool checkpointSequenceInitialized = false;


// ============================================================
// DIAGNOSTIC VARIABLES
// ============================================================

float diagnosticVon = NAN;
float diagnosticIon = NAN;

float diagnosticVoff = NAN;
float diagnosticIoff = NAN;

float diagnosticRdyn = NAN;

unsigned long diagnosticStartTime = 0;

unsigned long loadOnTime = 0;


// ============================================================
// MEASUREMENT VARIABLES
// ============================================================

float voltage = NAN;
float current_mA = NAN;
float power_mW = NAN;

float cellTemp = NAN;
float ambientTemp = NAN;

int cellRaw = -1;
int ambientRaw = -1;

float vcc_mV = NAN;


// ============================================================
// TEMPERATURE HOLD
// ============================================================

float lastValidCellTemp = NAN;
float lastValidAmbientTemp = NAN;

bool temperatureHold = false;


// ============================================================
// SOC / CAPACITY
// ============================================================

float soc = INITIAL_SOC;

float discharged_Ah = 0.0;

unsigned long lastSocUpdate = 0;


// ============================================================
// DATA LOGGING
// ============================================================

unsigned long lastLogTime = 0;
unsigned long lastTempTime = 0;

unsigned long experimentStart = 0;


// ============================================================
// SAFETY / SENSOR STATUS
// ============================================================

bool cutoffLatched = false;
bool ina219OK = false;

const byte LOW_VOLTAGE_CONFIRMATION_COUNT = 3;
const byte INVALID_READING_SHUTDOWN_COUNT = 3;

byte consecutiveLowVoltageReadings = 0;
byte consecutiveInvalidReadings = 0;

const char *shutdownReason = "LOW_VOLTAGE_CONFIRMED";

unsigned long invalidVoltageCount = 0;
unsigned long invalidTempCount = 0;


// Forward declaration because diagnostic functions
// may call sensor-fault shutdown.
void performSensorFaultShutdown();


// ============================================================
// RELAY CONTROL
// ============================================================

void loadON()
{
  digitalWrite(RELAY_PIN, LOW);
}

void loadOFF()
{
  digitalWrite(RELAY_PIN, HIGH);
}


// ============================================================
// INA219 INITIALIZATION
// ============================================================

bool initINA219()
{
  if (!ina219.begin())
  {
    ina219OK = false;
    return false;
  }

  ina219.setCalibration_32V_2A();

  ina219OK = true;

  return true;
}


// ============================================================
// INA219 READING
// ============================================================

bool readINA219()
{
  if (!ina219OK)
    return false;

  float busVoltage = ina219.getBusVoltage_V();

  float shuntVoltage_mV =
      ina219.getShuntVoltage_mV();

  float measuredCurrent_mA =
      ina219.getCurrent_mA();

  float measuredPower_mW =
      ina219.getPower_mW();

  float measuredVoltage =
      busVoltage + (shuntVoltage_mV / 1000.0);

  if (isnan(measuredVoltage) ||
      isnan(measuredCurrent_mA) ||
      isnan(measuredPower_mW))
  {
    return false;
  }

  if (measuredVoltage < 2.5 ||
      measuredVoltage > 4.5)
  {
    return false;
  }

  voltage = measuredVoltage;
  current_mA = measuredCurrent_mA;
  power_mW = measuredPower_mW;

  return true;
}


// ============================================================
// NTC ADC READING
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


// ============================================================
// NTC TEMPERATURE CALCULATION
// ============================================================

float calculateNTCTemperature(
    int raw,
    bool &valid)
{
  valid = false;

  if (raw <= 5 || raw >= 1018)
    return NAN;

  float voltageADC =
      raw * (5.0 / 1023.0);

  if (voltageADC <= 0.001 ||
      voltageADC >= 4.999)
  {
    return NAN;
  }

  // 5V -> NTC -> ADC -> fixed resistor -> GND

  float resistance =
      NTC_SERIES_RESISTOR *
      voltageADC /
      (5.0 - voltageADC);

  if (resistance <= 0)
    return NAN;

  float tempKelvin =
      1.0 /
      (
        (1.0 / (NTC_NOMINAL_TEMP_C + 273.15)) +
        (1.0 / NTC_BETA) *
        log(resistance / NTC_NOMINAL_RESISTANCE)
      );

  float tempC = tempKelvin - 273.15;

  if (tempC < -10.0 ||
      tempC > 80.0)
  {
    return NAN;
  }

  valid = true;

  return tempC;
}


// ============================================================
// UPDATE TEMPERATURE
// ============================================================

void updateTemperature()
{
  if (temperatureHold)
    return;

  cellRaw = readADCStable(CELL_NTC_PIN);

  ambientRaw = readADCStable(AMBIENT_NTC_PIN);

  bool cellValid = false;
  bool ambientValid = false;

  float newCellTemp =
      calculateNTCTemperature(cellRaw, cellValid);

  float newAmbientTemp =
      calculateNTCTemperature(ambientRaw, ambientValid);

  if (cellValid)
  {
    cellTemp = newCellTemp;

    lastValidCellTemp = newCellTemp;
  }
  else
  {
    invalidTempCount++;

    if (!isnan(lastValidCellTemp))
      cellTemp = lastValidCellTemp;
  }

  if (ambientValid)
  {
    ambientTemp = newAmbientTemp;

    lastValidAmbientTemp = newAmbientTemp;
  }
  else
  {
    if (!isnan(lastValidAmbientTemp))
      ambientTemp = lastValidAmbientTemp;
  }
}


// ============================================================
// VCC MEASUREMENT
// ============================================================

long readVccmV()
{
#if defined(__AVR_ATmega328P__)

  ADMUX = _BV(REFS0) |
          _BV(MUX3) |
          _BV(MUX2) |
          _BV(MUX1);

  delay(2);

  ADCSRA |= _BV(ADSC);

  while (bit_is_set(ADCSRA, ADSC));

  uint8_t low = ADCL;

  uint8_t high = ADCH;

  long result = (high << 8) | low;

  if (result == 0)
    return 0;

  result = 1125300L / result;

  return result;

#else

  return 0;

#endif
}


// ============================================================
// SOC UPDATE
// ============================================================

void updateSOC()
{
  unsigned long now = millis();

  if (lastSocUpdate == 0)
  {
    lastSocUpdate = now;

    return;
  }

  unsigned long dt_ms =
      now - lastSocUpdate;

  lastSocUpdate = now;

  if (dt_ms == 0)
    return;

  if (isnan(current_mA))
    return;

  float current_A =
      fabs(current_mA) / 1000.0;

  float dt_hours =
      dt_ms / 3600000.0;

  float deltaAh =
      current_A * dt_hours;

  discharged_Ah += deltaAh;

  soc =
      INITIAL_SOC -
      (discharged_Ah /
       NOMINAL_CAPACITY_AH) * 100.0;

  if (soc < 0.0)
    soc = 0.0;

  if (soc > 100.0)
    soc = 100.0;
}


// ============================================================
// SAFETY CHECK
// ============================================================

bool safetyCheck()
{
  // Called only after a valid INA219 reading.

  if (voltage <= CUTOFF_VOLTAGE)
  {
    if (consecutiveLowVoltageReadings <
        LOW_VOLTAGE_CONFIRMATION_COUNT)
    {
      consecutiveLowVoltageReadings++;
    }

    if (consecutiveLowVoltageReadings >=
        LOW_VOLTAGE_CONFIRMATION_COUNT)
    {
      shutdownReason = "LOW_VOLTAGE_CONFIRMED";

      return false;
    }
  }
  else
  {
    consecutiveLowVoltageReadings = 0;
  }

  // Over-temperature remains an immediate shutdown condition.

  if (!isnan(cellTemp) &&
      cellTemp >= MAX_CELL_TEMP_C)
  {
    shutdownReason = "CELL_OVER_TEMPERATURE";

    return false;
  }

  return true;
}


// ============================================================
// PRINT FLOAT OR N
// ============================================================

void printFloatOrN(float value, uint8_t decimals)
{
  if (isnan(value) || isinf(value))
    Serial.print("N");
  else
    Serial.print(value, decimals);
}


// ============================================================
// PRINT CSV HEADER
// ============================================================

void printHeader()
{
  Serial.println();

  Serial.println("# ================================================");
  Serial.println("# SINGLE CELL DISCHARGE - DATASET 4");
  Serial.println("# ================================================");

  Serial.println("# Load: CONTINUOUS");

  Serial.println("# Checkpoints: dynamic 0.05V steps");

  Serial.println(
    "# First checkpoint: after 2s load and current >= 100mA"
  );

  Serial.println("# Diagnostic sequence: ON -> OFF(1s) -> ON");

  Serial.println(
    "# Cutoff: 3 consecutive valid readings <= 3.51V"
  );

  Serial.println(
    "# Sensor fault: shutdown after 3 consecutive invalid INA219 readings"
  );

  Serial.println("# Temperature: HOLD during relay transition");

  Serial.println("# SOC: Relative coulomb counting from 100%");

  Serial.println(
    "# Rdyn: |V_on - V_off| / |I_on - I_off|"
  );

  Serial.println("# ================================================");

  Serial.println(
    "time_ms,"
    "cycle,"
    "state,"
    "load_state,"
    "voltage_V,"
    "current_mA,"
    "power_mW,"
    "cell_temp_C,"
    "ambient_temp_C,"
    "cell_raw,"
    "ambient_raw,"
    "vcc_mV,"
    "SOC_percent,"
    "discharged_Ah"
  );
}


// ============================================================
// PRINT DATA
// ============================================================

void printData()
{
  long measuredVcc = readVccmV();

  if (measuredVcc > 0)
    vcc_mV = measuredVcc;

  Serial.print(millis());

  Serial.print(",");

  Serial.print(1);

  Serial.print(",");

  switch (state)
  {
    case RUNNING:
      Serial.print("RUNNING");
      break;

    case DIAGNOSTIC_OFF:
      Serial.print("DIAGNOSTIC_OFF");
      break;

    case DIAGNOSTIC_RESTART:
      Serial.print("DIAGNOSTIC_RESTART");
      break;

    case CUTOFF:
      Serial.print("CUTOFF");
      break;
  }

  Serial.print(",");

  if (state == RUNNING ||
      state == DIAGNOSTIC_RESTART)
  {
    Serial.print("ON");
  }
  else
  {
    Serial.print("OFF");
  }

  Serial.print(",");

  printFloatOrN(voltage, 4);

  Serial.print(",");

  printFloatOrN(current_mA, 3);

  Serial.print(",");

  printFloatOrN(power_mW, 3);

  Serial.print(",");

  printFloatOrN(cellTemp, 2);

  Serial.print(",");

  printFloatOrN(ambientTemp, 2);

  Serial.print(",");

  Serial.print(cellRaw);

  Serial.print(",");

  Serial.print(ambientRaw);

  Serial.print(",");

  printFloatOrN(vcc_mV, 0);

  Serial.print(",");

  printFloatOrN(soc, 3);

  Serial.print(",");

  printFloatOrN(discharged_Ah, 6);

  Serial.println();
}


// ============================================================
// CHECKPOINT DETECTION
// ============================================================

bool checkpointReached()
{
  if (isnan(voltage) ||
      voltage <= CUTOFF_VOLTAGE)
  {
    return false;
  }

  // Initialize only after the relay has been energized for
  // at least 2 seconds and current confirms the load is active.

  if (!checkpointSequenceInitialized)
  {
    if (millis() - loadOnTime <
        FIRST_CHECKPOINT_WAIT_MS)
    {
      return false;
    }

    if (isnan(current_mA) ||
        fabs(current_mA) < MIN_LOAD_CURRENT_MA)
    {
      return false;
    }

    // Align the first target to the 0.05V grid.
    //
    // Example:
    // 3.77V -> 3.75V
    // 3.94V -> 3.90V

    nextCheckpointVoltage =
        floor(
          (voltage + 0.000001) / CHECKPOINT_STEP_V
        ) * CHECKPOINT_STEP_V;

    nextCheckpointVoltage =
        round(nextCheckpointVoltage * 100.0) / 100.0;

    checkpointSequenceInitialized = true;

    Serial.print("# FIRST LOADED CHECKPOINT TARGET = ");

    Serial.print(nextCheckpointVoltage, 2);

    Serial.println(" V");

    if (nextCheckpointVoltage <= CUTOFF_VOLTAGE)
      return false;
  }

  return (voltage <= nextCheckpointVoltage);
}


// ============================================================
// START DIAGNOSTIC
// ============================================================

void startDiagnostic()
{
  checkpointNumber++;

  Serial.println();

  Serial.println("# ================================================");

  Serial.print("# DIAGNOSTIC CHECKPOINT ");

  Serial.println(checkpointNumber);

  Serial.println("# ================================================");

  Serial.print("# Trigger voltage = ");

  Serial.print(voltage, 4);

  Serial.println(" V");


  // Ensure load is ON for the ON measurement.

  loadON();

  delay(100);


  // First ON measurement attempt.

  bool onMeasurementValid = readINA219();


  // Retry once after 20 ms if first attempt fails.

  if (!onMeasurementValid)
  {
    Serial.println("# V_ON READ FAILED - RETRYING");

    delay(20);

    onMeasurementValid = readINA219();
  }


  // If both attempts fail, stop the experiment safely.

  if (!onMeasurementValid)
  {
    Serial.println("# V_ON RETRY FAILED");

    performSensorFaultShutdown();

    return;
  }


  diagnosticVon = voltage;

  diagnosticIon = current_mA;


  // Do not perform a diagnostic if the fresh ON reading
  // is already at or below the cutoff.

  if (diagnosticVon <= CUTOFF_VOLTAGE)
  {
    shutdownReason = "LOW_VOLTAGE_CONFIRMED";

    loadOFF();

    performCutoff();

    return;
  }


  Serial.print("# V_ON = ");

  printFloatOrN(diagnosticVon, 4);

  Serial.print(" V, I_ON = ");

  printFloatOrN(diagnosticIon, 3);

  Serial.println(" mA");


  // Hold temperature during relay transition.

  temperatureHold = true;


  // Turn load OFF.

  loadOFF();

  state = DIAGNOSTIC_OFF;

  diagnosticStartTime = millis();

  Serial.println("# LOAD OFF - temperature held");
}


// ============================================================
// COMPLETE OFF MEASUREMENT
// ============================================================

void completeDiagnosticOff()
{
  // Read INA219 after approximately 1 second OFF.

  bool offMeasurementValid = readINA219();

  // Retry once if first OFF reading fails.

  if (!offMeasurementValid)
  {
    Serial.println("# V_OFF READ FAILED - RETRYING");

    delay(20);

    offMeasurementValid = readINA219();
  }

  // If both OFF measurements fail, do not produce an
  // incomplete Rdyn record or resume discharge.

  if (!offMeasurementValid)
  {
    Serial.println("# V_OFF RETRY FAILED");

    performSensorFaultShutdown();

    return;
  }


  diagnosticVoff = voltage;

  diagnosticIoff = current_mA;


  Serial.print("# V_OFF = ");

  printFloatOrN(diagnosticVoff, 4);

  Serial.print(" V, I_OFF = ");

  printFloatOrN(diagnosticIoff, 3);

  Serial.println(" mA");


  // DYNAMIC RESISTANCE.

  if (!isnan(diagnosticVon) &&
      !isnan(diagnosticIon) &&
      !isnan(diagnosticVoff) &&
      !isnan(diagnosticIoff))
  {
    float deltaV =
        diagnosticVon - diagnosticVoff;

    float deltaI_A =
        (diagnosticIon - diagnosticIoff) / 1000.0;

    if (fabs(deltaI_A) >= 0.05)
    {
      diagnosticRdyn =
          fabs(deltaV / deltaI_A);
    }
    else
    {
      diagnosticRdyn = NAN;
    }
  }
  else
  {
    diagnosticRdyn = NAN;
  }


  Serial.print("# Rdyn = ");

  if (!isnan(diagnosticRdyn))
  {
    printFloatOrN(diagnosticRdyn, 4);

    Serial.println(" ohm");
  }
  else
  {
    Serial.println("N");
  }


  // MACHINE-READABLE CHECKPOINT RECORD.
  //
  // Format:
  // #CHECKPOINT,
  // number,
  // target_voltage,
  // millis,
  // V_on,
  // I_on,
  // V_off,
  // I_off,
  // Rdyn,
  // SOC,
  // discharged_Ah

  Serial.print("#CHECKPOINT,");

  Serial.print(checkpointNumber);

  Serial.print(",");

  printFloatOrN(nextCheckpointVoltage, 2);

  Serial.print(",");

  Serial.print(millis());

  Serial.print(",");

  printFloatOrN(diagnosticVon, 4);

  Serial.print(",");

  printFloatOrN(diagnosticIon, 3);

  Serial.print(",");

  printFloatOrN(diagnosticVoff, 4);

  Serial.print(",");

  printFloatOrN(diagnosticIoff, 3);

  Serial.print(",");

  printFloatOrN(diagnosticRdyn, 4);

  Serial.print(",");

  printFloatOrN(soc, 3);

  Serial.print(",");

  printFloatOrN(discharged_Ah, 6);

  Serial.println();


  // Move to restart.

  state = DIAGNOSTIC_RESTART;

  diagnosticStartTime = millis();

  Serial.println("# LOAD ON - restarting discharge");
}


// ============================================================
// RESTART LOAD
// ============================================================

void restartLoad()
{
  loadON();

  // Wait for relay closure and current stabilization.

  if (millis() - diagnosticStartTime <
      LOAD_SETTLE_TIME_MS)
  {
    return;
  }

  // Take a fresh measurement with load energized.
  // Do not use the previous no-load recovery voltage.

  if (!readINA219())
    return;

  if (fabs(current_mA) < MIN_LOAD_CURRENT_MA)
    return;


  // Advance one checkpoint step.

  if (checkpointSequenceInitialized)
  {
    nextCheckpointVoltage -= CHECKPOINT_STEP_V;

    nextCheckpointVoltage =
        round(nextCheckpointVoltage * 100.0) / 100.0;


    // Catch up if voltage has already crossed one or more
    // thresholds during the diagnostic OFF period.

    while (nextCheckpointVoltage > CUTOFF_VOLTAGE &&
           voltage <= nextCheckpointVoltage)
    {
      nextCheckpointVoltage -= CHECKPOINT_STEP_V;

      nextCheckpointVoltage =
          round(nextCheckpointVoltage * 100.0) / 100.0;
    }
  }


  temperatureHold = false;

  state = RUNNING;


  Serial.print("# FRESH LOADED VOLTAGE AFTER RESTART = ");

  Serial.print(voltage, 4);

  Serial.println(" V");


  if (nextCheckpointVoltage > CUTOFF_VOLTAGE)
  {
    Serial.print("# NEXT CHECKPOINT TARGET = ");

    Serial.print(nextCheckpointVoltage, 2);

    Serial.println(" V");
  }
  else
  {
    Serial.println(
      "# NO FURTHER DIAGNOSTIC CHECKPOINT ABOVE CUTOFF"
    );
  }


  Serial.println("# NORMAL DISCHARGE RESUMED");

  Serial.println("# TEMPERATURE SAMPLING RESUMED");

  Serial.println();
}


// ============================================================
// FINAL CUTOFF
// ============================================================

void performCutoff()
{
  if (cutoffLatched)
    return;

  cutoffLatched = true;

  loadOFF();

  state = CUTOFF;

  Serial.println();

  Serial.println("# ================================================");

  Serial.println("# BATTERY / TEMPERATURE CUTOFF REACHED");

  Serial.print("# SHUTDOWN REASON = ");

  Serial.println(shutdownReason);

  Serial.println("# ================================================");

  Serial.print("# Final voltage = ");

  Serial.print(voltage, 4);

  Serial.println(" V");

  Serial.print("# Final SOC = ");

  printFloatOrN(soc, 3);

  Serial.println(" %");

  Serial.print("# Discharged capacity = ");

  Serial.print(discharged_Ah, 6);

  Serial.println(" Ah");

  Serial.println("# LOAD DISCONNECTED");

  Serial.println("# DATASET 4 RUN COMPLETE");

  Serial.println("# ================================================");
}


// ============================================================
// INA219 SENSOR-FAULT SHUTDOWN
// ============================================================

void performSensorFaultShutdown()
{
  if (cutoffLatched)
    return;

  cutoffLatched = true;

  loadOFF();

  state = CUTOFF;

  Serial.println();

  Serial.println("# SENSOR FAULT SHUTDOWN");

  Serial.println(
    "# INA219 MEASUREMENT FAILED - LOAD DISCONNECTED"
  );

  Serial.println("# CHECK SENSOR WIRING BEFORE RESTARTING");

  Serial.println("# DATASET 4 RUN INCOMPLETE");
}


// ============================================================
// SETUP
// ============================================================

void setup()
{
  // Prevent relay click during boot.

  digitalWrite(RELAY_PIN, HIGH);

  pinMode(RELAY_PIN, OUTPUT);

  // Start with load OFF.

  loadOFF();

  Serial.begin(115200);

  delay(1000);

  Serial.println();

  Serial.println("# SYSTEM STARTING...");

  Wire.begin();

#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);
#endif


  // INA219 INITIALIZATION.

  if (initINA219())
  {
    Serial.println("# INA219 OK");
  }
  else
  {
    Serial.println("# ERROR: INA219 NOT FOUND");

    while (1)
    {
      loadOFF();

      delay(1000);
    }
  }


  // INITIAL TEMPERATURE READING.

  updateTemperature();


  // INITIAL VOLTAGE READING.

  if (!readINA219())
  {
    Serial.println("# ERROR: INITIAL VOLTAGE INVALID");

    while (1)
    {
      loadOFF();

      delay(1000);
    }
  }


  // CELL MUST BE ABOVE SOFTWARE CUTOFF.

  if (voltage <= CUTOFF_VOLTAGE)
  {
    Serial.println("# ERROR: BATTERY ALREADY BELOW CUTOFF");

    loadOFF();

    while (1)
    {
      delay(1000);
    }
  }


  // RESET SOC / CAPACITY COUNTERS.

  soc = INITIAL_SOC;

  discharged_Ah = 0.0;

  lastSocUpdate = millis();

  lastLogTime = millis();

  lastTempTime = millis();

  experimentStart = millis();


  printHeader();


  Serial.println();

  Serial.print("# START VOLTAGE = ");

  Serial.print(voltage, 4);

  Serial.println(" V");

  Serial.print("# START CELL TEMP = ");

  Serial.print(cellTemp, 2);

  Serial.println(" C");

  Serial.println("# INITIAL RELATIVE SOC = 100%");

  Serial.println("# LOAD ON");

  Serial.println("# CONTINUOUS DISCHARGE STARTED");

  Serial.println();


  // START CONTINUOUS DISCHARGE.

  loadON();

  loadOnTime = millis();

  state = RUNNING;
}


// ============================================================
// MAIN LOOP
// ============================================================

void loop()
{
  unsigned long now = millis();


  // CUTOFF STATE.

  if (cutoffLatched)
  {
    loadOFF();

    delay(1000);

    return;
  }


  // NORMAL MEASUREMENT.

  bool validMeasurement = readINA219();


  // INVALID INA219 READING HANDLING.

  if (validMeasurement)
  {
    consecutiveInvalidReadings = 0;
  }
  else
  {
    invalidVoltageCount++;

    if (consecutiveInvalidReadings <
        INVALID_READING_SHUTDOWN_COUNT)
    {
      consecutiveInvalidReadings++;
    }

    if (consecutiveInvalidReadings >=
        INVALID_READING_SHUTDOWN_COUNT)
    {
      performSensorFaultShutdown();

      return;
    }
  }


  // TEMPERATURE UPDATE.

  if (!temperatureHold &&
      now - lastTempTime >= TEMP_INTERVAL_MS)
  {
    lastTempTime = now;

    updateTemperature();
  }


  // SOC UPDATE.

  if (validMeasurement)
  {
    updateSOC();
  }


  // SAFETY CHECK.

  if (validMeasurement)
  {
    if (!safetyCheck())
    {
      performCutoff();

      return;
    }
  }


  // NORMAL RUNNING.

  if (state == RUNNING)
  {
    loadON();

    if (validMeasurement &&
        checkpointReached())
    {
      startDiagnostic();
    }
  }


  // DIAGNOSTIC OFF.

  else if (state == DIAGNOSTIC_OFF)
  {
    loadOFF();

    if (now - diagnosticStartTime >=
        DIAGNOSTIC_OFF_TIME_MS)
    {
      completeDiagnosticOff();
    }
  }


  // DIAGNOSTIC RESTART.

  else if (state == DIAGNOSTIC_RESTART)
  {
    restartLoad();
  }


  // PERIODIC DATA LOGGING.

  if (now - lastLogTime >= LOG_INTERVAL_MS)
  {
    lastLogTime = now;

    printData();
  }


  // LOOP DELAY.

  delay(20);
}
