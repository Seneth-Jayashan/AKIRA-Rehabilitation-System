 
/*
  AKIRA - Dual Sensor Hardware Test
  Board: Seeed XIAO ESP32-C3
  Sensor: MPU6050
  SDA: D4 (GPIO6)
  SCL: D5 (GPIO7)
  Sampling: 100 Hz

  Upload the same sketch to both devices.
  Device A: DEVICE_ID = "A"
  Device B: DEVICE_ID = "B"
*/

#include <Wire.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <esp_bt.h>

// =====================================
// DEVICE IDENTIFICATION
// =====================================

#define DEVICE_ID "A"   // Change to "B" for second XIAO
#define BLE_DEVICE_NAME "ESP32-REHAB-" DEVICE_ID

#define IMU_SERVICE_UUID           "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define IMU_DATA_CHAR_UUID         "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
#define DEVICE_STATUS_CHAR_UUID    "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

// =====================================
// PIN CONFIGURATION
// =====================================

#define SDA_PIN D4
#define SCL_PIN D5

// =====================================
// MPU6050 CONFIGURATION
// =====================================

#define MPU_ADDR_1 0x68
#define MPU_ADDR_2 0x69

#define REG_PWR_MGMT_1  0x6B
#define REG_SMPLRT_DIV  0x19
#define REG_CONFIG      0x1A
#define REG_GYRO_CONFIG 0x1B
#define REG_ACCEL_CONFIG 0x1C
#define REG_ACCEL_XOUT_H 0x3B
#define REG_WHO_AM_I    0x75

#define ACCEL_SCALE 16384.0f
#define GYRO_SCALE  131.0f

// =====================================
// SAMPLING CONFIGURATION
// =====================================

#define SAMPLE_RATE_HZ 100
#define SAMPLE_INTERVAL_US 10000UL

#define CALIBRATION_SAMPLES 500

// =====================================
// GLOBAL VARIABLES
// =====================================

uint8_t mpuAddress = 0;

float gyroOffsetX = 0;
float gyroOffsetY = 0;
float gyroOffsetZ = 0;

float gyroStdX = 0;
float gyroStdY = 0;
float gyroStdZ = 0;

uint32_t previousSampleUs = 0;
uint32_t nextSampleUs = 0;

bool sensorReady = false;

// BLE State
BLEServer *pServer = nullptr;
BLECharacteristic *pImuDataChar = nullptr;
BLECharacteristic *pStatusChar = nullptr;
volatile bool deviceConnected = false;
bool oldDeviceConnected = false;

struct __attribute__((packed)) ImuBlePacket {
  uint32_t timestampMs;
  float ax;
  float ay;
  float az;
  float gx;
  float gy;
  float gz;
};

class AkiraServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *server) override {
    deviceConnected = true;
  }
  void onDisconnect(BLEServer *server) override {
    deviceConnected = false;
  }
};

// Raw sensor readings
int16_t axRaw, ayRaw, azRaw;
int16_t gxRaw, gyRaw, gzRaw;

// =====================================
// I2C FUNCTIONS
// =====================================

bool deviceExists(uint8_t address) {

  Wire.beginTransmission(address);

  return Wire.endTransmission() == 0;
}

bool writeRegister(uint8_t reg, uint8_t value) {

  Wire.beginTransmission(mpuAddress);

  Wire.write(reg);
  Wire.write(value);

  return Wire.endTransmission() == 0;
}

bool readRegisters(uint8_t reg, uint8_t count,
                   uint8_t *buffer) {

  Wire.beginTransmission(mpuAddress);
  Wire.write(reg);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  uint8_t received =
    Wire.requestFrom(mpuAddress, count);

  if (received != count) {
    return false;
  }

  for (uint8_t i = 0; i < count; i++) {
    buffer[i] = Wire.read();
  }

  return true;
}

// =====================================
// DETECT MPU6050
// =====================================

bool detectMPU() {

  if (deviceExists(MPU_ADDR_1)) {
    mpuAddress = MPU_ADDR_1;
  }
  else if (deviceExists(MPU_ADDR_2)) {
    mpuAddress = MPU_ADDR_2;
  }
  else {
    return false;
  }

  uint8_t whoAmI = 0;

  if (!readRegisters(REG_WHO_AM_I, 1, &whoAmI)) {
    return false;
  }

  Serial.print("MPU ADDRESS: 0x");
  Serial.println(mpuAddress, HEX);

  Serial.print("WHO_AM_I: 0x");
  Serial.println(whoAmI, HEX);

  return true;
}

// =====================================
// INITIALIZE MPU6050
// =====================================

bool initializeMPU() {

  // Wake up sensor
  if (!writeRegister(REG_PWR_MGMT_1, 0x00)) {
    return false;
  }

  delay(100);

  // Digital low-pass filter
  if (!writeRegister(REG_CONFIG, 0x03)) {
    return false;
  }

  // 100 Hz output rate:
  // 1000 / (1 + 9) = 100 Hz
  if (!writeRegister(REG_SMPLRT_DIV, 0x09)) {
    return false;
  }

  // Gyroscope: +/- 250 degrees/sec
  if (!writeRegister(REG_GYRO_CONFIG, 0x00)) {
    return false;
  }

  // Accelerometer: +/- 2g
  if (!writeRegister(REG_ACCEL_CONFIG, 0x00)) {
    return false;
  }

  delay(100);

  return true;
}

// =====================================
// READ RAW SENSOR DATA
// =====================================

bool readMPU() {

  uint8_t data[14];

  if (!readRegisters(REG_ACCEL_XOUT_H, 14, data)) {
    return false;
  }

  axRaw = (int16_t)((data[0] << 8) | data[1]);
  ayRaw = (int16_t)((data[2] << 8) | data[3]);
  azRaw = (int16_t)((data[4] << 8) | data[5]);

  gxRaw = (int16_t)((data[8] << 8) | data[9]);
  gyRaw = (int16_t)((data[10] << 8) | data[11]);
  gzRaw = (int16_t)((data[12] << 8) | data[13]);

  return true;
}

// =====================================
// GYROSCOPE CALIBRATION
// =====================================

void calibrateGyroscope() {

  Serial.println();
  Serial.println("================================");
  Serial.println("GYROSCOPE CALIBRATION");
  Serial.println("================================");

  Serial.println("Keep sensor completely stationary.");
  Serial.println("Collecting 500 samples...");
  Serial.println("Calibration duration: approximately 5 seconds.");

  double sumX = 0;
  double sumY = 0;
  double sumZ = 0;

  double sumSqX = 0;
  double sumSqY = 0;
  double sumSqZ = 0;

  uint32_t target = micros();

  for (int i = 0; i < CALIBRATION_SAMPLES; i++) {

    while ((int32_t)(micros() - target) < 0) {
      delayMicroseconds(50);
    }

    target += SAMPLE_INTERVAL_US;

    if (!readMPU()) {
      Serial.println("ERROR: Sensor read failed during calibration.");
      sensorReady = false;
      return;
    }

    sumX += gxRaw;
    sumY += gyRaw;
    sumZ += gzRaw;

    sumSqX += (double)gxRaw * gxRaw;
    sumSqY += (double)gyRaw * gyRaw;
    sumSqZ += (double)gzRaw * gzRaw;
  }

  gyroOffsetX = sumX / CALIBRATION_SAMPLES;
  gyroOffsetY = sumY / CALIBRATION_SAMPLES;
  gyroOffsetZ = sumZ / CALIBRATION_SAMPLES;

  double varianceX =
    (sumSqX / CALIBRATION_SAMPLES) -
    (gyroOffsetX * gyroOffsetX);

  double varianceY =
    (sumSqY / CALIBRATION_SAMPLES) -
    (gyroOffsetY * gyroOffsetY);

  double varianceZ =
    (sumSqZ / CALIBRATION_SAMPLES) -
    (gyroOffsetZ * gyroOffsetZ);

  gyroStdX = sqrt(max(0.0, varianceX)) / GYRO_SCALE;
  gyroStdY = sqrt(max(0.0, varianceY)) / GYRO_SCALE;
  gyroStdZ = sqrt(max(0.0, varianceZ)) / GYRO_SCALE;

  Serial.println();
  Serial.println("CALIBRATION COMPLETE");

  Serial.printf("Offset X: %.2f raw counts\n", gyroOffsetX);
  Serial.printf("Offset Y: %.2f raw counts\n", gyroOffsetY);
  Serial.printf("Offset Z: %.2f raw counts\n", gyroOffsetZ);

  Serial.println();
  Serial.println("Calibration noise (standard deviation):");

  Serial.printf("Gyro X: %.3f deg/s\n", gyroStdX);
  Serial.printf("Gyro Y: %.3f deg/s\n", gyroStdY);
  Serial.printf("Gyro Z: %.3f deg/s\n", gyroStdZ);

  if (gyroStdX > 2.0 ||
      gyroStdY > 2.0 ||
      gyroStdZ > 2.0) {

    Serial.println("WARNING: Movement or vibration detected.");
    Serial.println("Consider repeating calibration.");
  }
  else {
    Serial.println("Stationary calibration check: GOOD");
  }
}

// =====================================
// SETUP
// =====================================

void initBLE() {
  BLEDevice::init(BLE_DEVICE_NAME);
  // Reduce peak TX current draw for stable battery operation (0 dBm is ideal for 2-5m range)
  esp_ble_tx_power_set(ESP_BLE_PWR_TYPE_DEFAULT, ESP_PWR_LVL_N0);
  esp_ble_tx_power_set(ESP_BLE_PWR_TYPE_ADV, ESP_PWR_LVL_N0);
  BLEDevice::setMTU(247);
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new AkiraServerCallbacks());

  BLEService *pService = pServer->createService(IMU_SERVICE_UUID);
  pImuDataChar = pService->createCharacteristic(
    IMU_DATA_CHAR_UUID,
    BLECharacteristic::PROPERTY_NOTIFY
  );
  pImuDataChar->addDescriptor(new BLE2902());

  pStatusChar = pService->createCharacteristic(
    DEVICE_STATUS_CHAR_UUID,
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  pStatusChar->addDescriptor(new BLE2902());
  uint8_t initialStatus = 100;
  pStatusChar->setValue(&initialStatus, 1);

  pService->start();
  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(IMU_SERVICE_UUID);
  pAdvertising->setScanResponse(true);
  pAdvertising->setMinPreferred(0x06);
  BLEDevice::startAdvertising();

  Serial.print("BLE Advertising started as: ");
  Serial.println(BLE_DEVICE_NAME);
}

void setup() {

  Serial.begin(115200);

#ifdef LED_BUILTIN
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, HIGH);
#endif

  delay(1000);

  // Start BLE immediately so the mobile app can discover the device right away
  initBLE();

  Serial.println();
  Serial.println("====================================");
  Serial.println("AKIRA MPU6050 HARDWARE TEST");
  Serial.println("====================================");

  Serial.print("DEVICE ID: ");
  Serial.println(DEVICE_ID);

  Serial.println("Board: XIAO ESP32-C3");
  Serial.println("SDA: D4");
  Serial.println("SCL: D5");
  Serial.println("Target sampling: 100 Hz");

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  delay(200);

  Serial.println();
  Serial.println("Searching for MPU6050...");

  if (!detectMPU()) {

    Serial.println("ERROR: MPU6050 NOT FOUND!");
    Serial.println("Check SDA, SCL, VCC and GND.");

    while (true) {
      delay(1000);
    }
  }

  Serial.println("MPU6050 DETECTED!");

  if (!initializeMPU()) {

    Serial.println("ERROR: MPU INITIALIZATION FAILED!");

    while (true) {
      delay(1000);
    }
  }

  Serial.println("MPU6050 INITIALIZED!");

  sensorReady = true;

  calibrateGyroscope();

  if (!sensorReady) {
    Serial.println("Sensor initialization failed.");
    while (true) {
      delay(1000);
    }
  }

  Serial.println();
  Serial.println("====================================");
  Serial.println("STARTING SENSOR DATA COLLECTION");
  Serial.println("====================================");

  Serial.println(
    "Device,Timestamp_ms,AccX_g,AccY_g,AccZ_g,"
    "GyroX_dps,GyroY_dps,GyroZ_dps,Interval_us,AccMagnitude_g"
  );

  previousSampleUs = micros();
  nextSampleUs = previousSampleUs;
}

// =====================================
// MAIN LOOP - 100 HZ
// =====================================

void loop() {

  if (!sensorReady) {
    return;
  }

  // Wait for next sample
  while ((int32_t)(micros() - nextSampleUs) < 0) {
    delayMicroseconds(50);
  }

  uint32_t currentUs = micros();

  uint32_t intervalUs = currentUs - previousSampleUs;

  previousSampleUs = currentUs;

  nextSampleUs += SAMPLE_INTERVAL_US;

  if (!readMPU()) {
    Serial.println("ERROR: MPU6050 READ FAILED");
    return;
  }

  // Accelerometer conversion
  float accX = axRaw / ACCEL_SCALE;
  float accY = ayRaw / ACCEL_SCALE;
  float accZ = azRaw / ACCEL_SCALE;

  // Gyroscope conversion + bias correction
  float gyroX =
    (gxRaw - gyroOffsetX) / GYRO_SCALE;

  float gyroY =
    (gyRaw - gyroOffsetY) / GYRO_SCALE;

  float gyroZ =
    (gzRaw - gyroOffsetZ) / GYRO_SCALE;

  // Acceleration magnitude
  float accMagnitude =
    sqrt(accX * accX +
         accY * accY +
         accZ * accZ);

  uint32_t nowMs = millis();

  // Send 28-byte binary packet over BLE if connected
  if (deviceConnected && pImuDataChar != nullptr) {
    ImuBlePacket pkt;
    pkt.timestampMs = nowMs;
    pkt.ax = accX;
    pkt.ay = accY;
    pkt.az = accZ;
    pkt.gx = gyroX;
    pkt.gy = gyroY;
    pkt.gz = gyroZ;
    pImuDataChar->setValue(reinterpret_cast<uint8_t *>(&pkt), sizeof(ImuBlePacket));
    pImuDataChar->notify();
  }

  // Handle BLE reconnection advertising
  if (!deviceConnected && oldDeviceConnected) {
    delay(50);
    pServer->startAdvertising();
    oldDeviceConnected = deviceConnected;
  }
  if (deviceConnected && !oldDeviceConnected) {
    oldDeviceConnected = deviceConnected;
  }

#ifdef LED_BUILTIN
  // Solid ON when BLE connected, slow blink when advertising
  if (deviceConnected) {
    digitalWrite(LED_BUILTIN, LOW);
  } else {
    digitalWrite(LED_BUILTIN, ((nowMs / 500) % 2 == 0) ? LOW : HIGH);
  }
#endif

  // CSV output
  Serial.printf(
    "%s,%lu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%lu,%.4f\n",

    DEVICE_ID,

    (unsigned long)nowMs,

    accX,
    accY,
    accZ,

    gyroX,
    gyroY,
    gyroZ,

    (unsigned long)intervalUs,

    accMagnitude
  );
}
