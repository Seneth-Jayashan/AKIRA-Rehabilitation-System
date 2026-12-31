package com.rehabresearch.datacollector.ble

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanFilter
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.content.pm.PackageManager
import android.location.LocationManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.ParcelUuid
import android.util.Log
import androidx.core.content.ContextCompat
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import javax.inject.Inject
import javax.inject.Singleton

/**
 * Owns the entire BLE lifecycle: scan -> connect -> discover services ->
 * subscribe to the IMU characteristic -> stream parsed packets out as a Flow.
 *
 * This class deliberately does NOT touch Room or any recording session logic —
 * it only knows about Bluetooth. RecordingViewModel is responsible for turning
 * the packet stream into stored SensorReadingEntity rows. Keeping these
 * separate means the BLE code can be tested/reused independent of storage.
 */
@SuppressLint("MissingPermission") // caller or hasRequiredPermissions() checks runtime permissions
@Singleton
class BleManager @Inject constructor(
    private val context: Context
) {
    private val bluetoothManager = context.getSystemService(Context.BLUETOOTH_SERVICE) as BluetoothManager
    private val adapter: BluetoothAdapter? get() = bluetoothManager.adapter
    private val mainHandler = Handler(Looper.getMainLooper())

    private val gattBySlot = mutableMapOf<DeviceSlot, BluetoothGatt?>()
    private val trackerBySlot = mapOf(
        DeviceSlot.A to PacketStatsTracker(targetHz = 100),
        DeviceSlot.B to PacketStatsTracker(targetHz = 100)
    )
    private val latestPacketBySlot = mutableMapOf<DeviceSlot, ImuPacket?>()
    private val slotBootEpochOffsetMs = mutableMapOf<DeviceSlot, Long>()
    private var lastEmittedTimestampMs: Long = 0L

    private val _dualConnectionState = MutableStateFlow(DualBleConnectionState())
    val dualConnectionState: StateFlow<DualBleConnectionState> = _dualConnectionState.asStateFlow()

    private val _connectionState = MutableStateFlow<BleConnectionState>(BleConnectionState.Disconnected)
    val connectionState: StateFlow<BleConnectionState> = _connectionState.asStateFlow()

    private val _isScanning = MutableStateFlow(false)
    val isScanning: StateFlow<Boolean> = _isScanning.asStateFlow()

    private val _discoveredDevices = MutableStateFlow<List<DiscoveredBleDevice>>(emptyList())
    val discoveredDevices: StateFlow<List<DiscoveredBleDevice>> = _discoveredDevices.asStateFlow()

    private val _linkStatsA = MutableStateFlow(BleLinkStats())
    val linkStatsA: StateFlow<BleLinkStats> = _linkStatsA.asStateFlow()

    private val _linkStatsB = MutableStateFlow(BleLinkStats())
    val linkStatsB: StateFlow<BleLinkStats> = _linkStatsB.asStateFlow()

    private val _linkStats = MutableStateFlow(BleLinkStats())
    val linkStats: StateFlow<BleLinkStats> = _linkStats.asStateFlow()

    // SharedFlow (not StateFlow) because we want every packet delivered, not just the latest
    private val _imuPackets = MutableSharedFlow<ImuPacket>(extraBufferCapacity = 256)
    val imuPackets = _imuPackets.asSharedFlow()

    val isBluetoothEnabled: Boolean get() = adapter?.isEnabled == true

    /** Check if runtime permissions for BLE scanning are granted. */
    fun hasRequiredPermissions(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ContextCompat.checkSelfPermission(context, Manifest.permission.BLUETOOTH_SCAN) == PackageManager.PERMISSION_GRANTED &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
        } else {
            ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED ||
            ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        }
    }

    /** Check if system Location Services are enabled (required for BLE discovery on Xiaomi/MIUI and Android <= 11) */
    fun isLocationEnabled(): Boolean {
        val locationManager = context.getSystemService(Context.LOCATION_SERVICE) as? LocationManager ?: return false
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            locationManager.isLocationEnabled
        } else {
            @Suppress("DEPRECATION")
            val mode = android.provider.Settings.Secure.getInt(
                context.contentResolver,
                android.provider.Settings.Secure.LOCATION_MODE,
                android.provider.Settings.Secure.LOCATION_MODE_OFF
            )
            mode != android.provider.Settings.Secure.LOCATION_MODE_OFF
        }
    }

    fun isTargetName(name: String?): Boolean {
        if (name == null) return false
        return name.startsWith(BleConstants.DEVICE_NAME_PREFIX, ignoreCase = true) ||
               name.contains("ESP32", ignoreCase = true) ||
               name.contains("REHAB", ignoreCase = true) ||
               name.contains("AKIRA", ignoreCase = true)
    }

    /**
     * Inspects paired/bonded Bluetooth devices in the Android OS and any devices
     * currently connected to GATT profiles. This guarantees that if the ESP32 was
     * paired in phone settings or connected in nRF Connect, it appears immediately.
     */
    fun loadBondedAndConnectedDevices() {
        val currentAdapter = adapter ?: return
        try {
            val bonded = currentAdapter.bondedDevices ?: emptySet()
            val connected = try {
                bluetoothManager.getConnectedDevices(BluetoothProfile.GATT) ?: emptyList()
            } catch (e: Exception) {
                emptyList()
            }

            val allKnown = (bonded + connected).distinctBy { it.address }
            if (allKnown.isNotEmpty()) {
                val currentList = _discoveredDevices.value.toMutableList()
                for (device in allKnown) {
                    val name = runCatching { device.name }.getOrNull() ?: "Paired Device (${device.address.takeLast(5)})"
                    val isTarget = isTargetName(name)
                    val isConnectedInOurApp = gattBySlot.values.any { it?.device?.address == device.address }
                    val isConnectedElsewhere = !isConnectedInOurApp && connected.any { it.address == device.address }
                    val existingIndex = currentList.indexOfFirst { it.address == device.address }
                    val item = DiscoveredBleDevice(
                        name = name,
                        address = device.address,
                        rssi = if (existingIndex >= 0) currentList[existingIndex].rssi else -55,
                        isTarget = isTarget,
                        isBonded = bonded.any { it.address == device.address },
                        isConnectedElsewhere = isConnectedElsewhere
                    )
                    if (existingIndex >= 0) {
                        currentList[existingIndex] = item
                    } else {
                        currentList.add(item)
                    }
                }
                currentList.sortWith(
                    compareByDescending<DiscoveredBleDevice> { it.isTarget }
                        .thenByDescending { it.isBonded }
                        .thenByDescending { it.rssi }
                )
                _discoveredDevices.value = currentList
            }
        } catch (e: SecurityException) {
            Log.w(BleConstants.LOG_TAG, "SecurityException loading bonded devices", e)
        }
    }

    private val scanTimeoutRunnable = Runnable {
        if (_isScanning.value) {
            Log.w(BleConstants.LOG_TAG, "Scan completed after ${BleConstants.SCAN_TIMEOUT_MILLIS}ms")
            stopScan()
            val foundCount = _discoveredDevices.value.size
            if (foundCount == 0 && !_dualConnectionState.value.isAnyConnected) {
                val locHint = if (!isLocationEnabled()) " Note: Location (GPS) is currently OFF. Xiaomi/MIUI requires Location ON to discover BLE devices." else ""
                _connectionState.value = BleConnectionState.Error(
                    "No BLE devices found within range.$locHint If ESP32 is connected in nRF Connect, please tap DISCONNECT in nRF Connect."
                )
            }
        }
    }

    fun startScan() {
        val currentAdapter = adapter
        if (currentAdapter == null) {
            _connectionState.value = BleConnectionState.Error("Bluetooth hardware is not available on this device")
            return
        }
        if (!currentAdapter.isEnabled) {
            _connectionState.value = BleConnectionState.Error("Bluetooth is turned OFF. Please enable Bluetooth to search for sensors.")
            return
        }

        // Verify runtime permissions before starting scan
        if (!hasRequiredPermissions()) {
            _connectionState.value = BleConnectionState.Error("Bluetooth scan permission is required. Please grant permissions in app settings.")
            return
        }

        // Stop any previous scan session cleanly
        stopScan()

        // Clear previous discoveries for a fresh scan and load bonded devices
        _discoveredDevices.value = emptyList()
        loadBondedAndConnectedDevices()

        val bleScanner = currentAdapter.bluetoothLeScanner
        if (bleScanner == null) {
            _connectionState.value = BleConnectionState.Error("Bluetooth LE scanner unavailable. Try toggling Bluetooth.")
            return
        }

        _isScanning.value = true
        if (!_dualConnectionState.value.isAnyConnected) {
            _connectionState.value = BleConnectionState.Scanning
        }
        Log.i(BleConstants.LOG_TAG, "Starting BLE scan (Low Latency)... Location enabled: ${isLocationEnabled()}")

        val settings = ScanSettings.Builder()
            .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
            .setReportDelay(0)
            .build()

        try {
            // Unfiltered scan with in-code filtering allows discovering devices even if
            // the name or service UUID is delivered across separate advertisement / scan response packets.
            bleScanner.startScan(null, settings, scanCallback)
        } catch (e: SecurityException) {
            Log.e(BleConstants.LOG_TAG, "SecurityException starting BLE scan", e)
            _connectionState.value = BleConnectionState.Error("Bluetooth scan permission denied. Please grant permissions in app settings.")
            return
        } catch (e: Exception) {
            Log.e(BleConstants.LOG_TAG, "Exception starting BLE scan", e)
            _connectionState.value = BleConnectionState.Error("Failed to start scan: ${e.message}")
            return
        }

        mainHandler.removeCallbacks(scanTimeoutRunnable)
        mainHandler.postDelayed(scanTimeoutRunnable, BleConstants.SCAN_TIMEOUT_MILLIS)
    }

    fun stopScan() {
        mainHandler.removeCallbacks(scanTimeoutRunnable)
        _isScanning.value = false
        try {
            adapter?.bluetoothLeScanner?.stopScan(scanCallback)
        } catch (e: Exception) {
            Log.w(BleConstants.LOG_TAG, "Error stopping scan: ${e.message}")
        }
        if (_connectionState.value is BleConnectionState.Scanning) {
            _connectionState.value = BleConnectionState.Disconnected
        }
    }

    private val scanCallback = object : ScanCallback() {
        override fun onScanResult(callbackType: Int, result: ScanResult) {
            processScanResult(result)
        }

        override fun onBatchScanResults(results: MutableList<ScanResult>) {
            for (result in results) {
                processScanResult(result)
            }
        }

        override fun onScanFailed(errorCode: Int) {
            _isScanning.value = false
            val message = when (errorCode) {
                SCAN_FAILED_ALREADY_STARTED -> "Scan already in progress. Retrying..."
                SCAN_FAILED_APPLICATION_REGISTRATION_FAILED -> "Bluetooth stack registration error. Please toggle Bluetooth."
                SCAN_FAILED_INTERNAL_ERROR -> "Internal Bluetooth error. Please toggle Bluetooth."
                SCAN_FAILED_FEATURE_UNSUPPORTED -> "BLE scanning unsupported on this hardware."
                SCAN_FAILED_OUT_OF_HARDWARE_RESOURCES -> "Out of Bluetooth hardware resources. Close other BLE apps and retry."
                else -> "Scan failed (error code $errorCode)"
            }
            Log.e(BleConstants.LOG_TAG, "BLE scan failed: $message (code $errorCode)")
            _connectionState.value = BleConnectionState.Error(message)
        }
    }

    private fun processScanResult(result: ScanResult) {
        val device = result.device
        val scanRecord = result.scanRecord

        // CRITICAL FIX: device.name is often null on first discovery before OS bonding/caching.
        // The advertised local name is stored in scanRecord.deviceName.
        val advertisedName = scanRecord?.deviceName ?: runCatching { device.name }.getOrNull()

        // Check if advertisement contains our target IMU Service UUID
        val hasMatchingServiceUuid = scanRecord?.serviceUuids?.any {
            it.uuid == BleConstants.IMU_SERVICE_UUID
        } == true

        // Check if advertised name matches prefix or contains ESP32 / REHAB / AKIRA (case-insensitive)
        val matchesName = advertisedName != null && (
            advertisedName.startsWith(BleConstants.DEVICE_NAME_PREFIX, ignoreCase = true) ||
            advertisedName.contains("ESP32", ignoreCase = true) ||
            advertisedName.contains("REHAB", ignoreCase = true) ||
            advertisedName.contains("AKIRA", ignoreCase = true)
        )

        val isTarget = matchesName || hasMatchingServiceUuid
        val resolvedName = advertisedName ?: (if (isTarget) "ESP32-REHAB Sensor" else "BLE Device (${device.address.takeLast(5)})")

        // Update the live discovered devices list
        val currentList = _discoveredDevices.value.toMutableList()
        val existingIndex = currentList.indexOfFirst { it.address == device.address }
        val updatedItem = DiscoveredBleDevice(
            name = if (advertisedName != null) advertisedName else if (existingIndex >= 0) currentList[existingIndex].name else resolvedName,
            address = device.address,
            rssi = result.rssi,
            isTarget = isTarget
        )

        if (existingIndex >= 0) {
            currentList[existingIndex] = updatedItem
        } else {
            currentList.add(updatedItem)
        }

        // Sort: target devices at the top, then strongest signal (RSSI descending)
        currentList.sortWith(
            compareByDescending<DiscoveredBleDevice> { it.isTarget }
                .thenByDescending { it.rssi }
        )
        _discoveredDevices.value = currentList

        if (isTarget) {
            Log.i(BleConstants.LOG_TAG, "Discovered target BLE device: '$resolvedName' [${device.address}] RSSI: ${result.rssi} dBm")
            if (_connectionState.value is BleConnectionState.Scanning) {
                _connectionState.value = BleConnectionState.DeviceFound(
                    name = resolvedName,
                    address = device.address,
                    rssi = result.rssi
                )
            }
        }
    }

    private fun updateSlotState(slot: DeviceSlot, state: BleConnectionState) {
        val current = _dualConnectionState.value
        val updated = when (slot) {
            DeviceSlot.A -> current.copy(deviceA = state)
            DeviceSlot.B -> current.copy(deviceB = state)
        }
        _dualConnectionState.value = updated
        // Keep legacy single connectionState in sync for backward compatibility
        _connectionState.value = when {
            updated.deviceA is BleConnectionState.Connected -> updated.deviceA
            updated.deviceB is BleConnectionState.Connected -> updated.deviceB
            updated.deviceA !is BleConnectionState.Disconnected -> updated.deviceA
            updated.deviceB !is BleConnectionState.Disconnected -> updated.deviceB
            else -> BleConnectionState.Disconnected
        }
    }

    fun connect(deviceAddress: String, slot: DeviceSlot? = null) {
        stopScan()
        val device: BluetoothDevice = adapter?.getRemoteDevice(deviceAddress) ?: run {
            _connectionState.value = BleConnectionState.Error("Unknown device address")
            return
        }
        val discoveredName = _discoveredDevices.value.firstOrNull { it.address == deviceAddress }?.name
        val resolvedName = discoveredName ?: runCatching { device.name }.getOrNull()
        val targetSlot = slot ?: inferSlot(deviceAddress, resolvedName)

        gattBySlot[targetSlot]?.disconnect()
        gattBySlot[targetSlot]?.close()
        gattBySlot[targetSlot] = null
        latestPacketBySlot.remove(targetSlot)
        slotBootEpochOffsetMs.remove(targetSlot)
        trackerBySlot[targetSlot]?.reset()

        updateSlotState(targetSlot, BleConnectionState.Connecting)
        gattBySlot[targetSlot] = device.connectGatt(
            context,
            false,
            createGattCallback(targetSlot),
            BluetoothDevice.TRANSPORT_LE
        )
    }

    private fun inferSlot(deviceAddress: String, deviceName: String?): DeviceSlot {
        // If this MAC is already active in a slot, reuse that slot
        if (gattBySlot[DeviceSlot.A]?.device?.address == deviceAddress) return DeviceSlot.A
        if (gattBySlot[DeviceSlot.B]?.device?.address == deviceAddress) return DeviceSlot.B

        val stateA = _dualConnectionState.value.deviceA
        val stateB = _dualConnectionState.value.deviceB
        val aFree = stateA is BleConnectionState.Disconnected || stateA is BleConnectionState.Error
        val bFree = stateB is BleConnectionState.Disconnected || stateB is BleConnectionState.Error

        val name = deviceName?.uppercase() ?: ""
        return when {
            (name.endsWith("-B") || name.endsWith("_B") || name.endsWith(" B")) && bFree -> DeviceSlot.B
            (name.endsWith("-A") || name.endsWith("_A") || name.endsWith(" A")) && aFree -> DeviceSlot.A
            aFree -> DeviceSlot.A
            bFree -> DeviceSlot.B
            else -> DeviceSlot.B
        }
    }

    fun disconnect(slot: DeviceSlot) {
        gattBySlot[slot]?.disconnect()
        gattBySlot[slot]?.close()
        gattBySlot[slot] = null
        latestPacketBySlot.remove(slot)
        slotBootEpochOffsetMs.remove(slot)
        updateSlotState(slot, BleConnectionState.Disconnected)
    }

    fun disconnect() {
        disconnect(DeviceSlot.A)
        disconnect(DeviceSlot.B)
    }

    private fun createGattCallback(slot: DeviceSlot): BluetoothGattCallback = object : BluetoothGattCallback() {
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
            when (newState) {
                BluetoothProfile.STATE_CONNECTED -> {
                    Log.d("BLE", "[${slot.label}] Connected")
                    g.requestMtu(BleConstants.MTU_SIZE)
                }
                BluetoothProfile.STATE_DISCONNECTED -> {
                    updateSlotState(slot, BleConnectionState.Disconnected)
                    latestPacketBySlot.remove(slot)
                    slotBootEpochOffsetMs.remove(slot)
                    g.close()
                    if (gattBySlot[slot] == g) {
                        gattBySlot[slot] = null
                    }
                }
            }
        }

        override fun onMtuChanged(
            gatt: BluetoothGatt,
            mtu: Int,
            status: Int
        ) {

            Log.d("BLE", "MTU = $mtu")

            updateSlotState(slot, BleConnectionState.DiscoveringServices)
            gatt.discoverServices()
        }

        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            Log.d("BLE", "Services discovered")
            if (status != BluetoothGatt.GATT_SUCCESS) {
                updateSlotState(slot, BleConnectionState.Error("Service discovery failed"))
                return
            }
            val service = g.getService(BleConstants.IMU_SERVICE_UUID)
            val characteristic = service?.getCharacteristic(BleConstants.IMU_DATA_CHARACTERISTIC_UUID)
            Log.d(
                "BLE",
                "Characteristic = ${characteristic?.uuid}"
            )
            if (characteristic == null) {
                updateSlotState(slot, BleConnectionState.Error("IMU characteristic not found — check firmware UUIDs"))
                return
            }
            updateSlotState(slot, BleConnectionState.EnablingNotifications)
            subscribeToNotifications(g, characteristic)
            // NOTE: we deliberately do NOT set Connected here. The descriptor write to
            // enable notifications is async — declaring "Connected" before it actually
            // succeeds would show a green light on screen while packets might still be
            // silently not flowing. onDescriptorWrite() below is the real signal.
        }
        override fun onDescriptorWrite(
            gatt: BluetoothGatt,
            descriptor: android.bluetooth.BluetoothGattDescriptor,
            status: Int
        ) {
            super.onDescriptorWrite(gatt, descriptor, status)

            if (status == BluetoothGatt.GATT_SUCCESS) {

                Log.d(
                    "BLE",
                    "Notification descriptor written successfully"
                )

                updateSlotState(
                    slot,
                    BleConnectionState.Connected(
                        name = gatt.device.name ?: "AKIRA-${slot.name}",
                        address = gatt.device.address
                    )
                )

            } else {

                Log.e(
                    "BLE",
                    "Descriptor write failed : $status"
                )

                updateSlotState(slot, BleConnectionState.Error("Failed to enable notifications (status $status)"))
            }
        }

        // NOTE: this 3-arg onCharacteristicChanged(gatt, characteristic, value) overload is
        // API 33+. Since minSdk is 26, also override the legacy 2-arg version below and read
        // characteristic.value there; guard with Build.VERSION.SDK_INT so only one path fires
        // per device (the legacy callback is unused when the framework calls the new one).
        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            value: ByteArray
        ) {
            handleIncomingPacket(value)
        }

        @Deprecated("Kept for API < 33 devices; framework calls this instead of the 3-arg overload")
        @Suppress("DEPRECATION", "OVERRIDE_DEPRECATION")
        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic
        ) {
            handleIncomingPacket(characteristic.value ?: return)
        }

        private fun alignTimestamp(slot: DeviceSlot, rawTimestampMs: Long): Long {
            val now = System.currentTimeMillis()
            val existingOffset = slotBootEpochOffsetMs[slot]
            val offset = if (existingOffset == null || kotlin.math.abs((existingOffset + rawTimestampMs) - now) > 2000L) {
                (now - rawTimestampMs).also { slotBootEpochOffsetMs[slot] = it }
            } else {
                existingOffset
            }
            val alignedTs = maxOf(offset + rawTimestampMs, lastEmittedTimestampMs + 1L)
            lastEmittedTimestampMs = alignedTs
            return alignedTs
        }

        private fun handleIncomingPacket(value: ByteArray) {
            val packet = ImuPacketParser.parse(value) ?: return

            if (packet.isDualSensor) {
                val alignedTs = alignTimestamp(slot, packet.timestampMillis)
                _imuPackets.tryEmit(packet.copy(timestampMillis = alignedTs))
            } else {
                latestPacketBySlot[slot] = packet
                val dualState = _dualConnectionState.value
                val bothActive = dualState.deviceA is BleConnectionState.Connected &&
                    dualState.deviceB is BleConnectionState.Connected &&
                    latestPacketBySlot[DeviceSlot.A] != null
                if (!(bothActive && slot != DeviceSlot.A)) {
                    val pktA = latestPacketBySlot[DeviceSlot.A]
                    val pktB = latestPacketBySlot[DeviceSlot.B]
                    val alignedTs = alignTimestamp(slot, packet.timestampMillis)
                    val merged = ImuPacket(
                        timestampMillis = alignedTs,
                        s1Ax = pktA?.s1Ax ?: 0f,
                        s1Ay = pktA?.s1Ay ?: 0f,
                        s1Az = pktA?.s1Az ?: 0f,
                        s1Gx = pktA?.s1Gx ?: 0f,
                        s1Gy = pktA?.s1Gy ?: 0f,
                        s1Gz = pktA?.s1Gz ?: 0f,
                        s2Ax = pktB?.s1Ax ?: 0f,
                        s2Ay = pktB?.s1Ay ?: 0f,
                        s2Az = pktB?.s1Az ?: 0f,
                        s2Gx = pktB?.s1Gx ?: 0f,
                        s2Gy = pktB?.s1Gy ?: 0f,
                        s2Gz = pktB?.s1Gz ?: 0f,
                        isDualSensor = pktA != null && pktB != null
                    )
                    _imuPackets.tryEmit(merged)
                }
            }

            val tracker = trackerBySlot[slot] ?: return
            val slotFlow = if (slot == DeviceSlot.A) _linkStatsA else _linkStatsB
            val updatedSlotStats = tracker.onPacket(packet).copy(rssi = slotFlow.value.rssi)
            slotFlow.value = updatedSlotStats

            val statsA = _linkStatsA.value
            val statsB = _linkStatsB.value
            _linkStats.value = BleLinkStats(
                rssi = maxOf(statsA.rssi, statsB.rssi).let { if (it == 0) minOf(statsA.rssi, statsB.rssi) else it },
                packetsReceived = statsA.packetsReceived + statsB.packetsReceived,
                packetsDropped = statsA.packetsDropped + statsB.packetsDropped,
                currentSampleRateHz = (statsA.currentSampleRateHz + statsB.currentSampleRateHz) /
                    (if (statsA.currentSampleRateHz > 0f && statsB.currentSampleRateHz > 0f) 2f else 1f)
            )
        }

        override fun onReadRemoteRssi(g: BluetoothGatt, rssi: Int, status: Int) {
            val slotFlow = if (slot == DeviceSlot.A) _linkStatsA else _linkStatsB
            slotFlow.value = slotFlow.value.copy(rssi = rssi)
            val statsA = _linkStatsA.value
            val statsB = _linkStatsB.value
            _linkStats.value = _linkStats.value.copy(
                rssi = if (statsA.rssi != 0) statsA.rssi else statsB.rssi
            )
        }
    }

    private fun subscribeToNotifications(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic) {
        Log.d("BLE", "Enabling notifications")
        g.setCharacteristicNotification(characteristic, true)
        val descriptor = characteristic.getDescriptor(BleConstants.CLIENT_CHARACTERISTIC_CONFIG_UUID)
        if (descriptor == null) return

        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.TIRAMISU) {
            // API 33+: writeDescriptor(descriptor, value) — descriptor.value is deprecated/unused here
            g.writeDescriptor(descriptor, BluetoothGattDescriptorValue.ENABLE_NOTIFICATION_VALUE)
        } else {
            // Pre-API 33: must set descriptor.value directly, then call the 1-arg writeDescriptor
            @Suppress("DEPRECATION")
            descriptor.value = BluetoothGattDescriptorValue.ENABLE_NOTIFICATION_VALUE
            @Suppress("DEPRECATION")
            g.writeDescriptor(descriptor)
        }
    }

    /** Poll RSSI periodically (e.g. every 2s from a ViewModel) to keep the signal bar fresh. */
    fun refreshRssi() {
        gattBySlot[DeviceSlot.A]?.readRemoteRssi()
        gattBySlot[DeviceSlot.B]?.readRemoteRssi()
    }
}

/**
 * BluetoothGatt.writeDescriptor(descriptor, value) is the API-33+ signature;
 * on older APIs you'd instead set descriptor.value and call writeDescriptor(descriptor).
 * This small shim keeps BleManager readable — swap the branch based on Build.VERSION.SDK_INT
 * in a real build, or use one code path if your minSdk allows it.
 */
private object BluetoothGattDescriptorValue {
    val ENABLE_NOTIFICATION_VALUE: ByteArray =
        android.bluetooth.BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
}

/** Represents a BLE peripheral discovered during scanning or paired in system */
data class DiscoveredBleDevice(
    val name: String,
    val address: String,
    val rssi: Int,
    val isTarget: Boolean,
    val isBonded: Boolean = false,
    val isConnectedElsewhere: Boolean = false,
    val lastSeenTimestamp: Long = System.currentTimeMillis()
)
