package com.rehabresearch.datacollector.ui.livesensor

import android.graphics.Color as AndroidColor
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.github.mikephil.charting.charts.LineChart
import com.github.mikephil.charting.components.XAxis
import com.github.mikephil.charting.data.Entry
import com.github.mikephil.charting.data.LineData
import com.github.mikephil.charting.data.LineDataSet
import com.rehabresearch.datacollector.ui.components.Akira3DCard
import com.rehabresearch.datacollector.ui.components.PulsingStatusDot
import com.rehabresearch.datacollector.ui.recording.RecordingViewModel
import com.rehabresearch.datacollector.ui.theme.AlertRed
import com.rehabresearch.datacollector.ui.theme.AxisXColor
import com.rehabresearch.datacollector.ui.theme.AxisYColor
import com.rehabresearch.datacollector.ui.theme.AxisZColor
import com.rehabresearch.datacollector.ui.theme.PrimaryBlue
import com.rehabresearch.datacollector.ui.theme.SecondaryBlue
import com.rehabresearch.datacollector.ui.theme.SuccessGreen

enum class SensorChartView { SENSOR_1, SENSOR_2 }

/**
 * Live sensor display showing real-time 12-channel motion data:
 * - Sensor 1 (CH0): Proximal Segment (Tibia / Thigh / Wrist / Upper Arm)
 * - Sensor 2 (CH1): Distal Segment (Foot / Shank / Hand / Forearm)
 * With real-time waveform plotting, packet health, and trial rep counter.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LiveSensorScreen(
    viewModel: RecordingViewModel,
    onSessionFinished: (String) -> Unit
) {
    val ui by viewModel.uiState.collectAsState()
    val setup by viewModel.setup.collectAsState()
    var selectedSensorView by remember { mutableStateOf(SensorChartView.SENSOR_1) }

    val s1ShortName = setup.sensor1Placement.substringBefore(" ")
    val s2ShortName = setup.sensor2Placement.substringBefore(" ")

    LaunchedEffect(Unit) {
        if (!ui.isRecording && !ui.isCountingDown && ui.sessionId == null) {
            viewModel.startCountdownThenRecord()
        }
    }
    LaunchedEffect(ui.finished, ui.sessionId) {
        if (ui.finished) ui.sessionId?.let(onSessionFinished)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text("${setup.exercise.name.replace("_", " ")} (${setup.trialId})")
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp)
                .verticalScroll(rememberScrollState())
        ) {

            if (ui.isCountingDown) {
                Column(
                    modifier = Modifier.fillParentMaxHeightOrFull(),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center
                ) {
                    Text(
                        if (ui.countdownValue > 0) ui.countdownValue.toString() else "GO",
                        style = MaterialTheme.typography.headlineLarge.copy(
                            fontSize = 72.sp,
                            fontWeight = FontWeight.Bold
                        )
                    )
                }
                return@Scaffold
            }

            // Link & Stream Health Pill Bar
            Akira3DCard(
                modifier = Modifier.fillMaxWidth(),
                cornerRadius = 16.dp,
                elevation = 6.dp,
                accentColor = SuccessGreen
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        PulsingStatusDot(color = SuccessGreen, isActive = ui.isRecording, size = 8.dp)
                        Spacer(Modifier.width(6.dp))
                        Text(
                            "%.0f Hz".format(ui.sampleRateHz),
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.Bold
                        )
                    }
                    Text(
                        "Pkts: ${ui.packetsReceived}",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        "Drop: ${ui.packetsDropped}",
                        style = MaterialTheme.typography.labelMedium,
                        color = if (ui.packetsDropped > 0) AlertRed else MaterialTheme.colorScheme.onSurfaceVariant
                    )
                    Text(
                        "%.1fs".format(ui.elapsedMillis / 1000f),
                        style = MaterialTheme.typography.labelLarge,
                        fontWeight = FontWeight.SemiBold,
                        color = PrimaryBlue
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            // 1. Sensor 1 Card (Device A - Proximal)
            SensorTelemetryCard(
                title = "Sensor 1 (Device A): ${setup.sensor1Placement}",
                accentColor = PrimaryBlue,
                ax = ui.latestPacket?.s1Ax,
                ay = ui.latestPacket?.s1Ay,
                az = ui.latestPacket?.s1Az,
                gx = ui.latestPacket?.s1Gx,
                gy = ui.latestPacket?.s1Gy,
                gz = ui.latestPacket?.s1Gz
            )

            Spacer(Modifier.height(10.dp))

            // 2. Sensor 2 Card (Device B - Distal)
            SensorTelemetryCard(
                title = "Sensor 2 (Device B): ${setup.sensor2Placement}",
                accentColor = SecondaryBlue,
                ax = ui.latestPacket?.s2Ax,
                ay = ui.latestPacket?.s2Ay,
                az = ui.latestPacket?.s2Az,
                gx = ui.latestPacket?.s2Gx,
                gy = ui.latestPacket?.s2Gy,
                gz = ui.latestPacket?.s2Gz
            )

            Spacer(Modifier.height(12.dp))

            // Chart View Selector (Sensor 1 vs Sensor 2)
            Row(
                Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Waveform:", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                FilterChip(
                    selected = selectedSensorView == SensorChartView.SENSOR_1,
                    onClick = { selectedSensorView = SensorChartView.SENSOR_1 },
                    label = { Text("$s1ShortName IMU") }
                )
                FilterChip(
                    selected = selectedSensorView == SensorChartView.SENSOR_2,
                    onClick = { selectedSensorView = SensorChartView.SENSOR_2 },
                    label = { Text("$s2ShortName IMU") }
                )
            }

            Spacer(Modifier.height(8.dp))

            val chartColors = Triple(
                AxisXColor.toArgb(),
                AxisYColor.toArgb(),
                AxisZColor.toArgb()
            )

            // Acceleration waveform
            val currentLabel = if (selectedSensorView == SensorChartView.SENSOR_1) s1ShortName else s2ShortName
            Akira3DCard(
                modifier = Modifier.fillMaxWidth(),
                cornerRadius = 18.dp,
                elevation = 8.dp
            ) {
                Text(
                    "$currentLabel Acceleration (g)",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold
                )
                Spacer(Modifier.height(6.dp))
                val accelValues = if (selectedSensorView == SensorChartView.SENSOR_1) {
                    ui.chartBuffer.map { Triple(it.s1Ax, it.s1Ay, it.s1Az) }
                } else {
                    ui.chartBuffer.map { Triple(it.s2Ax, it.s2Ay, it.s2Az) }
                }
                ImuLineChart(
                    modifier = Modifier.fillMaxWidth().height(150.dp),
                    seriesLabels = Triple("X", "Y", "Z"),
                    colors = chartColors,
                    values = accelValues
                )
            }

            Spacer(Modifier.height(10.dp))

            // Gyroscope waveform
            Akira3DCard(
                modifier = Modifier.fillMaxWidth(),
                cornerRadius = 18.dp,
                elevation = 8.dp
            ) {
                Text(
                    "$currentLabel Gyroscope (°/s)",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold
                )
                Spacer(Modifier.height(6.dp))
                val gyroValues = if (selectedSensorView == SensorChartView.SENSOR_1) {
                    ui.chartBuffer.map { Triple(it.s1Gx, it.s1Gy, it.s1Gz) }
                } else {
                    ui.chartBuffer.map { Triple(it.s2Gx, it.s2Gy, it.s2Gz) }
                }
                ImuLineChart(
                    modifier = Modifier.fillMaxWidth().height(150.dp),
                    seriesLabels = Triple("Gx", "Gy", "Gz"),
                    colors = chartColors,
                    values = gyroValues
                )
            }

            Spacer(Modifier.height(14.dp))
            Text("Reps: ${ui.currentReps} / ${setup.targetReps}", style = MaterialTheme.typography.titleLarge)
            Spacer(Modifier.height(8.dp))
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Button(
                    onClick = { viewModel.incrementRep() },
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(14.dp)
                ) { Text("+1 Rep") }
                Button(
                    onClick = { viewModel.stopRecording() },
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(14.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = AlertRed)
                ) { Text("End Session") }
            }
        }
    }
}

private fun Modifier.fillParentMaxHeightOrFull(): Modifier = this.fillMaxSize()

@Composable
private fun SensorTelemetryCard(
    title: String,
    accentColor: androidx.compose.ui.graphics.Color,
    ax: Float?, ay: Float?, az: Float?,
    gx: Float?, gy: Float?, gz: Float?
) {
    Akira3DCard(
        modifier = Modifier.fillMaxWidth(),
        cornerRadius = 18.dp,
        elevation = 8.dp,
        accentColor = accentColor
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            Text(
                text = "g & °/s",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        Spacer(Modifier.height(10.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            AxisCell("Ax", ax, AxisXColor, Modifier.weight(1f))
            AxisCell("Ay", ay, AxisYColor, Modifier.weight(1f))
            AxisCell("Az", az, AxisZColor, Modifier.weight(1f))
        }
        Spacer(Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            AxisCell("Gx", gx, AxisXColor, Modifier.weight(1f))
            AxisCell("Gy", gy, AxisYColor, Modifier.weight(1f))
            AxisCell("Gz", gz, AxisZColor, Modifier.weight(1f))
        }
    }
}

@Composable
private fun AxisCell(
    label: String,
    value: Float?,
    accent: androidx.compose.ui.graphics.Color,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f)
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
            horizontalAlignment = Alignment.Start
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .width(6.dp)
                        .height(6.dp)
                        .clip(RoundedCornerShape(50))
                        .background(accent)
                )
                Spacer(Modifier.width(4.dp))
                Text(
                    text = label,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1
                )
            }
            Spacer(Modifier.height(2.dp))
            Text(
                text = value?.let { "%.2f".format(it) } ?: "--",
                fontFamily = FontFamily.Monospace,
                fontSize = 14.sp,
                fontWeight = FontWeight.Bold,
                maxLines = 1,
                softWrap = false,
                overflow = TextOverflow.Clip
            )
        }
    }
}

@Composable
private fun ImuLineChart(
    modifier: Modifier,
    seriesLabels: Triple<String, String, String>,
    colors: Triple<Int, Int, Int>,
    values: List<Triple<Float, Float, Float>>
) {
    val labelColor = MaterialTheme.colorScheme.onSurfaceVariant.toArgb()
    val gridColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.28f).toArgb()

    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            LineChart(ctx).apply {
                description.isEnabled = false
                legend.isEnabled = true
                legend.textColor = labelColor
                axisRight.isEnabled = false
                xAxis.position = XAxis.XAxisPosition.BOTTOM
                xAxis.textColor = labelColor
                xAxis.gridColor = gridColor
                xAxis.axisLineColor = gridColor
                axisLeft.textColor = labelColor
                axisLeft.gridColor = gridColor
                axisLeft.axisLineColor = gridColor
                setTouchEnabled(false)
                setNoDataText("Waiting for sensor stream...")
                setNoDataTextColor(labelColor)
            }
        },
        update = { lineChart ->
            lineChart.legend.textColor = labelColor
            lineChart.xAxis.textColor = labelColor
            lineChart.axisLeft.textColor = labelColor

            val xEntries = values.mapIndexed { i, t -> Entry(i.toFloat(), t.first) }
            val yEntries = values.mapIndexed { i, t -> Entry(i.toFloat(), t.second) }
            val zEntries = values.mapIndexed { i, t -> Entry(i.toFloat(), t.third) }

            fun makeSet(entries: List<Entry>, label: String, color: Int) = LineDataSet(entries, label).apply {
                this.color = color
                lineWidth = 2.0f
                setDrawCircles(false)
                setDrawValues(false)
                mode = LineDataSet.Mode.CUBIC_BEZIER
            }

            lineChart.data = LineData(
                makeSet(xEntries, seriesLabels.first, colors.first),
                makeSet(yEntries, seriesLabels.second, colors.second),
                makeSet(zEntries, seriesLabels.third, colors.third)
            )
            lineChart.invalidate()
        }
    )
}
