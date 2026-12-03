package com.rehabresearch.datacollector.ui.components

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.rehabresearch.datacollector.ble.BleConnectionState
import com.rehabresearch.datacollector.ble.BleLinkStats
import com.rehabresearch.datacollector.ble.DualBleConnectionState
import com.rehabresearch.datacollector.ui.theme.PrimaryBlue
import com.rehabresearch.datacollector.ui.theme.SecondaryBlue
import com.rehabresearch.datacollector.ui.theme.SuccessGreen
import com.rehabresearch.datacollector.ui.theme.WarningAmber

/**
 * 3D-depth elevated card with subtle top-edge highlight, soft ambient shadow,
 * and optional spring press animation.
 */
@Composable
fun Akira3DCard(
    modifier: Modifier = Modifier,
    cornerRadius: Dp = 20.dp,
    elevation: Dp = 10.dp,
    accentColor: Color = PrimaryBlue,
    onClick: (() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit
) {
    var isPressed by remember { mutableStateOf(false) }
    val scale by animateFloatAsState(
        targetValue = if (isPressed && onClick != null) 0.975f else 1f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioMediumBouncy,
            stiffness = Spring.StiffnessMedium
        ),
        label = "cardScale"
    )

    val surfaceColor = MaterialTheme.colorScheme.surface
    val borderBrush = Brush.verticalGradient(
        colors = listOf(
            accentColor.copy(alpha = 0.28f),
            MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.25f)
        )
    )

    Surface(
        modifier = modifier
            .scale(scale)
            .shadow(
                elevation = elevation,
                shape = RoundedCornerShape(cornerRadius),
                ambientColor = accentColor.copy(alpha = 0.18f),
                spotColor = accentColor.copy(alpha = 0.22f)
            )
            .then(
                if (onClick != null) {
                    Modifier.pointerInput(onClick) {
                        detectTapGestures(
                            onPress = {
                                isPressed = true
                                tryAwaitRelease()
                                isPressed = false
                            },
                            onTap = { onClick() }
                        )
                    }
                } else {
                    Modifier
                }
            ),
        shape = RoundedCornerShape(cornerRadius),
        color = surfaceColor,
        border = BorderStroke(1.dp, borderBrush)
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            content = content
        )
    }
}

/**
 * Animated pulsing dot for active BLE connections or live recording.
 */
@Composable
fun PulsingStatusDot(
    color: Color,
    isActive: Boolean,
    size: Dp = 10.dp
) {
    val infiniteTransition = rememberInfiniteTransition(label = "pulse")
    val pulseScale by infiniteTransition.animateFloat(
        initialValue = 1f,
        targetValue = if (isActive) 1.75f else 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(1100, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "pulseScale"
    )
    val pulseAlpha by infiniteTransition.animateFloat(
        initialValue = if (isActive) 0.55f else 0f,
        targetValue = 0f,
        animationSpec = infiniteRepeatable(
            animation = tween(1100, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "pulseAlpha"
    )

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier.size(size * 2)
    ) {
        if (isActive) {
            Box(
                modifier = Modifier
                    .size(size)
                    .scale(pulseScale)
                    .clip(CircleShape)
                    .background(color.copy(alpha = pulseAlpha))
            )
        }
        Box(
            modifier = Modifier
                .size(size)
                .clip(CircleShape)
                .background(color)
        )
    }
}

/**
 * Compact dual-device status banner showing Device A (Proximal) and Device B (Distal)
 * side by side with live Hz and RSSI.
 */
@Composable
fun DualDeviceStatusBanner(
    dualState: DualBleConnectionState,
    statsA: BleLinkStats,
    statsB: BleLinkStats,
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null
) {
    Akira3DCard(
        modifier = modifier.fillMaxWidth(),
        elevation = 8.dp,
        accentColor = if (dualState.isBothConnected) SuccessGreen else PrimaryBlue,
        onClick = onClick
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Dual-Sensor Link",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold
            )
            val badgeText = when {
                dualState.isBothConnected -> "2/2 Synced"
                dualState.isAnyConnected -> "1/2 Connected"
                else -> "Disconnected"
            }
            val badgeColor by animateColorAsState(
                targetValue = when {
                    dualState.isBothConnected -> SuccessGreen
                    dualState.isAnyConnected -> WarningAmber
                    else -> MaterialTheme.colorScheme.onSurfaceVariant
                },
                label = "badgeColor"
            )
            Surface(
                shape = RoundedCornerShape(50),
                color = badgeColor.copy(alpha = 0.14f)
            ) {
                Text(
                    text = badgeText,
                    color = badgeColor,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                )
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            SlotMiniCard(
                title = "Device A",
                subtitle = "Proximal (S1)",
                state = dualState.deviceA,
                stats = statsA,
                modifier = Modifier.weight(1f)
            )
            SlotMiniCard(
                title = "Device B",
                subtitle = "Distal (S2)",
                state = dualState.deviceB,
                stats = statsB,
                modifier = Modifier.weight(1f)
            )
        }
    }
}

@Composable
private fun SlotMiniCard(
    title: String,
    subtitle: String,
    state: BleConnectionState,
    stats: BleLinkStats,
    modifier: Modifier = Modifier
) {
    val isConnected = state is BleConnectionState.Connected
    val isConnecting = state is BleConnectionState.Connecting ||
        state is BleConnectionState.DiscoveringServices ||
        state is BleConnectionState.EnablingNotifications
    val dotColor = when {
        isConnected -> SuccessGreen
        isConnecting -> WarningAmber
        else -> MaterialTheme.colorScheme.outline
    }

    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(14.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            PulsingStatusDot(color = dotColor, isActive = isConnected || isConnecting, size = 8.dp)
            Spacer(modifier = Modifier.width(6.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = if (isConnected) {
                        "${stats.currentSampleRateHz.toInt()} Hz • ${stats.rssi} dBm"
                    } else {
                        subtitle
                    },
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

