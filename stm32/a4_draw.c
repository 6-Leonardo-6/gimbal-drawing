#include "a4_draw.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RX_CAPACITY 512U
#define READ_TIMEOUT_MS 25U
#define POSITION_POLL_MS 12U
#define PI_F 3.14159265358979323846f
#define RAD_TO_DEG (180.0f / PI_F)

static A4Draw_Config settings;
static bool initialized;
static A4Draw_State state;
static volatile uint16_t rx_write;
static volatile uint16_t rx_read;
static volatile bool rx_fault;
static uint8_t rx_byte;
static char rx_buffer[RX_CAPACITY];
static char line[192];
static uint16_t line_length;
static bool discard_line;
static A4Draw_Pose pose;
static bool valid_pose;
static uint32_t pose_time;

static struct {
    A4Draw_Vector vertices[10];
    uint8_t vertex_count;
    uint8_t edge;
    uint16_t step, steps;
    uint32_t started, duration_limit, commanded, checked;
    float aim_deg[2];
    bool preposition;
} trace;

static A4Draw_Vector add(A4Draw_Vector a, A4Draw_Vector b)
{
    A4Draw_Vector result = {a.x + b.x, a.y + b.y, a.z + b.z};
    return result;
}

static A4Draw_Vector subtract(A4Draw_Vector a, A4Draw_Vector b)
{
    A4Draw_Vector result = {a.x - b.x, a.y - b.y, a.z - b.z};
    return result;
}

static A4Draw_Vector scale(A4Draw_Vector a, float k)
{
    A4Draw_Vector result = {a.x * k, a.y * k, a.z * k};
    return result;
}

static float dot(A4Draw_Vector a, A4Draw_Vector b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static float norm(A4Draw_Vector a)
{
    return sqrtf(dot(a, a));
}

static A4Draw_Vector transform(A4Draw_Vector p)
{
    float (*r)[3] = settings.camera_to_gimbal;
    A4Draw_Vector rotated = {
        r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z,
        r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z,
        r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z
    };
    return add(rotated, settings.camera_origin_mm);
}

static void laser(bool on)
{
    if (settings.set_laser != NULL) {
        settings.set_laser(on);
    }
}

static bool motor_send(uint8_t *bytes, uint16_t length)
{
    HAL_StatusTypeDef status;
    if (settings.set_motor_tx != NULL) {
        settings.set_motor_tx(true);
    }
    status = HAL_UART_Transmit(settings.motor_uart, bytes, length, READ_TIMEOUT_MS);
    if (settings.set_motor_tx != NULL) {
        settings.set_motor_tx(false);
    }
    return status == HAL_OK;
}

static void stop_motors(void)
{
    uint8_t command[] = {settings.yaw.address, 0xFE, 0x98, 0x00, 0x6B};
    motor_send(command, sizeof(command));
    command[0] = settings.pitch.address;
    motor_send(command, sizeof(command));
}

static bool motor_query(uint8_t address, uint8_t function, uint8_t *reply, uint16_t length)
{
    uint8_t command[] = {address, function, 0x6B};
    if (!motor_send(command, sizeof(command))) {
        return false;
    }
    if (HAL_UART_Receive(settings.motor_uart, reply, length, READ_TIMEOUT_MS) != HAL_OK) {
        return false;
    }
    return reply[0] == address && reply[1] == function && reply[length - 1] == 0x6B;
}

static bool motor_ready(uint8_t address)
{
    uint8_t reply[4];
    // Bit 0 is enabled. Bits 2 and 3 indicate stall or stall protection.
    return motor_query(address, 0x3A, reply, sizeof(reply)) && (reply[2] & 0x0DU) == 0x01U;
}

static bool motor_angle(uint8_t address, float *degrees)
{
    uint8_t reply[8];
    uint32_t magnitude;
    if (!motor_query(address, 0x36, reply, sizeof(reply)) || reply[2] > 1U) {
        return false;
    }
    magnitude = (uint32_t)reply[3] << 24 | (uint32_t)reply[4] << 16 |
                (uint32_t)reply[5] << 8 | (uint32_t)reply[6];
    *degrees = (float)magnitude * ((reply[2] == 0U ? 360.0f : -360.0f) / 65536.0f);
    return true;
}

static float axis_target(const A4Draw_Axis *axis, float angle)
{
    return axis->zero_deg + (axis->signed_pulses_per_turn > 0 ? angle : -angle);
}

static bool aim_angles(A4Draw_Vector point, float angles[2])
{
    const A4Draw_Vector offset = settings.laser_origin_mm;
    float horizontal_squared = point.x * point.x + point.z * point.z;
    float level_z_squared = horizontal_squared - offset.x * offset.x;
    float pitch_plane_squared, head_z_squared, level_z, yaw, pitch;
    if (!(point.z > 0.0f && level_z_squared > 0.0f)) {
        return false;
    }
    level_z = sqrtf(level_z_squared);
    pitch_plane_squared = point.y * point.y + level_z_squared;
    head_z_squared = pitch_plane_squared - offset.y * offset.y;
    if (!(head_z_squared > 0.0f && sqrtf(head_z_squared) > offset.z)) {
        return false;
    }
    yaw = atan2f(point.x, point.z) - asinf(offset.x / sqrtf(horizontal_squared));
    pitch = atan2f(point.y, level_z) - asinf(offset.y / sqrtf(pitch_plane_squared));
    angles[0] = axis_target(&settings.yaw, yaw * RAD_TO_DEG);
    angles[1] = axis_target(&settings.pitch, pitch * RAD_TO_DEG);
    return angles[0] >= settings.yaw.min_deg && angles[0] <= settings.yaw.max_deg &&
           angles[1] >= settings.pitch.min_deg && angles[1] <= settings.pitch.max_deg;
}

static bool queue_angle(const A4Draw_Axis *axis, float degrees, uint16_t rpm)
{
    float pulses_per_turn = fabsf((float)axis->signed_pulses_per_turn);
    uint32_t pulses = (uint32_t)(fabsf(degrees) * pulses_per_turn / 360.0f + 0.5f);
    // Absolute position, direct speed, buffered until the broadcast sync.
    uint8_t command[] = {
        axis->address, 0xFD, degrees < 0.0f ? 0x01 : 0x00,
        (uint8_t)(rpm >> 8), (uint8_t)rpm, 0x00,
        (uint8_t)(pulses >> 24), (uint8_t)(pulses >> 16),
        (uint8_t)(pulses >> 8), (uint8_t)pulses, 0x01, 0x01, 0x6B
    };
    return motor_send(command, sizeof(command));
}

static bool command_point(A4Draw_Vector target, float segment_length)
{
    uint8_t sync[] = {0x00, 0xFF, 0x66, 0x6B};
    float angles[2];
    float yaw_move, pitch_move, seconds, max_rate;
    uint16_t yaw_rpm = settings.max_motor_rpm;
    uint16_t pitch_rpm = settings.max_motor_rpm;
    if (!aim_angles(target, angles)) {
        return false;
    }
    if (segment_length > 0.0f) {
        yaw_move = fabsf(angles[0] - trace.aim_deg[0]);
        pitch_move = fabsf(angles[1] - trace.aim_deg[1]);
        max_rate = 6.0f * settings.max_motor_rpm;
        seconds = fmaxf(segment_length / settings.trace_speed_mm_s,
                        fmaxf(yaw_move, pitch_move) / max_rate);
        yaw_rpm = (uint16_t)fmaxf(1.0f, fminf(settings.max_motor_rpm, ceilf(yaw_move / (6.0f * seconds))));
        pitch_rpm = (uint16_t)fmaxf(1.0f, fminf(settings.max_motor_rpm, ceilf(pitch_move / (6.0f * seconds))));
    }
    if (!queue_angle(&settings.yaw, angles[0], yaw_rpm) ||
        !queue_angle(&settings.pitch, angles[1], pitch_rpm) ||
        !motor_send(sync, sizeof(sync))) {
        return false;
    }
    trace.aim_deg[0] = angles[0];
    trace.aim_deg[1] = angles[1];
    trace.commanded = HAL_GetTick();
    trace.checked = trace.commanded;
    return true;
}

static A4Draw_Vector read_vector(const int32_t *values)
{
    A4Draw_Vector result = {(float)values[0], (float)values[1], (float)values[2]};
    return result;
}

static bool parse_pose(char *input)
{
    int32_t values[18];
    char *next;
    long value;
    unsigned int i;
    if (strncmp(input, "A4,", 3) != 0) {
        return false;
    }
    input += 3;
    for (i = 0; i < 18U; ++i) {
        value = strtol(input, &next, 10);
        if (next == input || value < -100000L || value > 100000L) {
            return false;
        }
        if (*next != (i == 17U ? '\0' : ',')) {
            return false;
        }
        values[i] = (int32_t)value;
        input = next + 1;
    }
    if (values[0] < 0 || values[1] < 0 || values[2] <= 0 || values[5] <= 0 ||
        values[8] <= 0 || values[11] <= 0 || values[14] <= 0 || values[17] <= 0) {
        return false;
    }
    pose.u_px = values[0];
    pose.v_px = values[1];
    pose.distance_mm = values[2];
    pose.center_mm = read_vector(&values[3]);
    for (i = 0; i < 4U; ++i) {
        pose.corners_mm[i] = read_vector(&values[6U + 3U * i]);
    }
    return true;
}

static bool drain_vision(void)
{
    bool loss = false;
    char byte;
    if (rx_fault) {
        rx_fault = false;
        discard_line = true;
        line_length = 0;
        valid_pose = false;
        loss = true;
        if (settings.vision_uart->RxState == HAL_UART_STATE_READY) {
            if (HAL_UART_Receive_IT(settings.vision_uart, &rx_byte, 1U) != HAL_OK) {
                rx_fault = true;
            }
        }
    }
    while (rx_read != rx_write) {
        byte = rx_buffer[rx_read];
        rx_read = (uint16_t)((rx_read + 1U) % RX_CAPACITY);
        if (byte == '\n') {
            line[line_length] = '\0';
            valid_pose = !discard_line && parse_pose(line);
            if (valid_pose) {
                pose_time = HAL_GetTick();
            } else {
                loss = true;
            }
            line_length = 0;
            discard_line = false;
        } else if (byte != '\r' && !discard_line) {
            if (line_length < sizeof(line) - 1U && byte != '\0') {
                line[line_length++] = byte;
            } else {
                discard_line = true;
                valid_pose = false;
                loss = true;
            }
        }
    }
    return loss;
}

static bool fresh_pose(void)
{
    return valid_pose && HAL_GetTick() - pose_time <= settings.vision_timeout_ms;
}

static bool make_path(A4Draw_Shape shape, float size)
{
    const A4Draw_Vector *corner = pose.corners_mm;
    A4Draw_Vector center = transform(pose.center_mm);
    A4Draw_Vector midpoint = scale(add(add(corner[0], corner[1]), add(corner[2], corner[3])), 0.25f);
    A4Draw_Vector right = add(subtract(corner[1], corner[0]), subtract(corner[2], corner[3]));
    A4Draw_Vector down = add(subtract(corner[3], corner[0]), subtract(corner[2], corner[1]));
    float horizontal = norm(right);
    float vertical;
    float radius, vertex_radius, start, x, y, angle, angles[2], sweep;
    unsigned int i;
    if (fabsf(horizontal / 2.0f - 210.0f) > 5.0f ||
        norm(subtract(pose.center_mm, midpoint)) > 5.0f) {
        return false;
    }
    right = scale(right, 1.0f / horizontal);
    down = subtract(down, scale(right, dot(right, down)));
    vertical = norm(down);
    if (fabsf(vertical / 2.0f - 297.0f) > 5.0f) {
        return false;
    }
    down = scale(down, 1.0f / vertical);
    switch (shape) {
    case A4DRAW_TRIANGLE:
        trace.vertex_count = 3U;
        radius = (size == 0.0f ? 120.0f : size) / sqrtf(3.0f);
        sweep = 2.0f * PI_F / 3.0f;
        start = -PI_F / 2.0f;
        trace.duration_limit = 30000U;
        break;
    case A4DRAW_HEXAGON:
        trace.vertex_count = 6U;
        radius = size == 0.0f ? 100.0f : size;
        sweep = 2.0f * PI_F / 6.0f;
        start = 0.0f;
        trace.duration_limit = 30000U;
        break;
    case A4DRAW_PENTAGRAM:
        trace.vertex_count = 10U;
        radius = size == 0.0f ? 90.0f : size / 2.0f;
        sweep = PI_F / 5.0f;
        start = -PI_F / 2.0f;
        trace.duration_limit = 60000U;
        break;
    default:
        return false;
    }
    if (!(radius > 0.0f)) {
        return false;
    }
    for (i = 0; i < trace.vertex_count; ++i) {
        angle = start + (float)i * sweep;
        vertex_radius = shape == A4DRAW_PENTAGRAM && i % 2U != 0U ? radius * 0.381966f : radius;
        x = vertex_radius * cosf(angle);
        y = vertex_radius * sinf(angle);
        if (fabsf(x) > 105.0f || fabsf(y) > 148.5f) {
            return false;
        }
        trace.vertices[i] = transform(add(pose.center_mm, add(scale(right, x), scale(down, y))));
        if (!aim_angles(trace.vertices[i], angles)) {
            return false;
        }
    }
    return aim_angles(center, angles);
}

static bool next_point(void)
{
    A4Draw_Vector from = trace.vertices[trace.edge];
    A4Draw_Vector to = trace.vertices[(trace.edge + 1U) % trace.vertex_count];
    A4Draw_Vector difference = subtract(to, from);
    float length = norm(difference);
    float fraction;
    if (trace.step == 0U) {
        trace.steps = (uint16_t)fmaxf(1.0f, ceilf(length / settings.segment_mm));
    }
    ++trace.step;
    fraction = (float)trace.step / trace.steps;
    if (!command_point(add(from, scale(difference, fraction)), length / trace.steps)) {
        return false;
    }
    if (trace.step == trace.steps) {
        ++trace.edge;
        trace.step = 0U;
    }
    return true;
}

static bool axis_configured(const A4Draw_Axis *axis)
{
    return axis->address != 0U && axis->signed_pulses_per_turn != 0 &&
           axis->signed_pulses_per_turn >= -1000000 && axis->signed_pulses_per_turn <= 1000000 &&
           axis->min_deg >= -360.0f && axis->max_deg <= 360.0f &&
           axis->min_deg < axis->max_deg && axis->zero_deg >= axis->min_deg &&
           axis->zero_deg <= axis->max_deg;
}

bool A4Draw_Init(const A4Draw_Config *config)
{
    if (initialized || config == NULL || config->vision_uart == NULL || config->motor_uart == NULL ||
        config->vision_uart == config->motor_uart || config->yaw.address == config->pitch.address ||
        !axis_configured(&config->yaw) || !axis_configured(&config->pitch) ||
        config->max_motor_rpm == 0U || config->max_motor_rpm > 3000U ||
        !(config->trace_speed_mm_s > 0.0f) || !(config->segment_mm >= 0.1f) ||
        !(config->position_tolerance_deg > 0.0f) || config->vision_timeout_ms == 0U ||
        config->move_timeout_ms == 0U) {
        return false;
    }
    settings = *config;
    laser(false);
    if (settings.set_motor_tx != NULL) {
        settings.set_motor_tx(false);
    }
    initialized = true;
    if (HAL_UART_Receive_IT(settings.vision_uart, &rx_byte, 1U) != HAL_OK) {
        initialized = false;
        return false;
    }
    state = A4DRAW_IDLE;
    return true;
}

void A4Draw_OnRxComplete(UART_HandleTypeDef *huart)
{
    uint16_t next;
    if (!initialized || huart != settings.vision_uart) {
        return;
    }
    next = (uint16_t)((rx_write + 1U) % RX_CAPACITY);
    if (next == rx_read) {
        rx_fault = true;
    } else {
        rx_buffer[rx_write] = (char)rx_byte;
        rx_write = next;
    }
    if (HAL_UART_Receive_IT(huart, &rx_byte, 1U) != HAL_OK) {
        rx_fault = true;
    }
}

void A4Draw_OnUartError(UART_HandleTypeDef *huart)
{
    if (initialized && huart == settings.vision_uart) {
        rx_fault = true;
    }
}

void A4Draw_Poll(void)
{
    float yaw, pitch;
    uint32_t now;
    bool loss;
    if (!initialized) {
        return;
    }
    loss = drain_vision();
    if (state != A4DRAW_DRAWING) {
        return;
    }
    now = HAL_GetTick();
    if (loss || !fresh_pose() || now - trace.started >= trace.duration_limit ||
        now - trace.commanded >= settings.move_timeout_ms) {
        A4Draw_Stop();
        return;
    }
    if (now - trace.checked < POSITION_POLL_MS) {
        return;
    }
    trace.checked = now;
    if (!motor_angle(settings.yaw.address, &yaw) ||
        !motor_angle(settings.pitch.address, &pitch)) {
        A4Draw_Stop();
        return;
    }
    if (fabsf(yaw - trace.aim_deg[0]) > settings.position_tolerance_deg ||
        fabsf(pitch - trace.aim_deg[1]) > settings.position_tolerance_deg) {
        return;
    }
    if (drain_vision() || !fresh_pose()) {
        A4Draw_Stop();
        return;
    }
    if (trace.preposition) {
        trace.preposition = false;
        laser(true);
    }
    if (trace.edge == trace.vertex_count) {
        laser(false);
        state = A4DRAW_FINISHED;
    } else if (!next_point()) {
        A4Draw_Stop();
    }
}

bool A4Draw_GetPose(A4Draw_Pose *result)
{
    if (result == NULL || !initialized || !fresh_pose()) {
        return false;
    }
    *result = pose;
    return true;
}

bool A4Draw_Start(A4Draw_Shape shape, float size_mm)
{
    if (!initialized || state == A4DRAW_DRAWING) {
        return false;
    }
    drain_vision();
    if (!fresh_pose() || !make_path(shape, size_mm) ||
        !motor_ready(settings.yaw.address) || !motor_ready(settings.pitch.address)) {
        state = A4DRAW_ABORTED;
        return false;
    }
    trace.edge = 0U;
    trace.step = 0U;
    trace.preposition = true;
    trace.started = HAL_GetTick();
    state = A4DRAW_DRAWING;
    if (!command_point(trace.vertices[0], 0.0f)) {
        A4Draw_Stop();
        return false;
    }
    return true;
}

void A4Draw_Stop(void)
{
    if (!initialized) {
        return;
    }
    laser(false);
    if (state == A4DRAW_DRAWING) {
        state = A4DRAW_ABORTED;
        stop_motors();
    }
}

A4Draw_State A4Draw_GetState(void)
{
    return state;
}
