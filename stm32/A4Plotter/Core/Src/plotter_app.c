#include "plotter_app.h"
#include "a4_draw.h"
#include "main.h"

extern UART_HandleTypeDef huart1;
extern UART_HandleTypeDef huart2;

/* Enable after verifying the beam geometry and the GPIO polarity. */
#ifndef PLOTTER_ENABLE_LASER
#define PLOTTER_ENABLE_LASER 0
#endif

/* Enable when PB10 drives DE and active-low RE on an RS485 transceiver. */
#ifndef PLOTTER_ENABLE_RS485
#define PLOTTER_ENABLE_RS485 0
#endif

#define DEBOUNCE_MS 25U
#define DONE_BEEP_MS 180U

enum {
    KEY_TRIANGLE = 1U << 0,
    KEY_HEXAGON = 1U << 1,
    KEY_STAR = 1U << 2
};

typedef struct {
    uint16_t pin;
    bool level;
    bool settled;
    uint32_t changed;
} Button;

static Button shape_keys[] = {{GPIO_PIN_12, false, false, 0U},
                              {GPIO_PIN_13, false, false, 0U},
                              {GPIO_PIN_14, false, false, 0U}};
static bool app_ready;
static bool beep_active;
static uint32_t beep_started;
static A4Draw_State last_state = A4DRAW_IDLE;

static void set_laser(bool enabled)
{
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_0,
                      PLOTTER_ENABLE_LASER && enabled ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

static void set_buzzer(bool enabled)
{
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_1, enabled ? GPIO_PIN_SET : GPIO_PIN_RESET);
    beep_active = enabled;
}

static void set_led(bool enabled)
{
    HAL_GPIO_WritePin(GPIOC, GPIO_PIN_13, enabled ? GPIO_PIN_RESET : GPIO_PIN_SET);
}

#if PLOTTER_ENABLE_RS485
static void set_motor_tx(bool enabled)
{
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_10, enabled ? GPIO_PIN_SET : GPIO_PIN_RESET);
}
#endif

/* Replace the example geometry and axis values with measurements from your rig.
 * Axes: address, signed pulses per gimbal revolution, zero, min, max (degrees).
 * Camera basis: X right, Y down, Z forward in the calibrated neutral pose.
 * Clear motor position or home both axes to that reference before drawing.
 */
static const A4Draw_Config draw_config = {
    .vision_uart = &huart1,
    .motor_uart = &huart2,
    .yaw = {3U, 3200, 0.0f, -35.0f, 35.0f},
    .pitch = {4U, 3200, 0.0f, -45.0f, 45.0f},
    .camera_to_gimbal = {{1.0f, 0.0f, 0.0f},
                        {0.0f, 1.0f, 0.0f},
                        {0.0f, 0.0f, 1.0f}},
    .camera_origin_mm = {0.0f, 0.0f, 0.0f},
    .laser_origin_mm = {0.0f, 0.0f, 0.0f},
    .max_motor_rpm = 30U,
    .trace_speed_mm_s = 35.0f,
    .segment_mm = 4.0f,
    .position_tolerance_deg = 0.18f,
    .vision_timeout_ms = 700U,
    .move_timeout_ms = 4000U,
    .set_laser = set_laser,
#if PLOTTER_ENABLE_RS485
    .set_motor_tx = set_motor_tx
#endif
};

static bool pressed(uint16_t pin)
{
    return HAL_GPIO_ReadPin(GPIOB, pin) == GPIO_PIN_RESET;
}

static bool button_press(Button *button, uint32_t now)
{
    bool value = pressed(button->pin);
    if (value != button->level) {
        button->level = value;
        button->changed = now;
    }
    if (button->settled == button->level || now - button->changed < DEBOUNCE_MS) {
        return false;
    }
    button->settled = button->level;
    return button->settled;
}

static void start_shape(unsigned int keys)
{
    switch (keys) {
    case KEY_TRIANGLE:
        A4Draw_Start(A4DRAW_TRIANGLE, 0.0f);
        break;
    case KEY_HEXAGON:
        A4Draw_Start(A4DRAW_HEXAGON, 0.0f);
        break;
    case KEY_STAR:
        A4Draw_Start(A4DRAW_PENTAGRAM, 0.0f);
        break;
    default:
        break;
    }
}

bool PlotterApp_Init(void)
{
    unsigned int i;
    set_laser(false);
    set_buzzer(false);
    set_led(false);
    for (i = 0U; i < sizeof(shape_keys) / sizeof(shape_keys[0]); ++i) {
        shape_keys[i].level = pressed(shape_keys[i].pin);
        shape_keys[i].settled = shape_keys[i].level;
    }
    app_ready = A4Draw_Init(&draw_config);
    return app_ready;
}

void PlotterApp_Poll(void)
{
    uint32_t now = HAL_GetTick();
    unsigned int keys = 0U;
    unsigned int i;
    A4Draw_State state;
    A4Draw_Pose pose;
    if (!app_ready) {
        set_led((now / 450U) % 2U == 0U);
        return;
    }

    for (i = 0U; i < sizeof(shape_keys) / sizeof(shape_keys[0]); ++i) {
        if (button_press(&shape_keys[i], now)) {
            keys |= 1U << i;
        }
    }
    if (pressed(GPIO_PIN_15)) {
        A4Draw_Stop();
    } else if (A4Draw_GetState() != A4DRAW_DRAWING) {
        start_shape(keys);
    }
    A4Draw_Poll();

    now = HAL_GetTick();
    state = A4Draw_GetState();
    if (state == A4DRAW_FINISHED && last_state != A4DRAW_FINISHED) {
        set_buzzer(true);
        beep_started = now;
    }
    if (beep_active && now - beep_started >= DONE_BEEP_MS) {
        set_buzzer(false);
    }
    last_state = state;

    if (state == A4DRAW_DRAWING) {
        set_led((now / 120U) % 2U == 0U);
    } else if (state == A4DRAW_ABORTED) {
        set_led((now / 450U) % 2U == 0U);
    } else {
        set_led(A4Draw_GetPose(&pose));
    }
}

void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart)
{
    A4Draw_OnRxComplete(huart);
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)
{
    A4Draw_OnUartError(huart);
}
