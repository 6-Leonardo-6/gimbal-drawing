#ifndef A4_DRAW_H
#define A4_DRAW_H

#include "stm32f1xx_hal.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    float x;
    float y;
    float z;
} A4Draw_Vector;

typedef struct {
    int32_t u_px;
    int32_t v_px;
    int32_t distance_mm;
    A4Draw_Vector center_mm;
    A4Draw_Vector corners_mm[4];  /* Camera coordinates, TL, TR, BR, BL. */
} A4Draw_Pose;

typedef struct {
    uint8_t address;
    int32_t signed_pulses_per_turn; /* Sign maps geometric positive angle to driver positive angle. */
    float zero_deg;               /* Driver coordinate when this axis points forward. */
    float min_deg;                /* Permitted driver coordinates, in degrees. */
    float max_deg;
} A4Draw_Axis;

typedef struct {
    UART_HandleTypeDef *vision_uart;
    UART_HandleTypeDef *motor_uart;
    A4Draw_Axis yaw;
    A4Draw_Axis pitch;
    /* P_gimbal = camera_to_gimbal * P_camera + camera_origin_mm. */
    float camera_to_gimbal[3][3];
    A4Draw_Vector camera_origin_mm;
    /* Laser tip in rotating head coordinates at zero. Beam is parallel to +Z. */
    A4Draw_Vector laser_origin_mm;
    uint16_t max_motor_rpm;       /* Emm with S_Vel_IS = Disable. */
    float trace_speed_mm_s;      /* Approximate speed on paper. */
    float segment_mm;            /* Maximum length of each sampled chord. */
    float position_tolerance_deg;
    uint32_t vision_timeout_ms;
    uint32_t move_timeout_ms;    /* Deadline per position command. */
    void (*set_laser)(bool on);  /* May be NULL for an unlit bench test. */
    void (*set_motor_tx)(bool tx); /* RS485 DE/RE; leave NULL for TTL. */
} A4Draw_Config;

typedef enum {
    A4DRAW_TRIANGLE,              /* Size is side length. */
    A4DRAW_HEXAGON,               /* Size is side length. */
    A4DRAW_PENTAGRAM              /* Size is the outer circle diameter. */
} A4Draw_Shape;

typedef enum {
    A4DRAW_IDLE,
    A4DRAW_DRAWING,
    A4DRAW_FINISHED,
    A4DRAW_ABORTED
} A4Draw_State;

/* Use one instance; call Init/Poll/Start/Stop from the foreground.
 * Enable the vision UART global interrupt in CubeMX and forward both HAL
 * UART RX complete and UART error callbacks below. Motor UART is polled.
 * Set both drivers' Response to None so motion commands do not emit ACKs.
 * Explicitly home/zero both axes at the calibrated reference before Start.
 */
bool A4Draw_Init(const A4Draw_Config *config);
void A4Draw_OnRxComplete(UART_HandleTypeDef *huart);
void A4Draw_OnUartError(UART_HandleTypeDef *huart);
void A4Draw_Poll(void);
bool A4Draw_GetPose(A4Draw_Pose *pose);
/* size_mm=0 selects a 120 mm triangle, a 100 mm hexagon, or a 180 mm star diameter. */
bool A4Draw_Start(A4Draw_Shape shape, float size_mm);
void A4Draw_Stop(void);
A4Draw_State A4Draw_GetState(void);

#endif
